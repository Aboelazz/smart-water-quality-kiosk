'use strict';

// Regression tests for the website <-> Pi pump command queue.
// They run against the in-memory store (no MongoDB) and use the server's
// exported test hooks to age commands without sleeping.

const { test, before, after, beforeEach } = require('node:test');
const assert = require('node:assert/strict');

const INGEST_KEY = 'test-ingest-key';
const AUTH = { Authorization: `Bearer ${INGEST_KEY}` };

let app;
let hooks;
let server;
let base;

async function request(method, path, { body, headers } = {}) {
  const res = await fetch(base + path, {
    method,
    headers: {
      ...(body ? { 'Content-Type': 'application/json' } : {}),
      ...(headers || {})
    },
    body: body ? JSON.stringify(body) : undefined
  });
  const json = await res.json().catch(() => null);
  return { status: res.status, body: json };
}

function isoAgo(ms) {
  return new Date(Date.now() - ms).toISOString();
}

before(async () => {
  process.env.SENSOR_INGEST_KEY = INGEST_KEY;
  delete process.env.MONGODB_URI;
  app = require('../server.js');
  hooks = app.__pumpTest;
  assert.ok(hooks, 'server.js must expose __pumpTest hooks');
  await new Promise((resolve) => {
    server = app.listen(0, '127.0.0.1', resolve);
  });
  base = `http://127.0.0.1:${server.address().port}`;
});

after(async () => {
  if (server) await new Promise((resolve) => server.close(resolve));
});

beforeEach(() => {
  hooks.memoryCommands.length = 0;
});

test('stuck running command is reconciled to failed/timeout and unblocks the next pump', async () => {
  hooks.memoryCommands.push({
    _id: 'stuck-running',
    pump: 1,
    durationSec: 15,
    status: 'running',
    createdAt: isoAgo(40 * 60 * 1000),
    startedAt: isoAgo(40 * 60 * 1000 - 3000),
    finishedAt: null
  });

  const latest = await request('GET', '/api/sensors/commands/latest');
  assert.equal(latest.status, 200);
  assert.equal(latest.body.command.id, 'stuck-running');
  assert.equal(latest.body.command.status, 'failed');
  assert.equal(latest.body.command.failureReason, 'timeout');
  assert.ok(latest.body.command.finishedAt, 'reconciled command gets finishedAt');
  assert.equal(hooks.memoryCommands[0].status, 'failed');

  const create = await request('POST', '/api/sensors/commands', { body: { pump: 2 } });
  assert.equal(create.status, 201);
  assert.equal(create.body.command.status, 'pending');
  assert.equal(create.body.command.pump, 2);
});

test('fresh running command stays active and blocks a second pump until run + grace elapse', async () => {
  hooks.memoryCommands.push({
    _id: 'fresh-running',
    pump: 1,
    durationSec: hooks.PUMP_DURATION_SEC,
    status: 'running',
    createdAt: isoAgo(6000),
    startedAt: isoAgo(5000),
    finishedAt: null
  });

  const running = await request('GET', '/api/sensors/commands/latest');
  assert.equal(running.body.command.status, 'running');
  assert.equal(running.body.command.failureReason, null);

  const busy = await request('POST', '/api/sensors/commands', { body: { pump: 1 } });
  assert.equal(busy.status, 409);
  assert.equal(busy.body.error, 'pump_busy');

  // Move startedAt past duration + grace; the next read reconciles it.
  const staleBy = hooks.PUMP_DURATION_SEC * 1000 + hooks.COMMAND_RUN_GRACE_MS + 1000;
  hooks.memoryCommands[0].startedAt = isoAgo(staleBy);
  const next = await request('POST', '/api/sensors/commands', { body: { pump: 1 } });
  assert.equal(next.status, 201);
});

test('running command inside the grace window is not timed out yet', async () => {
  const graceEdgeMs = hooks.PUMP_DURATION_SEC * 1000 + hooks.COMMAND_RUN_GRACE_MS - 2000;
  hooks.memoryCommands.push({
    _id: 'just-finished',
    pump: 2,
    durationSec: hooks.PUMP_DURATION_SEC,
    status: 'running',
    createdAt: isoAgo(graceEdgeMs + 1000),
    startedAt: isoAgo(graceEdgeMs),
    finishedAt: null
  });

  const latest = await request('GET', '/api/sensors/commands/latest');
  assert.equal(latest.body.command.status, 'running');
  assert.equal(latest.body.command.failureReason, null);
});

test('full command lifecycle: pending -> running -> done releases the lock', async () => {
  const create = await request('POST', '/api/sensors/commands', { body: { pump: 1 } });
  assert.equal(create.status, 201);
  const id = create.body.command.id;
  assert.equal(create.body.command.status, 'pending');
  assert.equal(create.body.command.durationSec, 15);

  const pending = await request('GET', '/api/sensors/commands', { headers: AUTH });
  assert.equal(pending.status, 200);
  assert.deepEqual(pending.body.commands.map((c) => c.id), [id]);

  const busy = await request('POST', '/api/sensors/commands', { body: { pump: 2 } });
  assert.equal(busy.status, 409);
  assert.equal(busy.body.error, 'pump_busy');

  const running = await request('POST', `/api/sensors/commands/${id}/status`, {
    body: { status: 'running' },
    headers: AUTH
  });
  assert.equal(running.status, 200);
  assert.equal(running.body.command.status, 'running');
  assert.ok(running.body.command.startedAt);

  // A retried "running" post must keep the original start time.
  const originalStart = running.body.command.startedAt;
  await new Promise((resolve) => setTimeout(resolve, 15));
  const runningAgain = await request('POST', `/api/sensors/commands/${id}/status`, {
    body: { status: 'running' },
    headers: AUTH
  });
  assert.equal(runningAgain.body.command.startedAt, originalStart);

  const noPending = await request('GET', '/api/sensors/commands', { headers: AUTH });
  assert.deepEqual(noPending.body.commands, []);

  const done = await request('POST', `/api/sensors/commands/${id}/status`, {
    body: { status: 'done' },
    headers: AUTH
  });
  assert.equal(done.status, 200);
  assert.equal(done.body.command.status, 'done');
  assert.ok(done.body.command.finishedAt);
  assert.equal(done.body.command.failureReason, null);

  const next = await request('POST', '/api/sensors/commands', { body: { pump: 2 } });
  assert.equal(next.status, 201);
});

test('stale pending command is expired on read and never handed to the Pi', async () => {
  hooks.memoryCommands.push({
    _id: 'stale-pending',
    pump: 1,
    durationSec: 15,
    status: 'pending',
    createdAt: isoAgo(hooks.COMMAND_EXPIRY_MS + 5000),
    startedAt: null,
    finishedAt: null
  });

  const latest = await request('GET', '/api/sensors/commands/latest');
  assert.equal(latest.body.command.status, 'expired');
  assert.ok(latest.body.command.finishedAt);

  hooks.memoryCommands.length = 0;
  hooks.memoryCommands.push({
    _id: 'stale-pending-2',
    pump: 2,
    durationSec: 15,
    status: 'pending',
    createdAt: isoAgo(hooks.COMMAND_EXPIRY_MS + 5000),
    startedAt: null,
    finishedAt: null
  });
  const pending = await request('GET', '/api/sensors/commands', { headers: AUTH });
  assert.equal(pending.status, 200);
  assert.deepEqual(pending.body.commands, []);
  assert.equal(hooks.memoryCommands[0].status, 'expired');

  const create = await request('POST', '/api/sensors/commands', { body: { pump: 1 } });
  assert.equal(create.status, 201);
});

test('late completion upgrades a timeout and replayed updates never reopen a final command', async () => {
  const create = await request('POST', '/api/sensors/commands', { body: { pump: 1 } });
  const id = create.body.command.id;
  const running = await request('POST', `/api/sensors/commands/${id}/status`, {
    body: { status: 'running' },
    headers: AUTH
  });
  assert.equal(running.body.command.status, 'running');

  hooks.memoryCommands[0].startedAt = isoAgo(
    hooks.PUMP_DURATION_SEC * 1000 + hooks.COMMAND_RUN_GRACE_MS + 1000
  );
  const timedOut = await request('GET', '/api/sensors/commands/latest');
  assert.equal(timedOut.body.command.status, 'failed');
  assert.equal(timedOut.body.command.failureReason, 'timeout');

  // The Pi finally reports the real completion after the server guess.
  const lateDone = await request('POST', `/api/sensors/commands/${id}/status`, {
    body: { status: 'done' },
    headers: AUTH
  });
  assert.equal(lateDone.status, 200);
  assert.equal(lateDone.body.command.status, 'done');
  assert.equal(lateDone.body.command.failureReason, null);
  assert.ok(lateDone.body.command.finishedAt);

  // Late/replayed running or failed updates must not overwrite "done".
  const replayRunning = await request('POST', `/api/sensors/commands/${id}/status`, {
    body: { status: 'running' },
    headers: AUTH
  });
  assert.equal(replayRunning.body.command.status, 'done');
  assert.equal(replayRunning.body.command.startedAt, lateDone.body.command.startedAt);

  const replayFailed = await request('POST', `/api/sensors/commands/${id}/status`, {
    body: { status: 'failed' },
    headers: AUTH
  });
  assert.equal(replayFailed.body.command.status, 'done');
  assert.equal(replayFailed.body.command.failureReason, null);
});

test('request validation and Pi status endpoint authorization', async () => {
  const badPump = await request('POST', '/api/sensors/commands', { body: { pump: 3 } });
  assert.equal(badPump.status, 400);
  assert.equal(badPump.body.error, 'invalid_pump');

  const unauthList = await request('GET', '/api/sensors/commands');
  assert.equal(unauthList.status, 401);

  const create = await request('POST', '/api/sensors/commands', { body: { pump: 1 } });
  const id = create.body.command.id;

  const unauthStatus = await request('POST', `/api/sensors/commands/${id}/status`, {
    body: { status: 'done' }
  });
  assert.equal(unauthStatus.status, 401);

  const badStatus = await request('POST', `/api/sensors/commands/${id}/status`, {
    body: { status: 'bogus' },
    headers: AUTH
  });
  assert.equal(badStatus.status, 400);
  assert.equal(badStatus.body.error, 'invalid_status');

  const unknown = await request('POST', '/api/sensors/commands/does-not-exist/status', {
    body: { status: 'done' },
    headers: AUTH
  });
  assert.equal(unknown.status, 404);
});
