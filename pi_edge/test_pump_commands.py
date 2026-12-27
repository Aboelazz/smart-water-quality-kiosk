"""Tests for Pi-side pump command status reporting and 15s relay lifecycle."""

from __future__ import annotations

import json
import unittest
from unittest import mock

import sensor_client as sc


class FakeResponse:
    def __init__(self, payload: dict):
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *exc) -> bool:
        return False


class FakeRelay:
    def __init__(self) -> None:
        self.on_calls = 0
        self.off_calls = 0
        self.is_on = False

    def on(self) -> None:
        self.on_calls += 1
        self.is_on = True

    def off(self) -> None:
        self.off_calls += 1
        self.is_on = False


class PostCommandStatusTests(unittest.TestCase):
    def test_retries_transient_error_then_succeeds(self) -> None:
        calls: list[tuple[str, dict]] = []

        def fake_post(url: str, api_key: str, payload: dict) -> tuple[int, str]:
            calls.append((url, payload))
            if len(calls) == 1:
                raise OSError("temporary network error")
            return 200, '{"ok":true}'

        with mock.patch.object(sc, "post_reading", side_effect=fake_post), \
                mock.patch.object(sc.time, "sleep") as fake_sleep:
            ok = sc.post_command_status("https://example.test/api/sensors", "k", "cmd-12345678", "done")

        self.assertTrue(ok)
        self.assertEqual([payload["status"] for _, payload in calls], ["done", "done"])
        fake_sleep.assert_called_once_with(0.5)

    def test_retries_5xx_three_times_then_gives_up(self) -> None:
        with mock.patch.object(sc, "post_reading", return_value=(503, "unavailable")) as fake_post, \
                mock.patch.object(sc.time, "sleep") as fake_sleep:
            ok = sc.post_command_status("https://example.test/api/sensors", "k", "cmd-12345678", "done")

        self.assertFalse(ok)
        self.assertEqual(fake_post.call_count, 3)
        self.assertEqual([call.args[0] for call in fake_sleep.call_args_list], [0.5, 1.0])

    def test_4xx_is_not_retried(self) -> None:
        with mock.patch.object(sc, "post_reading", return_value=(401, "unauthorized")) as fake_post, \
                mock.patch.object(sc.time, "sleep") as fake_sleep:
            ok = sc.post_command_status("https://example.test/api/sensors", "k", "cmd-12345678", "done")

        self.assertFalse(ok)
        self.assertEqual(fake_post.call_count, 1)
        fake_sleep.assert_not_called()

    def test_running_status_is_posted_once_without_blocking_retries(self) -> None:
        with mock.patch.object(sc, "post_reading", side_effect=OSError("down")) as fake_post, \
                mock.patch.object(sc.time, "sleep") as fake_sleep:
            ok = sc.post_command_status(
                "https://example.test/api/sensors", "k", "cmd-12345678", "running", attempts=1
            )

        self.assertFalse(ok)
        self.assertEqual(fake_post.call_count, 1)
        fake_sleep.assert_not_called()


class PollAndDrivePumpsTests(unittest.TestCase):
    def test_pump_starts_then_stops_after_duration_and_retries_done(self) -> None:
        relay_fill = FakeRelay()
        relay_drain = FakeRelay()
        relays = {1: relay_fill, 2: relay_drain}
        deadlines = {1: 0.0, 2: 0.0}
        active: dict[int, str] = {}
        posted: list[tuple[str, str]] = []

        def fake_post(url: str, api_key: str, payload: dict) -> tuple[int, str]:
            status = payload["status"]
            posted.append((url, status))
            if status == "done" and sum(1 for _, s in posted if s == "done") == 1:
                raise OSError("blip on completion")
            return 200, '{"ok":true}'

        pending_responses = [
            FakeResponse({"ok": True, "commands": [{"id": "cmd-12345678", "pump": 1, "durationSec": 15}]}),
            FakeResponse({"ok": True, "commands": []}),
        ]

        with mock.patch.object(sc, "_open", side_effect=lambda req, timeout=5: pending_responses.pop(0)), \
                mock.patch.object(sc, "post_reading", side_effect=fake_post), \
                mock.patch.object(sc.time, "sleep") as fake_sleep, \
                mock.patch.object(sc.time, "monotonic", side_effect=[100.0, 116.0]):
            sc.poll_and_drive_pumps("https://example.test/api/sensors", "k", relays, deadlines, active, False)

            self.assertTrue(relay_fill.is_on)
            self.assertEqual(relay_fill.on_calls, 1)
            self.assertEqual(deadlines[1], 115.0)
            self.assertEqual(active, {1: "cmd-12345678"})
            self.assertEqual([status for _, status in posted], ["running"])

            sc.poll_and_drive_pumps("https://example.test/api/sensors", "k", relays, deadlines, active, False)

        self.assertFalse(relay_fill.is_on)
        self.assertEqual(relay_fill.off_calls, 1)
        self.assertEqual(deadlines[1], 0.0)
        self.assertEqual(active, {})
        self.assertEqual([status for _, status in posted], ["running", "done", "done"])
        self.assertTrue(all(url.endswith("/commands/cmd-12345678/status") for url, _ in posted))
        fake_sleep.assert_called_once_with(0.5)


if __name__ == "__main__":
    unittest.main()
