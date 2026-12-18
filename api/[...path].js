// Vercel serverless entry point: every /api/* request is handled by the
// existing Express app exported from ../server.js (same routes, same behavior).
module.exports = require('../server.js');
