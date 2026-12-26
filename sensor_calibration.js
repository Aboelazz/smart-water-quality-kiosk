// Legacy calibration for OLD Pi clients, measured against a bottled mineral
// water reference (TDS 127 ppm, pH ~7.3, clear).
//
// Updated Pi clients (calibration_v2, see pi_edge/calibration.json) compute
// calibrated engineering values on-device and send calibration_version: 2,
// so server.js skips this module for them. It stays for older Pis that still
// send readings computed with their built-in defaults.
//
// Worked out from the live reference readings (TDS 39.5, pH 8.15, NTU 10.4
// as sent by the old Pi):
//   TDS: conditioned V ~0.095 V gives 39.5 ppm with the old curve;
//        x3.2152 on the reported value maps it to 127 ppm
//   pH:  conditioned V ~1.79 V; a neutral point of 1.978 V maps it to 7.3
//   NTU: conditioned V ~1.62 V in clear water, so clear baseline = 1.62 V
//
// To recalibrate later: update pi_edge/calibration.json on the Pi (v2) and
// keep these constants in sync for legacy payloads.

const TDS_FACTOR = 3.2152;         // multiplies the old Pi-reported TDS
const PH_NEUTRAL_VOLTAGE = 1.978;  // conditioned voltage that means pH 7
const PH_SLOPE = -5.7;             // kept from the original probe setup
const TURB_CLEAR_VOLTAGE = 1.624;  // conditioned voltage in clear water

function clamp(v, lo, hi) {
  return Math.min(hi, Math.max(lo, v));
}

function tdsVoltageFromPpm(ppm) {
  // Inverse of TDS = (133.42*V^3 - 255.86*V^2 + 857.39*V) * 0.5 at 25C.
  // Newton iterations on the cubic; V stays in a sane 0..3 range.
  const target = Math.max(0, ppm) * 2;
  let v = clamp(ppm / 400, 0, 3);
  for (let i = 0; i < 24; i++) {
    const f = 133.42 * v * v * v - 255.86 * v * v + 857.39 * v - target;
    const d = 400.26 * v * v - 511.72 * v + 857.39;
    const step = f / d;
    v = clamp(v - step, 0, 3);
    if (Math.abs(step) < 1e-6) break;
  }
  return v;
}

function applyCalibration(reading) {
  if (!reading) return reading;
  const tds = clamp(Math.round(reading.tds * TDS_FACTOR * 10) / 10, 0, 10000);

  // pH: recover conditioned voltage from the Pi value, redo with new neutral.
  const vPh = 2.5 + (reading.ph - 7.0) * (3.5 / PH_SLOPE);
  const ph = clamp(Math.round((7.0 + (vPh - PH_NEUTRAL_VOLTAGE) * (PH_SLOPE / 3.5)) * 100) / 100, 0, 14);

  // Turbidity: conditioned V = clear - NTU/4.2 (old formula), redo with new clear.
  const vTurb = 4.1 - reading.turbidity / 4.2;
  const rawTurbidity = (TURB_CLEAR_VOLTAGE - vTurb) * 4.2;
  const turbidity = clamp(Math.round(Math.max(0, rawTurbidity) * 100) / 100, 0, 1000);

  return { tds, ph, turbidity };
}

module.exports = { applyCalibration, TDS_FACTOR, PH_NEUTRAL_VOLTAGE, TURB_CLEAR_VOLTAGE };
