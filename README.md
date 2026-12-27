# Smart Water Quality Analysis — AQUA-EDGE Kiosk

A dashboard for water quality readings (TDS, pH, turbidity) with a bilingual
(Arabic/English) water expert chatbot. A Raspberry Pi 5 reads the sensors,
classifies the water on-device, and sends live readings to the website every
few seconds; the pumps can also be controlled from the page.

Hardware on the Pi: ADS1115 16-bit ADC (TDS=A0, pH=A1, Turbidity=A2), 16×2
I2C LCD, 4-channel relay module (IN1 fill pump, IN2 drain pump, IN3/IN4 spare
for fans), solenoid drain valve and rinse/UV chamber for the sample path.
There is no servo in this build.

Parts of the project:

- `index.html` — the whole page: dashboard cards, charts, pump controls,
  chatbot, and PWA files (`manifest.webmanifest`, `service-worker.js`, `icons/`).
- `server.js` — Node.js/Express backend: serves the page, chat API
  (`/api/water-chat`), health/config endpoints, and the sensor endpoints below.
- `pi_edge/sensor_client.py` — runs on the Pi, reads the ADS1115, shows
  readings on the LCD, drives the pump relays, and pushes to the website.
- `pi_edge/server.py` — local FastAPI service for running the Pi on its own
  network without the website, with the on-device classifier (below).
  Not needed for the normal cloud-push setup.

### Classification (Edge AI)

Three models were benchmarked on the Decree 458/2007 rules: Random Forest,
Decision Tree, and Logistic Regression (see `ml_pipeline/`). The deployed
model is **Logistic Regression (~2 KB, `pi_edge/models/logistic_regression.joblib`)**.
It runs offline on the Raspberry Pi 5 in `pi_edge/ml_predict.py`:

- Uses joblib/scikit-learn when installed, otherwise the exported NumPy
  weights (`pi_edge/models/logistic_weights.npz`) without pandas, otherwise
  the Decree 458/2007 rules. All three paths return the same verdict shape.
- Features match training: pH (temperature-corrected to 25 °C), TDS
  (already compensated in the probe conversion), turbidity. Spikes are
  median-filtered and out-of-range/NaN inputs are clamped or marked
  `unknown` and never `safe`.
- Each reading pushed to `/api/sensors/ingest` includes `ml`
  (`band`, `ml_potability`, `ml_prob_potable`, `ml_confidence`,
  `ml_source`, `safe`) and `temperature_c`. The dashboard's **Edge AI**
  panel and the AI Water Expert chat both use these live values.
- The Decree band is computed separately from the ML verdict: `potable`
  (Class 0), `borderline` (one moderate exceedance), `unsafe` (severe or
  two or more moderate exceedances; pH < 6 or > 9, TDS > 1500 ppm,
  turbidity > 5 NTU, moderate pH 6–6.5 / 8.5–9, TDS 1000–1500, turbidity
  1–5). `safe` is true only when the model says potable **and** the Decree
  band is potable.

Filter classes: **Class 0** no stage · **Class 1** 3-stage ·
**Class 2** 5-stage · **Class 3** 7-stage RO. A separate warning fires when
pH is outside 6.5–8.5. Calibrated against bottled mineral water the kiosk
reads about TDS 127–130 ppm, pH 7.3–7.8, turbidity ≤ 1.0 NTU.

Note: the sensors measure physical/chemical parameters only. They do not
detect bacteria or heavy metals.

Run the offline ML/Pi-client and pump-command tests on any machine
(Python 3.10+ and Node.js 18+):

```bash
python -m unittest discover -s pi_edge -p "test_*.py" -v
node --test test/pump_commands.test.js
```

## Run it on your computer

You need Node.js 18 or newer.

```bash
npm install
copy .env.example .env   # Windows: copy, macOS/Linux: cp
npm start
```

Then edit `.env` and fill in your keys (explained below), and open
http://localhost:3000. Without keys the page still works: sensor readings
show sample data and the chat answers from a built-in offline mode.

## Settings (`.env`)

Copy `.env.example` to `.env` and fill what you need:

| Variable | What it is |
|---|---|
| `GEMINI_API_KEY` | Google Gemini key for the chatbot. Get one at https://aistudio.google.com/apikey |
| `OPENAI_API_KEY` | Optional alternative if you don't have a Gemini key |
| `PORT` | Port for local run (default 3000). Hosting services set this for you. |
| `MONGODB_URI` | MongoDB Atlas connection string. Stores the latest sensor reading so it survives server restarts. |
| `SENSOR_INGEST_KEY` | A long random string you invent. The Pi must send the same value. |

Never put real keys in Git. `.env` is already ignored by `.gitignore`.

## Deploy on Vercel (what the live site uses)

1. Push this repo to GitHub.
2. In Vercel: **Add New → Project**, import the repo. Framework preset can
   stay as detected; `vercel.json` and `api/[...path].js` handle routing.
3. In **Settings → Environment Variables** add `GEMINI_API_KEY`,
   `MONGODB_URI`, and `SENSOR_INGEST_KEY` (Project → Settings → Environment
   Variables). Redeploy after adding them.
4. Every push to `main` deploys automatically.

MongoDB Atlas free tier is enough: create a free (M0) cluster, add a database
user, and under **Network Access** allow `0.0.0.0/0` (Vercel functions have
rotating IPs). Copy the connection string from **Connect → Drivers**.

`npm start` also works on Render (`render.yaml` is included), but the live
site currently runs on Vercel.

## Raspberry Pi 5 (live sensors + pumps)

The Pi reads three sensors through a 16-bit ADS1115 ADC:

- TDS → A0, direct (no divider)
- pH → A1, through a 10kΩ + 10kΩ divider (code multiplies by 2.0)
- Turbidity → A2, through a 10kΩ + 10kΩ divider (code multiplies by 2.0)

`sensor_client.py` takes 15 samples per sensor, uses the median, converts to
ppm / pH / NTU, shows them on the 16×2 I2C LCD, and pushes them to
`/api/sensors/ingest` every ~3 seconds. It also drives the relay module:
IN1 (GPIO 17, fill pump) and IN2 (GPIO 27, drain pump), 15 seconds per run,
only one at a time; IN3/IN4 (GPIO 22/23) are wired for fans and currently
unused. Pump buttons are on the website under **Water Pump Controls**.
If a completion report is lost (network drop or Pi restart), the server
automatically marks the run timed out after 15s + 15s grace and re-enables
the buttons; the Pi also retries failed completion reports, and the browser
unlocks itself as a final fallback.

To put it on a Pi (flat layout in `~/water_kiosk`):

```bash
scp pi_edge/sensor_client.py pi_edge/ml_predict.py pi_edge/config.json \
    pi_edge/calibration.json pi_edge/deploy_ml.sh pi_edge/apply_calibration.sh \
    pi_edge/diagnose_calibrate.py pi_edge/fix_pi.sh \
    pi_edge/aqua-edge-sensor.service pi_edge/.env.example \
    pi@<pi-ip>:~/water_kiosk/
scp -r pi_edge/models pi@<pi-ip>:~/water_kiosk/
ssh pi@<pi-ip>
cd ~/water_kiosk
cp .env.example .env   # skip if .env already exists; set SENSOR_INGEST_KEY to match Vercel
python3 -m venv --system-site-packages venv
venv/bin/pip install adafruit-blinka adafruit-circuitpython-ads1x15 RPLCD gpiozero lgpio smbus2
sed "s/PI_USER_PLACEHOLDER/$USER/g" aqua-edge-sensor.service | sudo tee /etc/systemd/system/aqua-edge-sensor.service
sudo systemctl daemon-reload
sudo systemctl enable --now aqua-edge-sensor.service
bash deploy_ml.sh          # checks deps, calibration v2, runs smoke tests, restarts service
journalctl -u aqua-edge-sensor.service -f
```

Updating an existing Pi: copy the same files (the `.env`, `venv/` and systemd
service are already there) and run `bash deploy_ml.sh` on the Pi. It backs up
the old `calibration.json`, upgrades it to v2, smoke-tests the model and
restarts `aqua-edge-sensor.service`. The dashboard Edge AI panel switches from
"Awaiting ML payload" to live potable/not-potable, confidence and Decree band
as soon as the first v2 reading arrives (or after a browser refresh of the
service worker cache `smart-water-v5`).

To recalibrate against live probes, submerge them in the reference bottled
mineral water (label TDS 127 ppm, pH ~7.3, clear) and run the one-command fix
on the Pi:

```bash
cd ~/water_kiosk
bash fix_pi.sh
```

`fix_pi.sh` runs `deploy_ml.sh` (no double restart), checks that no stray
`sensor_client.py` process is holding the old code, stops the service and
prints 15 consecutive raw ADS1115 voltages (A0 TDS, A1 pH, A2 turbidity) with
median/std/min/max/p2p. It solves `tds_k_value` (with temperature
compensation), `ph_neutral_voltage` (target pH 7.3, clamped 0–14) and
`turbidity_clear_voltage` (clear water ≤ 0.5 NTU) from the live medians,
verifies each formula still responds in both directions to voltage changes,
backs up `calibration.json`, writes v2 atomically, restarts the service, shows
`journalctl -u aqua-edge-sensor.service -n 20 --no-pager` and checks that a
fresh v2 + ML payload reached the cloud. A flatlined or rail-saturated channel
(such as a stuck or dried-out pH probe) is warned about and left untouched
instead of being given a fake perfect reading; fix the probe/wiring and rerun.
For a read-only report that changes nothing, run
`venv/bin/python diagnose_calibrate.py`.

`calibration.json` carries `"calibration_version": 2`, which tells the
server the Pi already converted raw voltages using the probe constants
(`tds_k_value 3.2152`, `ph_neutral_voltage 1.978`,
`turbidity_clear_voltage 1.624`) so it skips the legacy conversion in
`sensor_calibration.js`. Older Pi clients that do not send the version keep
using the legacy conversion on the server. `apply_calibration.sh` rewrites
`calibration.json` with the same calibrated constants and refuses to run on
an old `sensor_client.py`.

To test without hardware, run `WATER_KIOSK_SIMULATE=1 python pi_edge/sensor_client.py`.
Simulated mode feeds reference mineral-water voltages derived from the
calibration constants, so the full conversion + Edge AI pipeline produces
TDS ~127 ppm, pH ~7.3, turbidity 0.2 NTU.

The client connects directly when it can. If the Pi sits behind a proxy
(for example shared internet from another computer), set `https_proxy` /
`http_proxy` in the service file — the client falls back to it automatically.

## Phone install (PWA)

- **iPhone:** open the site in Safari → Share → **Add to Home Screen**.
- **Android:** Chrome menu → **Install app**.

The service worker caches only the page shell (HTML, icons, manifest).
Sensor readings and chat answers are never cached and always come from the
network, so the page correctly shows offline/preview state when no live
data is arriving.

## Sharing this folder as a zip

If you zip the project to send it to someone, leave these out (they are
local-only and regenerated on a new machine):

- `.env` and `.env.local` — your real keys. Never share these.
- `node_modules/` — recreated by `npm install`.
- `pi_edge/__pycache__/` and any `*.log` files.

Everything else in this folder is safe to share.

## Updating the site

```bash
git add .
git commit -m "what you changed"
git push origin main
```

That's it — Vercel deploys the new version on its own.
