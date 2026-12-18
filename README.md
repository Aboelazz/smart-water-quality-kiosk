# Smart Water Quality Analysis & AI Water Expert

An Apple-inspired **Smart Water Quality Analysis** dashboard with a bilingual (Arabic/English) **AI Water Expert** chatbot and optional **Raspberry Pi 4** edge hardware integration.

## Architecture

- **Frontend (`index.html`):** HTML, CSS, and Vanilla JavaScript (Tailwind CSS & Chart.js via CDN) featuring live/preview water quality cards (`TDS`, `pH`, `Turbidity`), Egyptian Ministry of Health Decree 458/2007 recommendations, a streaming bilingual Markdown chatbot drawer, and a `0%–100%` potentiometer-style `360°` Sample Gate control.
- **Main Web Backend (`server.js`):** Node.js + Express service serving `index.html`, `/api/water-chat` (Gemini SSE streaming with automatic local Water Expert fallback), `/api/health`, `/api/config`, and `/api/pi/status`.
- **Edge Hardware Service (`pi_edge/server.py`):** Separate Python + FastAPI service designed to run **only on the physical Raspberry Pi 4** (`ADS1115`, `16x2 I2C LCD`, and `GPIO 18` 360° continuous rotation servo). It is **not** deployed to Render as part of the Node.js web service.

---

## Local Development

1. **Install dependencies:**
   ```bash
   npm install
   ```
2. **Configure environment variables:**
   Copy `.env.example` to `.env` and add your real Gemini (or OpenAI) API key:
   ```bash
   cp .env.example .env
   ```
3. **Start the server:**
   ```bash
   npm start
   ```
   Open [http://localhost:3000](http://localhost:3000).

---

## Render Deployment (Node.js Web Service)

1. Push this repository to a GitHub repository with `main` as the default branch.
2. In Render, click **New + -> Web Service** and connect your GitHub repository (or use `render.yaml` Blueprint).
3. Configure the service settings:
   - **Runtime:** `Node`
   - **Branch:** `main` (auto-deploy enabled)
   - **Build Command:** `npm install`
   - **Start Command:** `npm start`
   - **Health Check Path:** `/api/health`
4. Add **Environment Variables** in the Render Dashboard (never commit `.env`):
   - `NODE_ENV` = `production`
   - `GEMINI_API_KEY` = `<your_gemini_api_key>`
   - `PI_API_URL` = `<optional_public_https_tunnel_url>` (see Cloudflare Tunnel below)

> Note: Render automatically injects `PORT`, and `server.js` binds to `0.0.0.0:$PORT`.

---

## Vercel Deployment (Free-Tier Production)

The live deployment runs on **Vercel** (Hobby plan, no credit card required) through the serverless adapter in `api/[...path].js`, which re-exports the Express app from `server.js`. Every push to `main` on GitHub automatically deploys. Configure `GEMINI_API_KEY` (and optionally `PI_API_URL`) under **Project → Settings → Environment Variables** in Vercel — never commit secrets to Git.

`server.js` still runs standalone with `npm start` for local development and Render: it only binds a port when executed directly (`require.main === module`), so importing it as a serverless handler has no side effects.

---

## Install as App (PWA)

The site is installable as a Progressive Web App (`manifest.webmanifest`, `service-worker.js`, icons in `icons/`).

- **iPhone (Safari):** open the site, tap **Share** → **Add to Home Screen** → **Add**. iOS has no install prompt; this is the supported flow. The app launches standalone as "Smart Water" with its own icon.
- **Android (Chrome):** use the **Install app** prompt (or menu → **Install app / Add to Home screen**).
- **Offline behavior:** the service worker caches only the static shell (HTML, manifest, icons). API responses (`/api/*`) are **never** cached — sensor/chat data always comes from the network, and the dashboard shows its Preview/offline state when the Pi is unreachable. Bump `CACHE_NAME` in `service-worker.js` whenever the shell changes.

---

## Connecting Raspberry Pi 4 Securely (Cloudflare Tunnel)

`pi_edge/server.py` runs locally on your Raspberry Pi 4 on port `8000`. Because a hosted Render server cannot reach private LAN addresses (`192.168.x.x`), expose the Pi safely over HTTPS using **Cloudflare Tunnel** instead of port-forwarding or publishing local IPs:

1. Deploy `pi_edge/` to your Raspberry Pi 4 and ensure `water-kiosk.service` is listening on `127.0.0.1:8000`.
2. On the Raspberry Pi 4, install `cloudflared` and start a tunnel:
   ```bash
   cloudflared tunnel --url http://localhost:8000
   ```
   *(For a permanent hostname, create a Named Tunnel in Cloudflare Zero Trust pointing your subdomain, e.g. `https://pi-kiosk.yourdomain.com`, to `http://localhost:8000`.)*
3. Copy the HTTPS tunnel URL into Render's `PI_API_URL` environment variable.
4. The hosted dashboard will automatically fetch telemetry over `HTTPS` and stream updates over `WSS` (`wss://...`). In cloud/production mode, `server.js` disables local LAN/ARP scanning and blocks private IP probing.

---

## Git Workflow for Future Updates

After editing files locally on Windows:
```bash
git status
git add .
git commit -m "Describe your update"
git push origin main
```
Pushing to `main` automatically triggers a fresh build and deployment on Render.
