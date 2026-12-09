# VoxGuard frontend

Standalone React + Vite frontend for the voice cloning impersonation detection
project. It is intentionally separate from the existing `web/` test page and
Python backend.

## Install and run

Use Node.js 20.19+ or 22.12+ with npm, then run from this `frontend` directory. These are the current Vite requirements: [Vite getting started](https://vite.dev/guide/).

```powershell
npm install
npm run dev
```

Open the local URL printed by Vite (normally `http://127.0.0.1:5173`). To make a
production bundle:

```powershell
npm run build
npm run preview
```

## Page checks

- `/` Home: follow the detection and project links; review the threat and workflow sections.
- `/dashboard`: confirm summary cards and activity chart are visibly marked demo data; use New analysis.
- `/detect`: upload an audio file, play it back, record a short clip (grant microphone permission), remove it, and press Detect voice. Until the API is enabled, the page must show a disconnected-backend message rather than a verdict.
- `/security`: choose each response action and press Simulate. The confirmation should say that no real security action ran.
- `/history`: search demo filenames, filter REAL/FAKE/UNCERTAIN, paginate, and clear filters.
- `/performance`: confirm metrics and matrix cells remain blank with an explanation until validated backend metrics exist.
- `/about`: review project objectives, detection/prevention layers, and the technology stack.

## Future API connection

`src/services/api.js` contains Axios placeholders for `POST /api/detect`,
`POST /api/security/analyze`, `GET /api/history`, and `GET /api/model/metrics`.
The current Python API exposes different routes, so this frontend does not
connect to it or claim to return live detection results. Only after those
matching routes are implemented should `.env` be configured, for example:

```text
VITE_API_BASE_URL=http://127.0.0.1:8000
VITE_API_ENABLED=true
```

Restart Vite after changing environment variables. The security actions remain
UI simulations until a real, reviewed enforcement workflow is separately
implemented.
