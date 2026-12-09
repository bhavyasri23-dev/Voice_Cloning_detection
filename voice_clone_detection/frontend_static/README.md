# VoxGuard static frontend

This is a standalone HTML, CSS, and JavaScript prototype. It has no React, Vite, Node.js, npm, build step, or external runtime dependency. All styles and scripts are loaded by relative paths from `index.html`.

## Run locally

From this directory, run:

```powershell
py -m http.server 5500
```

Then open <http://localhost:5500/>. If starting from the project root instead, run `py -m http.server 5500` there and open <http://localhost:5500/frontend_static/>. Stop any existing server using port 5500 first; it may be serving a different folder.

## Pages and prototype behavior

- Home: project introduction and navigation to analysis.
- Dashboard: explicitly labeled illustrative demo statistics and chart.
- AI Voice Detection: local file selection, playback, and optional browser microphone recording. Detection remains unavailable until an API is connected; the page never fabricates a verdict or uploads audio.
- Cybersecurity Analysis: response buttons demonstrate simulated actions only.
- Detection History: explicitly labeled demo rows with working search and result filters.
- Model Performance: intentionally empty until verified metrics are connected.
- About Project: objectives, detection and security layers, and technologies.

Use the sidebar links to navigate. Microphone recording generally requires `localhost` or HTTPS and browser permission. Audio preview uses the browser's native media player.

## Integration boundary

No backend request is made by this static prototype. The app does not claim that model inference, security enforcement, or project metrics are connected.
