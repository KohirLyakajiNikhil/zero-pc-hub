# __APP_TITLE__

A zero-dependency fullstack starter scaffolded on the Zero-PC hub VM.

- `server.js` — Node HTTP server with static files, JSON API, and file-backed storage
- `public/` — frontend (`index.html`, `styles.css`, `app.js`)
- `data/items.json` — persisted items (created on first write)

## Run

```bash
PORT=8100 HOST=100.85.40.17 node server.js
```

On the hub use the **deploy_web_project** tool (or the Deploy button for this project in the app's
Build tab) to pull the repo, install dependencies and (re)start the systemd service on the
Tailscale IP, then open the returned `http://<tailscale-ip>:<port>/` URL.
