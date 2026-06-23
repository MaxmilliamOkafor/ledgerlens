# Deploying LedgerLens

## Scoring API (Render / Railway)
Start command: `uvicorn ledgerlens.api:app --host 0.0.0.0 --port $PORT`
The model trains on first request (a few seconds) and is cached in process.
Swagger UI is at `/docs`.

## What-if simulator (Streamlit Cloud / HF Spaces)
Repo `MaxmilliamOkafor/ledgerlens`, main file `app/streamlit_app.py`.
No secrets needed — data is synthetic and the model trains on load (cached).

## Pretty URLs — maxmilliamlabs-ai.web.app/ledgerlens
Firebase `firebase.json` redirect to the simulator (and optionally the API):
```json
{ "source": "/ledgerlens", "destination": "https://<your-app>.streamlit.app", "type": 302 }
```
