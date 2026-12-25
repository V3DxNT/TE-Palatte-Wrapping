# Frontend (Monitoring Dashboard & HMI)

This directory is reserved for the dedicated web/HMI frontend as the AI-Driven Pallet Wrapping Station transitions from prototype to production.

## Current Prototype
The working monitoring dashboard currently lives at the repository root in [app.py](../app.py) (Streamlit with TE Connectivity theme configured in [.streamlit/config.toml](../.streamlit/config.toml)):

```bash
streamlit run app.py
```

## Planned Evolution
When moving to a decoupled frontend (e.g., React / Next.js / Vite):
- Place the web app source code, `package.json`, and build config in this folder.
- Consume the FastAPI backend exposed by [api/main.py](../api/main.py) (`/health`, `/programs`, `/inspect`, `/history`, `/metrics`, `/feedback`).
- Keep industrial operator workflows front-and-center: live camera feed, quality-gate alerts, S/M/L program confirmation, overhang/stability warnings, PLC register preview, and performance KPIs.
