# Eros Automation

Two-process setup:

- Terminal 1 (MCP server): `python scripts/run_mcp.py`
- Terminal 2 (Web app): `python scripts/run_web.py`

The web app connects to the MCP server over SSE (see `src/eros_automation/config/settings.py`).

Runtime data is written under `data/`:

- `data/uploads/` user uploads
- `data/outputs/` generated images/audio
- `data/memory/` session + long-term memory JSON

