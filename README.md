# Eros Automation

## Setup (Python 3.11)

### 1) Create a virtual environment (venv)

# from the project folder (the one containing requirements.txt)
python3.11 -m venv .venv

### 2) Activate the venv

# Linux / macOS
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

### 3) Install dependencies

python -m pip install --upgrade pip
pip install -r requirements.txt

### 4) Run (two terminals)

# Terminal 1 (MCP server)
python main.py mcp

# Terminal 2 (Web app)
python app.py

## Run

Two-process setup (recommended):

- Terminal 1 (MCP server): `python main.py mcp`
- Terminal 2 (Web app): `python app.py`

The web app connects to the MCP server over SSE (see `modules/config.py`).

Runtime data is written under `data/`:

- `data/uploads/` user uploads
- `data/outputs/` generated images/audio
- `data/memory/` session + long-term memory JSON

## AI architecture

### Agent architecture (core pipeline)

- **Orchestrator**: `modules/agent.py` (`ErosAgent`)
  - Loads the reasoning LLM (Transformers) once per process (`modules/inference.py`)
  - Connects to MCP server over SSE and discovers available tools
  - Iteratively: prompts the reasoning model → parses tool calls → executes MCP tools → feeds tool results back to the model
- **Inference**: `modules/inference.py`
  - Uses `REASONING_MODEL_ID` + dtype from `modules/config.py`
  - Produces either plain text or structured tool calls (see Tool usage below)
- **Planner**: `modules/planner.py`
  - Holds iteration limits / control knobs (kept behavior-identical to current loop)

### Tool usage (MCP)

- **Transport**: SSE
  - **MCP server**: `modules/infra/mcp_server.py` (FastMCP, runs at `http://<host>:<port>/sse`)
  - **MCP client**: `modules/agent.py` connects using `MCP_SERVER_URL` from `modules/config.py`
- **Tool contract**:
  - The reasoning model is instructed (via `SYSTEM_PROMPT`) to emit:
    - `<tool_call>{"name":"tool","arguments":{...}}</tool_call>`
  - `modules/tools.py` parses this into executable calls.
- **Tools exposed** (names preserved):
  - `colorize_image(image_path)`
  - `make_grayscale(image_path)`
  - `change_background(image_path, background_description)`
  - `text_to_image(prompt)`
  - `voice_clone(prompt, voice_file_path, voice_id, language)`
  - `voice_remix_rafi(input_audio_path)`

### Memory design

- **Session memory**: `modules/memory.py` (`SessionManager`)
  - Persists to `data/memory/sessions.json`
  - Stores the chat transcript + tool call metadata per session id
- **Long-term memory**: `modules/memory.py` (`LongTermMemory`)
  - Persists to `data/memory/long_term_memory.json`
  - Stores lightweight recent summaries per `user_id`

### Flow diagram

```mermaid
flowchart LR
  UI[FastAPI Web UI<br/>modules/infra/web_app.py] -->|POST /api/chat| AG[ErosAgent.process<br/>modules/agent.py]
  AG -->|SSE client| MCP[(MCP Server SSE<br/>/sse)]
  MCP --> TOOLS[Tools: colorize/grayscale/background<br/>text_to_image/voice_clone/voice_remix]
  TOOLS --> OUT[data/outputs]
  UI --> UP[data/uploads]
  AG --> MEM[data/memory<br/>sessions.json + long_term_memory.json]
  OUT --> UI
```


