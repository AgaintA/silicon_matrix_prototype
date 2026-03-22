# Silicon Matrix Prototype

This is a playable MVP for the design in `Silicon Matrix.md`.

The current prototype is built to validate four core loops:

- continuous multi-agent activity
- survival pressure plus social interaction
- short-term memory plus persistent beliefs
- nightly reflection plus mission rewriting

## Stack

- Backend: `FastAPI`
- Frontend: plain `HTML / CSS / JS`
- Default agent mind: rule-based
- Optional next-step mind: `Ollama`
- Optional network mind: OpenAI-compatible chat completion API

## Directory

```text
silicon_matrix_prototype/
  backend/
    app.py
    simulation.py
    minds.py
    memory.py
  static/
    index.html
    styles.css
    app.js
  tools/
    validate_phase1.py
  data/
    memory/
  requirements.txt
```

## Features In The Current Build

- 2D grid world
- day / night cycle
- resources: `berry`, `tree`, `stone`
- hazard zones with health / sanity / energy pressure
- agent actions: `move`, `gather`, `give`, `talk`, `build`, `rest`, `offer_trade`, `accept_trade`, `decline_trade`, `offer_aid`, `accept_aid`, `decline_aid`
- agent stats:
  - `energy`
  - `health`
  - `sanity`
  - `boredom`
  - `social_reward`
- nightly mission update
- intrinsic curiosity reward for discovery, social novelty, and construction
- evolving personality vector:
  - `curiosity`
  - `altruism`
  - `ambition`
  - `stability`
- nightly long-term memory archival and relevance-based memory retrieval
- motivation engine that exposes internal tensions instead of assigning explicit tasks
- explicit cognitive loop: perception -> retrieval -> state update -> motivation mapping -> decision -> action -> environment feedback
- feedback adaptation that nudges future motivation weights based on recent outcomes
- nightly consolidation that turns repeated feedback patterns into more stable motivational bias
- social commitment loop:
  - trade proposal
  - acceptance / decline
  - fulfillment / breach
- aid commitment loop:
  - offer rescue under danger
  - accept or refuse aid
  - fulfill or break the rescue promise
- danger-aware aid behavior and evacuation pressure
- mission timeline per agent
- motivation timeline per agent
- identity drift signal per agent
- mission atlas view for system-wide role emergence
- whole-system motivation heatmap and experiment-integrity panel
- persistent JSON memory snapshots under `data/memory/`
- swappable mind layer:
  - `rule`
  - `ollama` with fallback to rule
  - `remote` with fallback to rule
  - `ollama` or `remote` with `SILICON_MATRIX_STRICT_LLM=true` for strict no-rule-takeover mode

## Run

From the project root:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
```

Open:

`http://127.0.0.1:8000`

## Run With Ollama

If you already have Ollama running locally, you can switch the mind mode:

```powershell
$env:SILICON_MATRIX_MIND="ollama"
$env:SILICON_MATRIX_STRICT_LLM="true"
$env:SILICON_MATRIX_OLLAMA_MODEL="qwen2.5:7b"
$env:SILICON_MATRIX_OLLAMA_HOST="http://127.0.0.1:11434"
python -m uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
```

If the Ollama call fails, the system falls back to the rule-based mind automatically.

For the emergence experiment, `ollama` or `remote` should be treated as the primary modes.
`rule` is now best understood as a heuristic fallback and debugging baseline, not the intended final cognition loop.

## Run With A Network Model

The backend also supports an OpenAI-compatible chat completions endpoint.

```powershell
$env:SILICON_MATRIX_MIND="remote"
$env:SILICON_MATRIX_STRICT_LLM="true"
$env:SILICON_MATRIX_REMOTE_MODEL="MiniMax-M2.7-highspeed"
$env:SILICON_MATRIX_REMOTE_BASE_URL="https://api.minimaxi.com/v1"
$env:SILICON_MATRIX_REMOTE_API_KEY="your_api_key_here"
python -m uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
```

This also works with compatible gateways, as long as they expose:

`POST /chat/completions`

You can also copy values from:

`.env.example`

In strict mode, if the model fails, the agent does not hand control back to the rule mind.
Instead it preserves mission continuity and enters a cautious hold state until the model responds again.

## What Gets Persisted

After the simulation starts running, the backend writes JSON memory files to:

`data/memory/`

These files include:

- per-agent mission
- current beliefs
- recent short memory
- inventory
- survival and motivation stats
- a world summary file

## API

- `GET /api/state`
  - full world snapshot for the game UI
- `GET /api/config`
  - active provider configuration summary
- `GET /api/metrics`
  - lightweight monitoring snapshot with world phase, provider health, and per-agent model-call summaries
- `POST /api/reset`
  - reset the world to a fresh seed state

## Phase 2 Social Loop

The world now includes a minimal contract layer for early social differentiation:

- agents can propose trades to nearby minds
- open offers can be accepted or declined
- accepted commitments can later be fulfilled or breached
- fulfillment strengthens bonds and stability
- breach damages bonds and becomes part of memory
- the UI surfaces active commitments and recent commitment events

## Phase 1 Validation

To validate the base loop and physical invariants for the first 3 in-world days:

```powershell
python tools/validate_phase1.py --days 3
```

This checks:

- agent positions stay in bounds
- stats remain in valid ranges
- inventories never go negative
- buildings and resources stay in bounds
- actions stay within the allowed action set
- movement never jumps more than one tile per axis in a single tick

## Experiment Goal

This prototype is being shaped as an emergence experiment rather than a task-execution game.

The working hypothesis is:

`continuous loop + persistent memory + open social world + intrinsic curiosity`

may produce agents that gradually stop behaving like interchangeable survival bots and begin to form:

- differentiated personalities
- stable self-beliefs
- role-seeking behavior
- self-updated mission statements

The LLM-facing path now uses a motivation engine rather than task instructions.
The prompt passes internal pressures such as safety, novelty, social pull, continuity, ambition, and uncertainty,
plus dynamic sampling values like temperature and penalty terms.
The intended behavior is that the model chooses its next orientation from tension and memory, not from a coded objective.

See:

- `EXPERIMENT_PROTOCOL.md`

## Suggested Next Steps

- replace the prompt fallback logic with a stronger structured planner
- persist vector memory in ChromaDB or FAISS
- add promises beyond trade, conflict, and danger zones
- add more building types and world affordances
- connect a richer dialogue UI and timeline browser
