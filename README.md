# llm-project · MLOps Week 1: run a tiny LLM, local vs Docker

A small but complete AI system you can run on a laptop:

```
Browser ──> web (TypeScript, nginx) ──/api──> api (FastAPI) ──/generate──> model (TinyGPT, PyTorch)
                                                  │
                                                  └──> db (PostgreSQL): conversations, messages, request_logs
```

- **model/**: TinyGPT, a character-level GPT (0.82 M parameters) trained on Tiny Shakespeare
  (public domain) in about 3.5 minutes on a laptop CPU. Served over HTTP on port 8001.
- **api/**: FastAPI. Calls the model, saves every prompt and response, logs every request,
  and exports all conversations as a dataset (CSV or JSONL). Port 8000.
- **web/**: TypeScript + Vite page: chat, conversation history, request logs, dataset download.
- **db**: PostgreSQL 16.

The trained weights are already in `model/weights/`, so you can skip training if you are short on time.

## The goal of this week

Run the same system twice and compare:

1. **Without Docker** (the hard way): [docs/01-local-run.md](docs/01-local-run.md)
2. **With Docker** (the easy way): [docs/02-docker-run.md](docs/02-docker-run.md)

Week 2 will take the Docker version to a real server with a domain name.

## Quick start with Docker

You only need Docker Desktop (macOS, Windows) or Docker Engine (Linux).

```bash
cp .env.example .env              # then change POSTGRES_PASSWORD in .env
docker compose up -d --build      # first time: a few minutes
docker compose ps                 # wait until every service is "healthy"
```

Open http://localhost:8080

Stop it with `docker compose down` (your data is kept) or `docker compose down -v` (data is deleted).

## Quick start without Docker (macOS)

Short version. The full guide with every error you may hit is in [docs/01-local-run.md](docs/01-local-run.md).

```bash
# PostgreSQL
brew install postgresql@16 && brew services start postgresql@16
psql postgres -c "CREATE USER llm WITH PASSWORD 'llm';" && createdb -O llm llm

# Terminal 1: model
cd model && python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train.py                 # optional, weights are included
uvicorn server:app --port 8001

# Terminal 2: api
cd api && python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export DATABASE_URL="postgresql+psycopg://llm:llm@localhost:5432/llm"
export MODEL_URL="http://localhost:8001"
uvicorn app.main:app --port 8000

# Terminal 3: web
cd web && npm install && npm run dev     # open the URL it prints (usually http://localhost:5173)
```

## API endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/api/health` | Status of api, database and model |
| GET | `/api/model` | Model size and settings |
| POST | `/api/chat` | `{"prompt": "ROMEO:", "conversation_id": null, "max_new_tokens": 200, "temperature": 0.8}` |
| GET | `/api/conversations` | List conversations |
| GET | `/api/conversations/{id}` | One conversation with its messages |
| DELETE | `/api/conversations/{id}` | Delete a conversation |
| GET | `/api/logs?limit=50` | Latest request logs |
| GET | `/api/stats` | Counts and average model time |
| GET | `/api/dataset/export?format=jsonl` | All prompt/response pairs (`format=csv` also works) |

Interactive docs: http://localhost:8000/docs

## Settings (environment variables)

| Variable | Used by | Default | Meaning |
|---|---|---|---|
| `DATABASE_URL` | api | `postgresql+psycopg://llm:llm@localhost:5432/llm` | Where PostgreSQL is |
| `MODEL_URL` | api | `http://localhost:8001` | Where the model service is |
| `CORS_ORIGINS` | api | `http://localhost:5173` | Web origins allowed to call the API directly |
| `TORCH_THREADS` | model | `2` (compose sets `4`) | CPU threads for PyTorch. A tiny model is faster with few threads |
| `API_URL` | web (dev only) | `http://localhost:8000` | Where Vite forwards `/api` |
| `POSTGRES_*`, `*_PORT` | compose | see `.env.example` | Database login and the ports opened on your computer |

## Common commands

| Command | What it does |
|---|---|
| `docker compose up -d --build` | Build images, start everything in the background |
| `docker compose ps` | Status and health of each service |
| `docker compose logs -f api` | Follow one service's logs (Ctrl + C to stop watching) |
| `docker compose exec db psql -U llm -d llm` | SQL shell inside the database container |
| `docker compose exec api sh` | Shell inside the api container |
| `docker compose restart api` | Restart one service |
| `docker compose down` | Stop and remove containers, keep data |
| `docker compose down -v` | Stop and remove containers AND delete data |
| `docker ps`, `docker images` | Containers and images on this computer |
| `docker system df`, `docker system prune` | Disk use, clean up |

## Folder map

```
llm-project/
├── model/              gpt.py, train.py, inference.py, server.py, weights/, Dockerfile
├── api/                app/main.py (endpoints), app/db.py (tables), Dockerfile
├── web/                index.html, src/*.ts, vite.config.ts, nginx.conf, Dockerfile
├── docker-compose.yml  the 4 services, 1 network, 1 volume
├── .env.example        copy to .env
├── docs/               step-by-step guides (local run, Docker run)
├── screenshots/        real terminal screenshots used in the slides (raw/ holds the text output)
├── slides/             the lecture deck (week1-local-vs-docker.pptx) and its generator
├── tools/termshot.py   draws the terminal screenshots with the red boxes
└── TEACHER-DEMO.md     what to type and say during the live demo
```

## Troubleshooting

| You see | Do this |
|---|---|
| `No matching distribution found for torch==2.15.0` | Your Python is too old. Use `python3.12 -m venv .venv` |
| `Database not ready ... OperationalError` | Start PostgreSQL: `brew services start postgresql@16` |
| `address already in use` | `lsof -i :8001` then `kill <PID>` |
| `required variable POSTGRES_PASSWORD is missing` | `cp .env.example .env` |
| Docker replies are slow | Check `TORCH_THREADS` in `.env` (4 is a good value) |
| `Cannot connect to the Docker daemon` | Open Docker Desktop and wait until it is running |
