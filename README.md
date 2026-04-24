# ROBAT Forwarder

Standalone Discord forwarder service for ROBAT.

It listens to configured Discord channels, normalizes raw messages into structured trade
contracts, optionally runs text and vision parsing, and forwards accepted payloads to the ROBAT
backend webhook endpoints.

## Features

- Discord channel ingestion with per-channel route mapping
- Text-only LLM parsing for entries and position updates
- Optional image-assisted completion for screenshot-heavy signals
- Deterministic normalization for symbols, side, TP, SL, and updates
- Forwarding to `/webhook`, `/webhook/position-update`, and `/ai-events`
- Local unit test suite and Docker image build

## Repository Layout

```text
.
├── .env.example
├── .github/
├── .gitignore
├── .python-version
├── CHANGELOG.md
├── CONTRIBUTING.md
├── Dockerfile
├── LICENSE
├── README.md
├── src/
│   └── forwarder/
├── pyproject.toml
├── requirements.txt
└── tests/
```

## Requirements

- Python `3.12.x`
- A Discord token for the self-bot client
- A reachable ROBAT backend webhook endpoint

## Quick Start

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
cp .env.example .env
robat-forwarder
```

You can also run the module directly:

```bash
python -m forwarder.main
```

## Configuration

Required:

- `DISCORD_TOKEN`: Discord self-bot token
- `WEBHOOK_TOKEN`: shared token expected by the ROBAT backend
- `WEBHOOK_URL`: backend webhook endpoint, default `http://signal-bot:8000/webhook`

Channel routing:

- Preferred: `CHANNEL_ROUTES_JSON`
- Fallback: `DISCORD_CHANNEL_ID` with optional `TRADER_ID`, `STRATEGY_ID`, `ACCOUNT_KEY`

See [.env.example](./.env.example) for the complete environment template.

## Development

Install dev dependencies:

```bash
python -m pip install -e ".[dev]"
```

Run tests:

```bash
python -m pytest tests/unit
```

Run lint:

```bash
python -m ruff check .
```

## Docker

```bash
docker build -t robat-forwarder .
docker run --rm --env-file .env robat-forwarder
```

## Backend Contract

This service is runtime-independent from the main ROBAT application, but it still depends on the
backend webhook contract:

- `POST /webhook`
- `POST /webhook/position-update`
- `POST /ai-events`

## Release Notes

Initial standalone extraction is recorded in [CHANGELOG.md](./CHANGELOG.md).
