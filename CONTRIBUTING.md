# Contributing

## Local Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
cp .env.example .env
```

## Before Opening a PR

Run:

```bash
python -m pytest tests/unit
python -m ruff check .
```

## Notes

- Keep the forwarder runtime independent from the ROBAT backend implementation details.
- Preserve webhook payload compatibility unless the backend contract is updated in lockstep.
- Avoid importing from `app.*` in runtime code inside `forwarder/`.
