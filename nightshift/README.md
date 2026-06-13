# ☾ NightShift

**Overnight ML model optimization as a service.** Upload a model and a quality metric in the evening; an autonomous experiment loop ([autoresearch](https://github.com/karpathy/autoresearch)-style) runs ~100 optimization experiments overnight; you wake up to a report and a better model — smaller, faster, cheaper, or more accurate.

## Status

Phase 1 / Week 1 MVP: the full pipeline works end to end —

- **Upload** a model file + metric config via web form or API
- **Optimize** via a background worker running the experiment loop
  - *real mode*: drives an autoresearch harness (`uv run train.py`) when `NIGHTSHIFT_HARNESS_DIR` points at one
  - *simulate mode* (default): generates a realistic experiment trajectory so the whole product can be demoed with no GPU
- **Deliver** `results.tsv` (full experiment log) + `report.md` (headline numbers, kept improvements)

## Quick start

```bash
cd nightshift
uv sync
uv run uvicorn app.main:app --reload
# open http://localhost:8000
```

Run the tests:

```bash
uv run --extra dev pytest
```

### Real (GPU) mode

Point the worker at a working autoresearch checkout (data prepared, `uv run train.py` works there):

```bash
NIGHTSHIFT_HARNESS_DIR=/path/to/autoresearch uv run uvicorn app.main:app
```

## API

| Endpoint | What it does |
|---|---|
| `POST /api/jobs` | multipart: `customer_email`, `model_file`, `metric_name`, `metric_direction`, `max_experiments`, `notes` → `{job_id}` |
| `GET /api/jobs` | list all jobs |
| `GET /api/jobs/{id}` | status + progress + best metric so far |
| `GET /api/jobs/{id}/results.tsv` | full experiment log |
| `GET /api/jobs/{id}/report.md` | customer-facing report |

## Architecture

```
static/index.html   — upload form + live progress
app/main.py         — FastAPI endpoints
app/jobs.py         — job store (one dir per job under ./data) + worker thread
app/optimizer.py    — the experiment loop (real harness or simulation)
app/report.py       — results.tsv + report.md generation
app/models.py       — Job / config / result schemas
```

## Roadmap (next)

- Agent-driven code edits between experiments (the actual autoresearch step) in real mode
- Embedding-model optimization preset (dim reduction, pooling, quantization) — first target customer segment
- Auth + Stripe checkout
- Replace worker thread with a real queue; per-customer isolation for uploaded models

## License

Proprietary — all rights reserved.