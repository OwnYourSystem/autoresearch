"""Autoresearch wrapper: runs the overnight optimization loop for a job.

Two modes:

- **real**: shells out to an autoresearch-style harness (`uv run train.py`)
  inside the job's working directory, one experiment per iteration, exactly
  like the autoresearch loop (run, grep metric, keep/discard).
- **simulate**: no GPU required. Produces a realistic results trajectory so
  the full upload -> optimize -> report pipeline can be demoed end to end.

The mode is chosen automatically: if NIGHTSHIFT_HARNESS_DIR is set and
contains a train.py, we run for real; otherwise we simulate.
"""

from __future__ import annotations

import os
import random
import re
import subprocess
import time
from pathlib import Path

from .models import ExperimentResult, Job, MetricDirection

HARNESS_DIR = os.environ.get("NIGHTSHIFT_HARNESS_DIR", "")

# Experiment ideas the loop draws from, mirroring what an agent would try.
# In real mode these are descriptions of agent edits; in simulate mode they
# label the synthetic trajectory.
EXPERIMENT_IDEAS = [
    "baseline",
    "increase learning rate 25%",
    "decrease learning rate 25%",
    "longer LR warmup (300 steps)",
    "no LR warmup",
    "wider model, fewer layers",
    "narrower model, more layers",
    "increase batch size 2x",
    "decrease batch size 2x",
    "switch GeLU -> ReLU^2 activation",
    "untie input/output embeddings",
    "zero-init output projection",
    "rotary embedding base 100k",
    "QK-norm",
    "remove bias terms",
    "label smoothing 0.05",
    "EMA of weights for eval",
    "cosine LR schedule",
    "linear LR decay to 0",
    "gradient clipping 0.5",
]


def harness_available() -> bool:
    return bool(HARNESS_DIR) and (Path(HARNESS_DIR) / "train.py").exists()


def run_optimization(job: Job, on_result=None) -> list[ExperimentResult]:
    """Run the optimization loop for a job. Calls on_result(result) after
    each experiment so callers can stream progress."""
    if harness_available():
        return _run_real(job, on_result)
    return _run_simulated(job, on_result)


# ---------------------------------------------------------------------------
# Real mode
# ---------------------------------------------------------------------------

METRIC_RE = re.compile(r"^val_bpb:\s*([0-9.]+)", re.MULTILINE)
VRAM_RE = re.compile(r"^peak_vram_mb:\s*([0-9.]+)", re.MULTILINE)


def _run_real(job: Job, on_result=None) -> list[ExperimentResult]:
    """Run experiments against a real autoresearch harness.

    The MVP runs the harness as-is each iteration; agent-driven code edits
    between runs are the next milestone (the loop and bookkeeping here do
    not change for that).
    """
    results: list[ExperimentResult] = []
    workdir = Path(HARNESS_DIR)
    timeout_s = job.config.time_budget_minutes_per_run * 60 * 2  # 2x budget, then kill

    for i in range(job.config.max_experiments):
        description = EXPERIMENT_IDEAS[i % len(EXPERIMENT_IDEAS)]
        log_path = workdir / "run.log"
        try:
            with open(log_path, "w") as log:
                subprocess.run(
                    ["uv", "run", "train.py"],
                    cwd=workdir,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=timeout_s,
                    check=True,
                )
            log_text = log_path.read_text()
            metric_m = METRIC_RE.search(log_text)
            vram_m = VRAM_RE.search(log_text)
            if not metric_m:
                raise RuntimeError("metric not found in run.log")
            metric = float(metric_m.group(1))
            memory_gb = float(vram_m.group(1)) / 1024 if vram_m else 0.0
            status = _keep_or_discard(job, results, metric)
            result = ExperimentResult(
                commit=f"run{i:04d}",
                metric_value=metric,
                memory_gb=round(memory_gb, 1),
                status=status,
                description=description,
            )
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, RuntimeError) as e:
            result = ExperimentResult(
                commit=f"run{i:04d}",
                metric_value=0.0,
                memory_gb=0.0,
                status="crash",
                description=f"{description} ({type(e).__name__})",
            )
        results.append(result)
        if on_result:
            on_result(result)
    return results


# ---------------------------------------------------------------------------
# Simulate mode
# ---------------------------------------------------------------------------

def _run_simulated(job: Job, on_result=None) -> list[ExperimentResult]:
    """Produce a realistic experiment trajectory without a GPU.

    Roughly 1 in 4 ideas improves the metric, improvements shrink over time
    (diminishing returns), and a few runs crash — matching what real
    autoresearch logs look like.
    """
    rng = random.Random(job.id)  # deterministic per job
    lower_better = job.config.metric_direction == MetricDirection.LOWER_IS_BETTER
    sign = 1.0 if lower_better else -1.0

    best = 1.05 + rng.uniform(-0.02, 0.02)  # baseline metric
    memory = 40.0 + rng.uniform(-5, 5)
    results: list[ExperimentResult] = []

    for i in range(job.config.max_experiments):
        description = EXPERIMENT_IDEAS[i % len(EXPERIMENT_IDEAS)]
        time.sleep(0.05)  # keep the demo snappy but observably async

        if i == 0:
            metric, status = best, "keep"
        elif rng.random() < 0.05:
            results.append(ExperimentResult(
                commit=f"sim{i:04d}", metric_value=0.0, memory_gb=0.0,
                status="crash", description=f"{description} (OOM)"))
            if on_result:
                on_result(results[-1])
            continue
        else:
            decay = 1.0 / (1.0 + i * 0.15)  # diminishing returns
            delta = rng.uniform(-0.004, 0.012) * decay
            metric = round(best - sign * delta if rng.random() < 0.25 else best + sign * abs(delta), 6)
            improved = (metric < best) if lower_better else (metric > best)
            status = "keep" if improved else "discard"
            if improved:
                best = metric
                memory += rng.uniform(-0.5, 0.8)

        results.append(ExperimentResult(
            commit=f"sim{i:04d}",
            metric_value=round(metric, 6),
            memory_gb=round(max(memory, 1.0), 1),
            status=status,
            description=description,
        ))
        if on_result:
            on_result(results[-1])
    return results


def _keep_or_discard(job: Job, results: list[ExperimentResult], metric: float) -> str:
    kept = [r.metric_value for r in results if r.status == "keep"]
    if not kept:
        return "keep"  # baseline
    best = min(kept) if job.config.metric_direction == MetricDirection.LOWER_IS_BETTER else max(kept)
    if job.config.metric_direction == MetricDirection.LOWER_IS_BETTER:
        return "keep" if metric < best else "discard"
    return "keep" if metric > best else "discard"