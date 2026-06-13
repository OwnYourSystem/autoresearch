"""End-to-end test of the upload -> optimize -> report pipeline (simulate mode)."""

import time

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("NIGHTSHIFT_DATA_DIR", str(tmp_path))
    # Re-import with the patched data dir.
    import importlib
    from app import jobs as jobs_module
    importlib.reload(jobs_module)
    monkeypatch.setattr(jobs_module, "DATA_DIR", tmp_path)
    from app.main import app
    return TestClient(app)


def test_full_pipeline(client):
    res = client.post(
        "/api/jobs",
        data={
            "customer_email": "test@example.com",
            "metric_name": "val_bpb",
            "metric_direction": "lower",
            "max_experiments": 10,
        },
        files={"model_file": ("model.pt", b"\x00fake-weights", "application/octet-stream")},
    )
    assert res.status_code == 200, res.text
    job_id = res.json()["job_id"]

    for _ in range(100):
        s = client.get(f"/api/jobs/{job_id}").json()
        if s["status"] in ("completed", "failed"):
            break
        time.sleep(0.2)
    assert s["status"] == "completed", s
    assert s["experiments_done"] == 10
    assert s["best_metric"] is not None
    assert s["best_metric"] <= s["baseline_metric"]

    tsv = client.get(f"/api/jobs/{job_id}/results.tsv")
    assert tsv.status_code == 200
    assert tsv.text.startswith("commit\tmetric\tmemory_gb\tstatus\tdescription")

    report = client.get(f"/api/jobs/{job_id}/report.md")
    assert report.status_code == 200
    assert "NightShift Optimization Report" in report.text


def test_rejects_bad_extension(client):
    res = client.post(
        "/api/jobs",
        data={"customer_email": "test@example.com"},
        files={"model_file": ("malware.exe", b"MZ", "application/octet-stream")},
    )
    assert res.status_code == 400