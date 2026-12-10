import json
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from scanmerge3d.diagnostics import collect_system_diagnostics
from scanmerge3d.job_store import PersistentJobStore
from scanmerge3d.studio import create_app
from test_tiles import fixture


def test_persistent_job_store_recovery_timings_and_limits(tmp_path):
    db_path = tmp_path / "jobs.db"
    store = PersistentJobStore(db_path)

    rec = store.create_job("job_abc", kind="reconstruct", payload={"scene_name": "s1"}, meta={"scene_name": "s1"})
    assert rec["state"] == "queued"
    store.update_job("job_abc", state="running", stage="Stage A", progress=0.25)
    time.sleep(0.02)
    store.update_job(
        "job_abc",
        stage="Stage B",
        progress=0.5,
        tile_checkpoints={"completed_tiles": 4},
        texture_checkpoints={"blocks_cached": 7},
    )
    mid = store.get_job("job_abc")
    assert mid is not None
    assert mid["stage_timings_s"].get("Stage A", 0.0) > 0.0
    assert mid["tile_checkpoints"]["completed_tiles"] == 4
    assert mid["texture_checkpoints"]["blocks_cached"] == 7

    # Simulate abrupt app crash while job was still 'running'
    reopened = PersistentJobStore(db_path)
    recovered_ids = reopened.recover_interrupted_jobs()
    assert recovered_ids == ["job_abc"]
    rec_after = reopened.get_job("job_abc")
    assert rec_after["state"] == "paused"
    assert rec_after["resumable"] is True
    logs = reopened.get_logs("job_abc")
    assert any("Previous worker terminated while running" in entry["message"] for entry in logs)

    # Resource limits persist across reopens
    reopened.set_resource_limits({"metal_memory_policy": "conservative", "max_worker_memory_mib": 2048})
    reopened2 = PersistentJobStore(db_path)
    assert reopened2.get_resource_limits()["metal_memory_policy"] == "conservative"
    assert reopened2.get_resource_limits()["max_worker_memory_mib"] == 2048


def test_diagnostics_never_fakes_unavailable_gpu_metric(tmp_path):
    diag = collect_system_diagnostics(tmp_path)
    assert diag["cpu"]["count"] >= 1
    assert diag["memory"]["process_rss_bytes"] is None or diag["memory"]["process_rss_bytes"] > 0
    assert diag["storage"]["ssd_total_bytes"] > 0
    # Unprivileged macOS/Linux GPU utilization must never be simulated
    assert diag["gpu"]["gpu_utilization_percent"] is None
    assert "Unavailable" in diag["gpu"]["gpu_utilization_status"]


def test_studio_sqlite_resume_across_restart_and_cancel_pause(tmp_path):
    ws = tmp_path / "ws"
    (ws / "captures").mkdir(parents=True)
    cap = ws / "captures" / "room_s1.scanmerge"
    fixture(cap)
    for f in sorted(cap.glob("frame_*")):
        img = np.full((64, 64, 3), 180, dtype=np.uint8)
        cv2.imwrite(str(f / "rgb.jpg"), img)

    headers = {"Origin": "http://127.0.0.1:8765"}

    # Simulate an interrupted job persisted in SQLite before Studio starts
    db = PersistentJobStore(ws / "results" / "jobs.db")
    job_id = "deadbeef" * 4
    (ws / "results" / job_id).mkdir(parents=True)
    db.create_job(
        job_id,
        kind="reconstruct",
        state="running",
        stage="Integrating TSDF tiles (20 mm, cpu)",
        payload={
            "request": {
                "sessions": ["room_s1.scanmerge"],
                "scene_name": "resumed_hall",
                "profile": "custom",
                "voxel_mm": 20.0,
                "tile_cells": 8,
                "frame_step": 1,
                "tsdf_backend": "cpu",
                "appearance_mode": "vertex",
                "bundle_adjust": False,
                "bounds": [-0.16, -0.16, -1.08, 0.16, 0.16, -0.92],
            },
            "op_mode": "full",
            "app_mode": "vertex",
        },
        meta={"scene_name": "resumed_hall"},
    )

    # Boot Studio: interrupted job must auto-recover into 'paused' state
    client = TestClient(create_app(ws))
    jobs_list = client.get("/api/jobs").json()
    assert len(jobs_list) == 1
    assert jobs_list[0]["id"] == job_id
    assert jobs_list[0]["state"] == "paused"
    assert jobs_list[0]["resumable"] is True

    # Resume the recovered job and wait for completion
    r_res = client.post(f"/api/jobs/{job_id}/resume", headers=headers)
    assert r_res.status_code == 200
    for _ in range(80):
        st = client.get(f"/api/jobs/{job_id}").json()
        if st["state"] in ("complete", "failed", "cancelled"):
            break
        time.sleep(0.05)
    assert st["state"] == "complete", st
    assert (ws / "scenes" / "resumed_hall" / "scene.json").is_file()

    logs = client.get(f"/api/jobs/{job_id}/logs").json()
    assert len(logs) >= 3

    # Diagnostics & resource limits API
    r_diag = client.get("/api/diagnostics")
    assert r_diag.status_code == 200
    assert r_diag.json()["gpu"]["gpu_utilization_percent"] is None

    r_rl = client.post("/api/settings/resources", headers=headers, json={"uv_cache_max_mib": 128})
    assert r_rl.status_code == 200
    assert r_rl.json()["uv_cache_max_mib"] == 128

    # Queued/paused job cancellation
    db.create_job("a" * 32, kind="reconstruct", state="paused", payload={"request": {"sessions": [], "scene_name": "x"}})
    r_can = client.post(f"/api/jobs/{'a' * 32}/cancel", headers=headers)
    assert r_can.status_code == 200
    assert r_can.json()["state"] == "cancelled"

    # Force-kill on a running/queued job immediately marks it cancelled and frees the queue
    db.create_job("b" * 32, kind="reconstruct", state="running", payload={"request": {"sessions": [], "scene_name": "y"}})
    r_kill = client.post(f"/api/jobs/{'b' * 32}/kill", headers=headers)
    assert r_kill.status_code == 200
    assert r_kill.json()["state"] == "cancelled"
    assert r_kill.json()["stage"] == "Killed by operator"
    logs_b = client.get(f"/api/jobs/{'b' * 32}/logs").json()
    assert any("force-killed" in entry["message"] for entry in logs_b)
