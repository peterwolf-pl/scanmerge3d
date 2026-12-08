"""Transactional SQLite job queue, checkpoints, stage timings, resource limits, and logs (Phase 8.3)."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading
import time


class JobCancelledError(RuntimeError):
    """Raised when a running job is cancelled cleanly."""


class JobPausedError(RuntimeError):
    """Raised when a running job is paused cleanly at a checkpoint."""


class PersistentJobStore:
    """Thread-safe SQLite store for reconstruction/registration jobs and recovery across restarts."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    state TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    progress REAL NOT NULL DEFAULT 0.0,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    stage_timings_json TEXT NOT NULL DEFAULT '{}',
                    tile_checkpoints_json TEXT NOT NULL DEFAULT '{}',
                    texture_checkpoints_json TEXT NOT NULL DEFAULT '{}',
                    resource_limits_json TEXT NOT NULL DEFAULT '{}',
                    error TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    started_at REAL,
                    finished_at REAL
                );
                CREATE TABLE IF NOT EXISTS job_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    ts REAL NOT NULL,
                    level TEXT NOT NULL,
                    message TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_job_logs_job ON job_logs(job_id, id);
                CREATE TABLE IF NOT EXISTS resource_settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL
                );
                """
            )

    def recover_interrupted_jobs(self) -> list[str]:
        """Transition unfinished running/queued jobs left from an unclean shutdown into paused state."""
        now = time.time()
        recovered: list[str] = []
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT id, state FROM jobs WHERE state IN ('running', 'queued')").fetchall()
            for r in rows:
                jid = str(r["id"])
                recovered.append(jid)
                conn.execute(
                    "UPDATE jobs SET state='paused', stage='Paused after interrupted shutdown (resumable)', updated_at=? WHERE id=?",
                    (now, jid),
                )
                conn.execute(
                    "INSERT INTO job_logs (job_id, ts, level, message) VALUES (?, ?, 'WARN', ?)",
                    (jid, now, f"Previous worker terminated while {r['state']}; preserved checkpoints for resume."),
                )
        return recovered

    def create_job(
        self,
        job_id: str,
        *,
        kind: str,
        state: str = "queued",
        stage: str = "Queued",
        payload: dict | None = None,
        meta: dict | None = None,
        resource_limits: dict | None = None,
    ) -> dict:
        now = time.time()
        p_json = json.dumps(payload or {}, allow_nan=False)
        m_json = json.dumps(meta or {}, allow_nan=False)
        rl_json = json.dumps(resource_limits or self.get_resource_limits(), allow_nan=False)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (id, kind, state, stage, progress, payload_json, meta_json, resource_limits_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, 0.0, ?, ?, ?, ?, ?)
                """,
                (job_id, kind, state, stage, p_json, m_json, rl_json, now, now),
            )
            conn.execute(
                "INSERT INTO job_logs (job_id, ts, level, message) VALUES (?, ?, 'INFO', ?)",
                (job_id, now, f"Job created ({kind}): {stage}"),
            )
        return self.get_job(job_id) or {}

    def update_job(self, job_id: str, **values) -> dict | None:
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                return None
            meta = json.loads(row["meta_json"] or "{}")
            timings = json.loads(row["stage_timings_json"] or "{}")
            tile_ckpt = json.loads(row["tile_checkpoints_json"] or "{}")
            tex_ckpt = json.loads(row["texture_checkpoints_json"] or "{}")

            old_stage = str(row["stage"])
            old_state = str(row["state"])
            prev_ts = float(row["updated_at"])

            new_state = str(values.get("state", old_state))
            new_stage = str(values.get("stage", old_stage))
            new_progress = float(values.get("progress", row["progress"]))
            new_error = values.get("error", row["error"])

            started_at = row["started_at"]
            finished_at = row["finished_at"]
            if new_state == "running" and started_at is None:
                started_at = now
            if new_state in ("complete", "failed", "cancelled"):
                finished_at = now

            # Accumulate real elapsed seconds per stage on transitions or completion
            dt = max(0.0, now - prev_ts)
            if old_state == "running" and (new_stage != old_stage or new_state != old_state):
                timings[old_stage] = round(float(timings.get(old_stage, 0.0)) + dt, 4)

            if "tile_checkpoints" in values and isinstance(values["tile_checkpoints"], dict):
                tile_ckpt.update(values["tile_checkpoints"])
            if "texture_checkpoints" in values and isinstance(values["texture_checkpoints"], dict):
                tex_ckpt.update(values["texture_checkpoints"])

            reserved = {"state", "stage", "progress", "error", "tile_checkpoints", "texture_checkpoints", "stage_timings"}
            for k, v in values.items():
                if k not in reserved:
                    meta[k] = v
            if new_state == "complete" and "progress" not in values:
                new_progress = 1.0

            conn.execute(
                """
                UPDATE jobs SET state=?, stage=?, progress=?, meta_json=?, stage_timings_json=?,
                                tile_checkpoints_json=?, texture_checkpoints_json=?, error=?,
                                updated_at=?, started_at=?, finished_at=?
                WHERE id=?
                """,
                (
                    new_state,
                    new_stage,
                    new_progress,
                    json.dumps(meta, allow_nan=False, default=str),
                    json.dumps(timings, allow_nan=False),
                    json.dumps(tile_ckpt, allow_nan=False),
                    json.dumps(tex_ckpt, allow_nan=False),
                    new_error,
                    now,
                    started_at,
                    finished_at,
                    job_id,
                ),
            )
            if new_stage != old_stage or new_state != old_state or new_error:
                level = "ERROR" if new_state == "failed" else ("WARN" if new_state in ("cancelled", "paused") else "INFO")
                msg = f"[{new_state}] {new_stage}" + (f" — {new_error}" if new_error else "")
                conn.execute(
                    "INSERT INTO job_logs (job_id, ts, level, message) VALUES (?, ?, ?, ?)",
                    (job_id, now, level, msg),
                )
        return self.get_job(job_id)

    def append_log(self, job_id: str, message: str, level: str = "INFO") -> None:
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO job_logs (job_id, ts, level, message) VALUES (?, ?, ?, ?)",
                (job_id, now, str(level).upper(), str(message)),
            )

    def get_logs(self, job_id: str, limit: int = 300) -> list[dict]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, ts, level, message FROM job_logs WHERE job_id=? ORDER BY id DESC LIMIT ?",
                (job_id, max(1, int(limit))),
            ).fetchall()
        return [{"id": int(r["id"]), "ts": float(r["ts"]), "level": r["level"], "message": r["message"]} for r in reversed(rows)]

    def _row_to_dict(self, row: sqlite3.Row) -> dict:
        meta = json.loads(row["meta_json"] or "{}")
        out = {
            **meta,
            "id": row["id"],
            "kind": row["kind"],
            "state": row["state"],
            "stage": row["stage"],
            "progress": float(row["progress"]),
            "error": row["error"],
            "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"]),
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "stage_timings_s": json.loads(row["stage_timings_json"] or "{}"),
            "tile_checkpoints": json.loads(row["tile_checkpoints_json"] or "{}"),
            "texture_checkpoints": json.loads(row["texture_checkpoints_json"] or "{}"),
            "resource_limits": json.loads(row["resource_limits_json"] or "{}"),
            "resumable": row["state"] in ("paused", "failed", "cancelled") and bool(json.loads(row["payload_json"] or "{}")),
        }
        return out

    def get_job(self, job_id: str) -> dict | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return self._row_to_dict(row) if row is not None else None

    def get_payload(self, job_id: str) -> dict | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT payload_json FROM jobs WHERE id=?", (job_id,)).fetchone()
        return json.loads(row["payload_json"]) if row is not None else None

    def list_jobs(self, limit: int = 100) -> list[dict]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_resource_limits(self) -> dict:
        default = {
            "max_concurrent_jobs": 1,
            "metal_memory_policy": "automatic",
            "max_worker_memory_mib": 4096,
            "uv_cache_max_mib": 256,
        }
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT value_json FROM resource_settings WHERE key='limits'").fetchone()
        if row is None:
            return default
        try:
            saved = json.loads(row["value_json"])
            return {**default, **saved}
        except ValueError:
            return default

    def set_resource_limits(self, limits: dict) -> dict:
        cur = self.get_resource_limits()
        merged = {**cur, **{k: v for k, v in limits.items() if k in cur and v is not None}}
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO resource_settings (key, value_json) VALUES ('limits', ?) ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
                (json.dumps(merged, allow_nan=False),),
            )
        return merged
