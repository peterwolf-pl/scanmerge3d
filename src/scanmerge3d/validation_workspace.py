"""Independent measurement validation workspace and error-distribution reporting (Phase 6.3).

Strictly distinguishes in-sample optimization residuals (e.g. BA/tag residuals) from
independent external measurements (laser distance, scale bars, surveyed markers,
independent checkpoints, known machine dimensions, and floor elevation references).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from uuid import uuid4
import numpy as np

MEASUREMENT_TYPES = (
    "laser_distance",
    "scale_bar",
    "surveyed_marker",
    "independent_checkpoint",
    "machine_dimension",
    "floor_elevation",
)


def _eval_measurement(item: dict) -> dict:
    mtype = str(item.get("type", "")).strip()
    if mtype not in MEASUREMENT_TYPES:
        raise ValueError(f"Unsupported measurement type: {mtype!r}")

    if mtype in ("laser_distance", "scale_bar", "machine_dimension"):
        ref_key = "measured_distance_m" if mtype == "laser_distance" else (
            "reference_length_m" if mtype == "scale_bar" else "measured_dimension_m"
        )
        ref_val = item.get(ref_key, item.get("reference_value_m"))
        if ref_val is None or not math.isfinite(float(ref_val)) or float(ref_val) <= 0:
            raise ValueError(f"{mtype} requires positive finite {ref_key}")
        ref_m = float(ref_val)

        obs_val = item.get("reconstructed_value_m", item.get("reconstructed_dimension_m"))
        if obs_val is None and "p1_m" in item and "p2_m" in item:
            p1 = np.asarray(item["p1_m"], dtype=float)
            p2 = np.asarray(item["p2_m"], dtype=float)
            if p1.shape != (3,) or p2.shape != (3,) or not np.isfinite(p1).all() or not np.isfinite(p2).all():
                raise ValueError("Endpoint coordinates p1_m and p2_m must be finite 3D vectors")
            obs_m = float(np.linalg.norm(p2 - p1))
        elif obs_val is not None and math.isfinite(float(obs_val)):
            obs_m = float(obs_val)
        else:
            raise ValueError(f"{mtype} requires reconstructed_value_m or endpoints p1_m/p2_m")

        signed = obs_m - ref_m
        abs_err = abs(signed)
        return {
            **item,
            "reference_m": ref_m,
            "observed_m": round(obs_m, 6),
            "signed_error_m": round(signed, 6),
            "abs_error_m": round(abs_err, 6),
            "signed_vector_xyz_m": None,
        }

    if mtype in ("surveyed_marker", "independent_checkpoint"):
        ref_xyz = np.asarray(item.get("reference_xyz_m", item.get("surveyed_xyz_m")), dtype=float)
        obs_xyz = np.asarray(item.get("observed_xyz_m", item.get("reconstructed_xyz_m")), dtype=float)
        if ref_xyz.shape != (3,) or obs_xyz.shape != (3,) or not np.isfinite(ref_xyz).all() or not np.isfinite(obs_xyz).all():
            raise ValueError(f"{mtype} requires finite 3D reference_xyz_m and observed_xyz_m")
        delta = obs_xyz - ref_xyz
        abs_err = float(np.linalg.norm(delta))
        # Signed magnitude uses mean radial sign or Z/dominant discrepancy indicator for scalar bias tracking
        signed = float(np.sum(delta) / math.sqrt(3.0))
        return {
            **item,
            "reference_xyz_m": ref_xyz.tolist(),
            "observed_xyz_m": obs_xyz.tolist(),
            "signed_vector_xyz_m": [round(float(x), 6) for x in delta],
            "signed_error_m": round(signed, 6),
            "abs_error_m": round(abs_err, 6),
        }

    # floor_elevation
    ref_y = item.get("reference_elevation_m", item.get("reference_value_m"))
    obs_y = item.get("observed_elevation_m", item.get("reconstructed_value_m"))
    if ref_y is None or obs_y is None or not math.isfinite(float(ref_y)) or not math.isfinite(float(obs_y)):
        raise ValueError("floor_elevation requires finite reference_elevation_m and observed_elevation_m")
    signed = float(obs_y) - float(ref_y)
    return {
        **item,
        "reference_elevation_m": float(ref_y),
        "observed_elevation_m": float(obs_y),
        "signed_error_m": round(signed, 6),
        "abs_error_m": round(abs(signed), 6),
        "signed_vector_xyz_m": [0.0, round(signed, 6), 0.0],
    }


def _aggregate_error_stats(records: list[dict]) -> dict:
    if not records:
        return {
            "count": 0,
            "mean_absolute_error_m": None,
            "rmse_m": None,
            "median_error_m": None,
            "max_error_m": None,
            "p95_error_m": None,
            "signed_systematic_errors": None,
        }
    abs_errs = np.array([float(r["abs_error_m"]) for r in records], dtype=float)
    signed_errs = np.array([float(r["signed_error_m"]) for r in records], dtype=float)
    xyz_vecs = [r["signed_vector_xyz_m"] for r in records if r.get("signed_vector_xyz_m") is not None]
    bias_xyz = np.mean(np.asarray(xyz_vecs, dtype=float), axis=0).tolist() if xyz_vecs else None
    return {
        "count": int(len(records)),
        "mean_absolute_error_m": round(float(np.mean(abs_errs)), 6),
        "rmse_m": round(float(np.sqrt(np.mean(np.square(abs_errs)))), 6),
        "median_error_m": round(float(np.median(abs_errs)), 6),
        "max_error_m": round(float(np.max(abs_errs)), 6),
        "p95_error_m": round(float(np.percentile(abs_errs, 95)), 6),
        "signed_systematic_errors": {
            "mean_signed_m": round(float(np.mean(signed_errs)), 6),
            "median_signed_m": round(float(np.median(signed_errs)), 6),
            "mean_axis_bias_xyz_m": [round(float(v), 6) for v in bias_xyz] if bias_xyz is not None else None,
        },
    }


def generate_validation_report(
    measurements: list[dict],
    *,
    fitted_residuals: dict | None = None,
    uncertainty_indicators: dict | None = None,
) -> dict:
    """Compute independent accuracy report, separated cleanly from optimization residuals."""
    evaluated = [_eval_measurement(m) for m in measurements]
    overall = _aggregate_error_stats(evaluated)
    by_type = {}
    for mtype in MEASUREMENT_TYPES:
        sub = [r for r in evaluated if r["type"] == mtype]
        if sub:
            by_type[mtype] = _aggregate_error_stats(sub)

    return {
        "schema_version": 1,
        "independent_accuracy": {
            **overall,
            "by_type": by_type,
            "measurements": evaluated,
        },
        "fitted_optimization_residuals_not_independent_accuracy": fitted_residuals or {},
        "registration_uncertainty_indicators": uncertainty_indicators or {},
        "epistemic_notice": (
            "Fitted registration/bundle-adjustment residuals measure internal objective agreement only; "
            "independent physical accuracy comes exclusively from withheld checkpoints and external measurements."
        ),
    }


class ValidationWorkspace:
    """Persistent per-workspace store for independent calibration and accuracy measurements."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def list(self) -> list[dict]:
        if not self.path.is_file():
            return []
        try:
            data = json.loads(self.path.read_text())
            return list(data.get("measurements", []))
        except (ValueError, OSError):
            return []

    def add(self, measurement: dict) -> dict:
        evaluated = _eval_measurement(measurement)
        record = {
            **evaluated,
            "id": str(measurement.get("id") or uuid4().hex[:12]),
        }
        items = [m for m in self.list() if m.get("id") != record["id"]]
        items.append(record)
        self._save(items)
        return record

    def remove(self, item_id: str) -> bool:
        items = self.list()
        kept = [m for m in items if m.get("id") != item_id]
        if len(kept) == len(items):
            return False
        self._save(kept)
        return True

    def _save(self, items: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}-{uuid4().hex}")
        try:
            tmp.write_text(json.dumps({"schema_version": 1, "measurements": items}, indent=2, allow_nan=False))
            tmp.replace(self.path)
        finally:
            tmp.unlink(missing_ok=True)
