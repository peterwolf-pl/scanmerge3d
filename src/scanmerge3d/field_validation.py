"""Two-room physical museum field validation protocol & acceptance evaluator (Phase 12).

Strictly separates independent field measurements from in-sample BA/ICP
residuals, enforces cross-room closure and cross-device repeatability, and NEVER
lets synthetic placeholders satisfy hardware/field acceptance.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import math
import numpy as np

from .validation_workspace import generate_validation_report

DEFAULT_THRESHOLDS = {
    "max_independent_rmse_m": 0.030,       # 30 mm upper gate unless specified tighter
    "max_doorway_closure_error_m": 0.025,  # 25 mm connecting doorway closure error
    "max_cross_device_delta_m": 0.020,     # 20 mm repeatability variance between phones
    "min_rooms": 2,
    "min_withheld_checkpoints": 4,
    "min_scale_bars_or_lasers": 4,
}


def create_two_room_protocol_template() -> dict:
    """Return a clean operator template for the 2-room MKA independent survey gate."""
    return {
        "schema_version": 1,
        "hardware_verified": False,
        "synthetic_only": False,
        "operator": "",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "site": "Muzeum Ksiazki Artystycznej (MKA) - Two Connected Rooms",
        "rooms": [
            {"room_id": "room_a", "label": "Room A", "sessions": [], "devices": []},
            {"room_id": "room_b", "label": "Room B", "sessions": [], "devices": []},
        ],
        "cross_room_closures": [
            {"name": "connecting_doorway_width_or_diag", "surveyed_m": None, "reconstructed_m": None},
            {"name": "floor_elevation_step_a_to_b", "surveyed_m": None, "reconstructed_m": None},
        ],
        "cross_device_repeatability": [
            {"checkpoint_id": "cp_1", "device_a": "", "device_b": "", "xyz_a_m": None, "xyz_b_m": None},
        ],
        "in_sample_ba_residuals": {
            "note": "In-sample fit residuals ONLY; excluded from pass/fail independent accuracy metrics.",
            "reproj_rmse_px": None,
            "tag_rmse_m": None,
        },
        "independent_measurements": [
            {"type": "independent_checkpoint", "label": "Room A withheld tag checkpoint", "room": "room_a", "is_checkpoint": True, "reference_xyz_m": [0.0, 0.0, 0.0], "observed_xyz_m": [0.0, 0.0, 0.0]},
            {"type": "laser_distance", "label": "Room A long diagonal Leica Disto", "room": "room_a", "measured_distance_m": None, "reconstructed_value_m": None},
            {"type": "machine_dimension", "label": "Press frame width (no stickers/coatings)", "room": "room_a", "measured_dimension_m": None, "reconstructed_value_m": None},
        ],
        "visual_checklist": {
            "non_destructive_heritage_surface_verified": False,
            "apriltag_36h11_no_qr_aruco_verified": False,
            "no_cad_unverified_substitution": False,
            "ceiling_floor_doorway_seam_checked": False,
        },
    }


def evaluate_two_room_validation(payload: dict, thresholds: dict | None = None) -> dict:
    """Evaluate a recorded 2-room field survey against acceptance gates fail-closed."""
    cfg = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    reasons: list[str] = []

    if not payload.get("hardware_verified", False) or payload.get("synthetic_only", True):
        reasons.append("hardware_verified=True and synthetic_only=False required for field gate acceptance")

    if not str(payload.get("operator", "")).strip():
        reasons.append("operator name must be recorded")

    rooms = payload.get("rooms") or []
    if len(rooms) < int(cfg["min_rooms"]):
        reasons.append(f"At least {cfg['min_rooms']} connected rooms required (got {len(rooms)})")
    else:
        devices = {d for r in rooms for d in (r.get("devices") or []) if str(d).strip()}
        if len(devices) < 1:
            reasons.append("Record physical capture device model(s) per room")

    closures = payload.get("cross_room_closures") or []
    closure_errs = []
    if not closures:
        reasons.append("Missing cross_room_closures (doorway / floor continuity checks)")
    else:
        for c in closures:
            s_val, r_val = c.get("surveyed_m"), c.get("reconstructed_m")
            if s_val is None or r_val is None or not (math.isfinite(float(s_val)) and math.isfinite(float(r_val))):
                reasons.append(f"Incomplete cross-room closure measurement: {c.get('name', '?')}")
            else:
                err = abs(float(r_val) - float(s_val))
                closure_errs.append(err)
                if err > float(cfg["max_doorway_closure_error_m"]):
                    reasons.append(f"Doorway/closure error {err:.4f} m exceeds {cfg['max_doorway_closure_error_m']:.3f} m")

    rep_items = payload.get("cross_device_repeatability") or []
    rep_deltas = []
    for rp in rep_items:
        pa, pb = rp.get("xyz_a_m"), rp.get("xyz_b_m")
        if pa is None or pb is None:
            reasons.append(f"Incomplete cross-device repeatability pair: {rp.get('checkpoint_id', '?')}")
            continue
        va, vb = np.asarray(pa, dtype=float), np.asarray(pb, dtype=float)
        if va.shape != (3,) or vb.shape != (3,) or not (np.isfinite(va).all() and np.isfinite(vb).all()):
            reasons.append(f"Invalid cross-device coordinates: {rp.get('checkpoint_id', '?')}")
            continue
        d = float(np.linalg.norm(vb - va))
        rep_deltas.append(d)
        if d > float(cfg["max_cross_device_delta_m"]):
            reasons.append(f"Cross-device delta {d:.4f} m exceeds {cfg['max_cross_device_delta_m']:.3f} m")

    checklist = payload.get("visual_checklist") or {}
    for k in (
        "non_destructive_heritage_surface_verified",
        "apriltag_36h11_no_qr_aruco_verified",
        "no_cad_unverified_substitution",
        "ceiling_floor_doorway_seam_checked",
    ):
        if not checklist.get(k, False):
            reasons.append(f"Checklist gate incomplete: {k}")

    items = payload.get("independent_measurements") or []
    n_checkpoints = sum(1 for m in items if m.get("type") in ("independent_checkpoint", "surveyed_marker"))
    n_lengths = sum(1 for m in items if m.get("type") in ("laser_distance", "scale_bar", "machine_dimension"))
    if n_checkpoints < int(cfg["min_withheld_checkpoints"]):
        reasons.append(f"Need >= {cfg['min_withheld_checkpoints']} independent checkpoints (got {n_checkpoints})")
    if n_lengths < int(cfg["min_scale_bars_or_lasers"]):
        reasons.append(f"Need >= {cfg['min_scale_bars_or_lasers']} independent distance/scale/machine checks (got {n_lengths})")

    accuracy_report = None
    if items:
        try:
            accuracy_report = generate_validation_report(
                items,
                fitted_residuals=payload.get("in_sample_ba_residuals") or {},
            )
            rmse = accuracy_report["independent_accuracy"].get("rmse_m")
            if rmse is not None and float(rmse) > float(cfg["max_independent_rmse_m"]):
                reasons.append(f"Independent RMSE {float(rmse):.4f} m exceeds {cfg['max_independent_rmse_m']:.3f} m")
        except (ValueError, KeyError) as exc:
            reasons.append(f"Invalid independent measurement entry: {exc}")

    return {
        "schema_version": 1,
        "field_validation_passed": len(reasons) == 0,
        "failure_reasons": reasons,
        "thresholds": cfg,
        "summary": {
            "rooms_evaluated": len(rooms),
            "max_closure_error_m": round(max(closure_errs), 6) if closure_errs else None,
            "max_cross_device_delta_m": round(max(rep_deltas), 6) if rep_deltas else None,
            "withheld_checkpoints": n_checkpoints,
            "independent_length_checks": n_lengths,
        },
        "accuracy_report": accuracy_report,
    }
