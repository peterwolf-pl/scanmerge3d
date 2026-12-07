"""Graphical session connectivity network, conditioning, independent checkpoints, and recommendations."""
from __future__ import annotations

from itertools import combinations
import math
import numpy as np

from .marker_quality import (
    STATUS_VALIDATED,
    STATUS_WEAK_GEOMETRY,
)
from .registration import align_tags, transform_points

TARGET_SHARED_MIN = 4
TARGET_SHARED_MAX = 6


def _conditioning(tag_corners_list: list[np.ndarray]) -> tuple[float, float]:
    """Return (singular_ratio_sv2_over_sv1, primary_span_m) of marker centroids."""
    if len(tag_corners_list) < 2:
        return 0.0, 0.0
    centers = np.array([np.asarray(c, float).mean(axis=0) for c in tag_corners_list], dtype=float)
    sv = np.linalg.svd(centers - centers.mean(axis=0), compute_uv=False)
    if len(sv) < 2 or sv[0] <= 1e-6:
        return 0.0, float(sv[0]) if len(sv) else 0.0
    return float(min(1.0, sv[1] / sv[0])), float(sv[0])


def evaluate_checkpoints(
    sessions_extracted: dict[str, dict],
    registry: dict,
    poses_m: dict[str, np.ndarray] | None,
    threshold_m: float = 0.025,
) -> dict:
    """Evaluate independent surveyed/withheld checkpoints excluded from optimization."""
    reg_markers = {int(m["tag_id"]): m for m in registry.get("markers", [])}
    checkpoint_ids = sorted(tid for tid, m in reg_markers.items() if m.get("is_checkpoint"))
    if not checkpoint_ids or not poses_m:
        return {
            "status": "not_evaluated",
            "checkpoint_ids": checkpoint_ids,
            "checkpoint_count": len(checkpoint_ids),
            "evaluated": [],
            "rmse_m": None,
            "max_error_m": None,
        }

    evaluated = []
    errors = []
    for tid in checkpoint_ids:
        key = str(tid)
        m_info = reg_markers[tid]
        surveyed = None
        if all(m_info.get(ax) is not None for ax in ("x_m", "y_m", "z_m")):
            surveyed = np.array([float(m_info["x_m"]), float(m_info["y_m"]), float(m_info["z_m"])], dtype=float)

        obs_centers = {}
        for sname, T in poses_m.items():
            ext = sessions_extracted.get(sname, {})
            cp_map = ext.get("checkpoint_corners", {})
            if key in cp_map:
                pts_ref = transform_points(T, np.asarray(cp_map[key], float))
                obs_centers[sname] = pts_ref.mean(axis=0)

        if surveyed is not None and obs_centers:
            per_session = {s: float(np.linalg.norm(c - surveyed)) for s, c in obs_centers.items()}
            worst = max(per_session.values())
            errors.extend(per_session.values())
            evaluated.append({
                "tag_id": tid,
                "mode": "surveyed_xyz",
                "sessions": sorted(obs_centers),
                "per_session_error_m": per_session,
                "max_error_m": worst,
                "passed": worst <= threshold_m,
            })
        elif len(obs_centers) >= 2:
            coords = np.array(list(obs_centers.values()))
            mean_pt = coords.mean(axis=0)
            spread = float(np.max(np.linalg.norm(coords - mean_pt[None, :], axis=1)))
            errors.append(spread)
            evaluated.append({
                "tag_id": tid,
                "mode": "cross_session_withheld",
                "sessions": sorted(obs_centers),
                "max_error_m": spread,
                "passed": spread <= threshold_m,
            })

    if not evaluated:
        return {
            "status": "not_observed",
            "checkpoint_ids": checkpoint_ids,
            "checkpoint_count": len(checkpoint_ids),
            "evaluated": [],
            "rmse_m": None,
            "max_error_m": None,
        }
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    max_err = float(np.max(errors))
    all_passed = all(item["passed"] for item in evaluated)
    return {
        "status": "validated" if all_passed else "failed",
        "checkpoint_ids": checkpoint_ids,
        "checkpoint_count": len(checkpoint_ids),
        "threshold_m": threshold_m,
        "evaluated": evaluated,
        "rmse_m": round(rmse, 5),
        "max_error_m": round(max_err, 5),
    }


def build_connectivity_graph(
    sessions_extracted: dict[str, dict],
    registry: dict,
    network: dict | None = None,
    threshold_m: float = 0.015,
) -> dict:
    """Build graphical session connectivity, conditioning, validation, and capture recommendations."""
    session_names = sorted(sessions_extracted)
    reg_markers = {int(m["tag_id"]): m for m in registry.get("markers", [])}
    checkpoint_ids = {tid for tid, m in reg_markers.items() if m.get("is_checkpoint")}

    # Map existing network diagnostics when available.
    net_edges = {}
    if network:
        for e in network.get("edges", []):
            key = tuple(sorted((e["a"], e["b"])))
            net_edges[key] = e
        poses_m = {s: np.asarray(T, float) for s, T in network.get("T_reference_session", {}).items()}
        reference = network.get("reference")
        disconnected_set = set(network.get("disconnected", []))
    else:
        poses_m = {}
        reference = session_names[0] if session_names else None
        disconnected_set = set()

    validation = evaluate_checkpoints(sessions_extracted, registry, poses_m)
    validated_cp_ids = {
        str(item["tag_id"]) for item in validation.get("evaluated", []) if item.get("passed")
    }

    # Build edges between pairs sharing >= 1 registration marker.
    edges = []
    weak_connections = []
    adj = {s: set() for s in session_names}

    for a, b in combinations(session_names, 2):
        ca = sessions_extracted[a].get("corners", {})
        cb = sessions_extracted[b].get("corners", {})
        shared = sorted(set(ca) & set(cb), key=int)
        if not shared:
            continue

        cond_ratio, span_m = _conditioning([np.asarray(ca[t], float) for t in shared])
        pair_key = (a, b) if a < b else (b, a)
        net_edge = net_edges.get(pair_key)

        accepted_tags = []
        rejected_tags = []
        residual_m = None
        fit_error = None

        if net_edge is not None:
            accepted_tags = list(net_edge.get("inlier_tags", []))
            rejected_tags = sorted(set(shared) - set(accepted_tags), key=int)
            residual_m = float(net_edge.get("global_rmse_m", net_edge.get("pairwise_rmse_m", 0.0)))
            consistent = bool(net_edge.get("consistent", True))
        elif len(shared) >= 3:
            try:
                fit = align_tags(ca, cb, threshold_m)
                accepted_tags = list(fit["inlier_ids"])
                rejected_tags = sorted(set(shared) - set(accepted_tags), key=int)
                residual_m = float(fit["inlier_rmse_m"])
                consistent = residual_m <= threshold_m
            except (ValueError, np.linalg.LinAlgError) as exc:
                accepted_tags = []
                rejected_tags = list(shared)
                consistent = False
                fit_error = str(exc)
        else:
            accepted_tags = []
            rejected_tags = []
            consistent = False
            fit_error = "Fewer than 3 shared markers"

        acc_count = len(accepted_tags)
        if net_edge is not None and not consistent:
            quality = "rejected"
        elif len(shared) >= 3 and acc_count < 3:
            quality = "rejected"
        elif acc_count >= TARGET_SHARED_MIN and cond_ratio >= 0.08 and span_m >= 0.20:
            quality = "strong"
            adj[a].add(b); adj[b].add(a)
        elif acc_count >= 3:
            quality = "marginal" if (acc_count < TARGET_SHARED_MIN or cond_ratio < 0.08 or span_m < 0.20) else "strong"
            adj[a].add(b); adj[b].add(a)
        else:
            quality = "weak"

        edge_rec = {
            "a": a,
            "b": b,
            "shared_markers": shared,
            "shared_count": len(shared),
            "accepted_markers": accepted_tags,
            "accepted_marker_count": acc_count,
            "rejected_markers": rejected_tags,
            "rejected_marker_count": len(rejected_tags),
            "registration_residual_m": round(residual_m, 5) if residual_m is not None else None,
            "geometric_conditioning": round(cond_ratio, 4),
            "marker_span_m": round(span_m, 4),
            "quality": quality,
            "consistent": consistent,
        }
        if fit_error:
            edge_rec["reason"] = fit_error
        edges.append(edge_rec)
        if quality in ("weak", "marginal", "rejected"):
            weak_connections.append(edge_rec)

    # Determine connected component from reference if network wasn't precomputed.
    if not network and reference in adj:
        visited = {reference}
        stack = [reference]
        while stack:
            cur = stack.pop()
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        disconnected = sorted(set(session_names) - visited)
    elif network:
        disconnected = sorted(disconnected_set)
    else:
        disconnected = sorted(session_names)

    # Build nodes with marker quality & status breakdown.
    nodes = []
    for s in session_names:
        ext = sessions_extracted[s]
        reports = ext.get("marker_reports", {})
        status_counts = {}
        scores = []
        for tid_str, rep in reports.items():
            st = rep.get("status", "")
            if tid_str in validated_cp_ids:
                st = STATUS_VALIDATED
            status_counts[st] = status_counts.get(st, 0) + 1
            if rep.get("quality_score") is not None:
                scores.append(float(rep["quality_score"]))
        nodes.append({
            "id": s,
            "session_id": ext.get("session_id"),
            "is_reference": s == reference,
            "connected": s not in disconnected,
            "accepted_marker_count": len(ext.get("corners", {})),
            "rejected_marker_count": len(ext.get("rejected_tags", {})),
            "checkpoint_count": len(ext.get("checkpoint_corners", {})),
            "mean_marker_quality": round(float(np.mean(scores)), 2) if scores else None,
            "status_counts": status_counts,
            "weak_markers": sorted(
                int(tid) for tid, rep in reports.items() if rep.get("status") == STATUS_WEAK_GEOMETRY
            ),
        })

    # Actionable recommendations.
    recommendations = []
    for s in disconnected:
        recommendations.append({
            "severity": "high",
            "type": "disconnected_session",
            "sessions": [s],
            "message": (
                f"Session '{s}' is disconnected. Capture {TARGET_SHARED_MIN}-{TARGET_SHARED_MAX} shared "
                f"AprilTag 36h11 markers linking it to the connected network (minimum 3 required)."
            ),
        })
    for edge in weak_connections:
        if edge["quality"] == "rejected":
            recommendations.append({
                "severity": "high",
                "type": "conflicting_markers",
                "sessions": [edge["a"], edge["b"]],
                "message": (
                    f"Link {edge['a']} <-> {edge['b']} has conflicting markers "
                    f"(rejected: {edge['rejected_markers']}). Verify physical marker placement/IDs or add clean shared tags."
                ),
            })
        elif edge["quality"] == "weak":
            need = max(1, TARGET_SHARED_MIN - edge["shared_count"])
            recommendations.append({
                "severity": "medium",
                "type": "insufficient_shared_markers",
                "sessions": [edge["a"], edge["b"]],
                "message": (
                    f"Link {edge['a']} <-> {edge['b']} only shares {edge['shared_count']} marker(s). "
                    f"Capture {need}+ more shared marker(s) to reach the {TARGET_SHARED_MIN}-{TARGET_SHARED_MAX} target (min 3)."
                ),
            })
        elif edge["quality"] == "marginal":
            if edge["geometric_conditioning"] < 0.08 or edge["marker_span_m"] < 0.20:
                msg = (
                    f"Link {edge['a']} <-> {edge['b']} has weak marker geometry "
                    f"(conditioning {edge['geometric_conditioning']:.3f}, span {edge['marker_span_m']:.2f} m). "
                    f"Add non-collinear shared markers across wider spacing (target {TARGET_SHARED_MIN}-{TARGET_SHARED_MAX})."
                )
            else:
                msg = (
                    f"Link {edge['a']} <-> {edge['b']} meets minimum 3 shared markers but is below the "
                    f"{TARGET_SHARED_MIN}-{TARGET_SHARED_MAX} operational target ({edge['accepted_marker_count']} accepted)."
                )
            recommendations.append({
                "severity": "low",
                "type": "marginal_connectivity",
                "sessions": [edge["a"], edge["b"]],
                "message": msg,
            })
    if not checkpoint_ids and len(session_names) >= 2:
        recommendations.append({
            "severity": "info",
            "type": "no_independent_checkpoints",
            "sessions": [],
            "message": "Mark 1+ surveyed AprilTags as independent checkpoints (excluded from optimization) for independent validation.",
        })

    return {
        "schema_version": 1,
        "reference": reference,
        "target_shared_markers": [TARGET_SHARED_MIN, TARGET_SHARED_MAX],
        "minimum_required_shared_markers": 3,
        "nodes": nodes,
        "edges": edges,
        "disconnected_sessions": disconnected,
        "weak_connections": weak_connections,
        "independent_validation": validation,
        "recommendations": recommendations,
    }
