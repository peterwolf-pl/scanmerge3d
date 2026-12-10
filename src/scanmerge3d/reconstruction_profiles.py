"""Versioned reconstruction profiles, hardware-aware preset selection, and operation modes (Phase 5.3)."""
from __future__ import annotations

from copy import deepcopy
import os
import platform
from typing import Literal

from .fusion_metal import metal_capability

PROFILE_PRESETS: dict[str, dict] = {
    "preview": {
        "name": "Preview",
        "voxel_mm": 50.0,
        "tile_cells": 64,
        "halo_cells": 4,
        "frame_step": 4,
        "min_confidence": 1,
        "atlas_size": 512,
        "bundle_adjust": True,
        "tsdf_backend": "auto",
    },
    "standard": {
        "name": "Standard",
        "voxel_mm": 20.0,
        "tile_cells": 96,
        "halo_cells": 4,
        "frame_step": 2,
        "min_confidence": 2,
        "atlas_size": 1024,
        "bundle_adjust": True,
        "tsdf_backend": "auto",
    },
    "high": {
        "name": "High",
        "voxel_mm": 10.0,
        "tile_cells": 96,
        "halo_cells": 6,
        "frame_step": 1,
        "min_confidence": 2,
        "atlas_size": 2048,
        "bundle_adjust": True,
        "tsdf_backend": "auto",
    },
    "ultra": {
        "name": "Ultra",
        "voxel_mm": 5.0,
        "tile_cells": 64,
        "halo_cells": 8,
        "frame_step": 1,
        "min_confidence": 2,
        "atlas_size": 4096,
        "bundle_adjust": True,
        "tsdf_backend": "auto",
    },
}

OPERATION_MODES = (
    "full",
    "geometry_only",
    "texture_only",
    "selected_region",
    "selected_room",
    "incremental",
)

TSDF_BACKENDS = ("auto", "metal", "cpu", "dense", "sparse")


def detect_host_memory_gib() -> float:
    """Detect physical system RAM in GiB cleanly across macOS and Linux."""
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_sz = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_sz > 0:
            return float(pages * page_sz) / float(1024 ** 3)
    except (ValueError, OSError):
        pass
    return 8.0


def hardware_capabilities() -> dict:
    """Inspect host Apple Silicon / CPU / RAM / Metal capabilities."""
    cap = metal_capability()
    ram_gib = detect_host_memory_gib()
    return {
        "machine": platform.machine(),
        "cpu_count": os.cpu_count() or 1,
        "ram_gib": round(ram_gib, 2),
        "metal_available": bool(cap.get("available")),
        "metal_device": cap.get("device"),
        "recommended_max_working_set_mib": cap.get("recommended_max_working_set_mib"),
    }


def select_hardware_aware_profile(
    bounds_volume_m3: float | None = None,
    frame_count: int | None = None,
    hw: dict | None = None,
) -> tuple[str, dict]:
    """Select an automatic hardware-aware preset without exhausting limited unified memory."""
    hw = hw or hardware_capabilities()
    ram_gib = float(hw.get("ram_gib") or 8.0)
    has_metal = bool(hw.get("metal_available"))

    if ram_gib < 12.0 or (not has_metal and ram_gib < 16.0):
        chosen = "standard"
    elif ram_gib >= 32.0 and has_metal and (bounds_volume_m3 is None or bounds_volume_m3 <= 120.0):
        chosen = "high"
    elif ram_gib >= 16.0 and has_metal and (frame_count is None or frame_count <= 2500):
        chosen = "high"
    else:
        chosen = "standard"

    if bounds_volume_m3 is not None and bounds_volume_m3 > 250.0 and ram_gib < 24.0:
        chosen = "preview" if ram_gib < 12.0 else "standard"

    preset = deepcopy(PROFILE_PRESETS[chosen])
    preset["selected_from"] = chosen
    preset["profile_id"] = "auto_hardware"
    preset["name"] = f"Automatic ({preset['name']})"
    return chosen, preset


def normalize_backend_name(tsdf_backend: str) -> Literal["auto", "metal", "cpu", "sparse"]:
    b = str(tsdf_backend or "auto").strip().lower()
    if b == "dense":
        return "cpu"
    if b not in ("auto", "metal", "cpu", "sparse"):
        raise ValueError(f"Invalid TSDF backend: {tsdf_backend!r}")
    return b  # type: ignore[return-value]


def resolve_reconstruction_profile(
    profile: str | None = None,
    overrides: dict | None = None,
    bounds_volume_m3: float | None = None,
    frame_count: int | None = None,
    hw: dict | None = None,
) -> dict:
    """Resolve preset + overrides into validated reconstruction parameters."""
    pid = (profile or "standard").strip().lower()
    if pid in PROFILE_PRESETS:
        base = deepcopy(PROFILE_PRESETS[pid])
        base["profile_id"] = pid
    elif pid == "auto_hardware":
        _, base = select_hardware_aware_profile(
            bounds_volume_m3=bounds_volume_m3,
            frame_count=frame_count,
            hw=hw,
        )
    elif pid == "custom":
        base = deepcopy(PROFILE_PRESETS["standard"])
        base["profile_id"] = "custom"
        base["name"] = "Custom"
    else:
        raise ValueError(f"Unknown reconstruction profile: {profile!r}")

    if overrides:
        for k, v in overrides.items():
            if v is not None and k in base:
                base[k] = v

    voxel_mm = float(base["voxel_mm"])
    tile_cells = int(base["tile_cells"])
    halo_cells = int(base["halo_cells"])
    frame_step = int(base["frame_step"])
    min_confidence = int(base["min_confidence"])
    atlas_size = int(base["atlas_size"])
    bundle_adjust = bool(base["bundle_adjust"])
    backend = normalize_backend_name(str(base["tsdf_backend"]))

    if not 3.0 <= voxel_mm <= 200.0:
        raise ValueError("voxel_mm must be 3..200 mm")
    if not 8 <= tile_cells <= 180:
        raise ValueError("tile_cells must be 8..180")
    if not 4 <= halo_cells <= 16:
        raise ValueError("halo_cells must be 4..16")
    if not 1 <= frame_step <= 10:
        raise ValueError("frame_step must be 1..10")
    if min_confidence not in (0, 1, 2):
        raise ValueError("min_confidence must be 0, 1, or 2")
    if not 128 <= atlas_size <= 4096:
        raise ValueError("atlas_size must be 128..4096")

    return {
        "schema_version": 1,
        "profile_id": base["profile_id"],
        "name": base["name"],
        "selected_from": base.get("selected_from"),
        "voxel_mm": voxel_mm,
        "tile_cells": tile_cells,
        "halo_cells": halo_cells,
        "frame_step": frame_step,
        "min_confidence": min_confidence,
        "atlas_size": atlas_size,
        "bundle_adjust": bundle_adjust,
        "tsdf_backend": backend,
    }


def list_profiles_payload() -> dict:
    hw = hardware_capabilities()
    auto_key, auto_profile = select_hardware_aware_profile(hw=hw)
    custom_default = deepcopy(PROFILE_PRESETS["standard"])
    custom_default["profile_id"] = "custom"
    custom_default["name"] = "Custom"
    return {
        "schema_version": 1,
        "hardware": hw,
        "recommended_profile": auto_key,
        "presets": {
            **{k: {**deepcopy(v), "profile_id": k} for k, v in PROFILE_PRESETS.items()},
            "auto_hardware": auto_profile,
            "custom": custom_default,
        },
        "operation_modes": list(OPERATION_MODES),
        "backends": ["auto", "metal", "cpu", "sparse"],
    }
