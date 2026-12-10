"""Optional read-only museum inventory adapter for baza.mkal.pl (Phase 9.2).

Strict invariants:
- Disabled by default (`enabled=False`).
- Strictly read-only (no POST/PUT/PATCH/DELETE methods; never mutates external inventory).
- Never assumes undocumented HTTP API endpoints on baza.mkal.pl:
  remote HTTP lookups require an explicit user-configured URL template (`http_url_template`),
  or operate purely offline from an explicit JSON snapshot (`snapshot_path`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from urllib.parse import quote, urlparse
import urllib.request


@dataclass
class InventoryAdapterConfig:
    enabled: bool = False
    mode: str = "disabled"  # "disabled" | "local_snapshot" | "http_configured"
    base_url: str = "https://baza.mkal.pl"
    snapshot_path: str | None = None
    http_url_template: str | None = None
    timeout_s: float = 5.0


def normalize_inventory_record(raw: dict, *, source: str) -> dict:
    """Normalize an inventory item into the Museum Object metadata contract."""
    inv_id = str(raw.get("inventory_id") or raw.get("id") or "").strip()
    if not inv_id:
        raise ValueError("Inventory record missing inventory_id")
    return {
        "inventory_id": inv_id,
        "name": str(raw.get("name") or raw.get("title") or "").strip(),
        "description": str(raw.get("description") or "").strip(),
        "author_or_manufacturer": str(
            raw.get("author_or_manufacturer") or raw.get("author") or raw.get("manufacturer") or ""
        ).strip(),
        "historical_metadata": dict(raw.get("historical_metadata") or {}),
        "photographs": list(raw.get("photographs") or []),
        "model_versions": list(raw.get("model_versions") or []),
        "physical_location": dict(raw.get("physical_location") or {}),
        "read_only": True,
        "source": source,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
    }


class ReadOnlyInventoryAdapter:
    """Modular, disabled-by-default read-only adapter for baza.mkal.pl or local snapshots."""

    def __init__(self, config: InventoryAdapterConfig | None = None, *, store_path: Path | None = None):
        self.store_path = Path(store_path) if store_path is not None else None
        if config is not None:
            self.config = config
        elif self.store_path is not None and self.store_path.is_file():
            self.config = self._load_config(self.store_path)
        else:
            self.config = InventoryAdapterConfig()

    @staticmethod
    def _load_config(path: Path) -> InventoryAdapterConfig:
        data = json.loads(path.read_text(encoding="utf-8"))
        return InventoryAdapterConfig(
            enabled=bool(data.get("enabled", False)),
            mode=str(data.get("mode", "disabled")),
            base_url=str(data.get("base_url", "https://baza.mkal.pl")),
            snapshot_path=data.get("snapshot_path"),
            http_url_template=data.get("http_url_template"),
            timeout_s=float(data.get("timeout_s", 5.0)),
        )

    def get_status(self) -> dict:
        return {
            **asdict(self.config),
            "read_only": True,
        }

    def configure(self, updates: dict) -> dict:
        enabled = bool(updates.get("enabled", self.config.enabled))
        mode = str(updates.get("mode", self.config.mode)).strip()
        if mode not in ("disabled", "local_snapshot", "http_configured"):
            raise ValueError(f"Invalid inventory adapter mode: {mode!r}")
        if not enabled:
            mode = "disabled"
        base_url = str(updates.get("base_url", self.config.base_url)).strip()
        parsed_base = urlparse(base_url)
        if parsed_base.scheme not in ("https", "http"):
            raise ValueError("base_url must use http or https scheme")
        snap = updates.get("snapshot_path", self.config.snapshot_path)
        tmpl = updates.get("http_url_template", self.config.http_url_template)
        timeout = float(updates.get("timeout_s", self.config.timeout_s))
        if mode == "http_configured":
            if not tmpl or "{inventory_id}" not in str(tmpl):
                raise ValueError("http_configured mode requires explicit http_url_template containing '{inventory_id}'")
            parsed_tmpl = urlparse(str(tmpl))
            if parsed_tmpl.scheme != "https":
                raise ValueError("Remote inventory http_url_template must use HTTPS")

        self.config = InventoryAdapterConfig(
            enabled=enabled,
            mode=mode,
            base_url=base_url,
            snapshot_path=str(snap) if snap else None,
            http_url_template=str(tmpl) if tmpl else None,
            timeout_s=max(1.0, min(30.0, timeout)),
        )
        if self.store_path is not None:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            self.store_path.write_text(json.dumps(asdict(self.config), indent=2, allow_nan=False))
        return self.get_status()

    def lookup(self, inventory_id: str) -> dict:
        """Read-only lookup by inventory identifier. Never writes back to external services."""
        inv_id = str(inventory_id or "").strip()
        if not inv_id:
            raise ValueError("inventory_id must be non-empty")
        if not self.config.enabled or self.config.mode == "disabled":
            raise PermissionError("baza.mkal.pl inventory adapter is disabled by default; enable explicitly in Settings")

        if self.config.mode == "local_snapshot":
            if not self.config.snapshot_path:
                raise ValueError("local_snapshot mode requires snapshot_path")
            snap = Path(self.config.snapshot_path)
            if not snap.is_file() or snap.is_symlink():
                raise FileNotFoundError(f"Inventory snapshot not found: {snap}")
            payload = json.loads(snap.read_text(encoding="utf-8"))
            rows = payload.get("items", payload) if isinstance(payload, dict) else payload
            if not isinstance(rows, list):
                raise ValueError("Inventory snapshot must contain a list or {'items': [...]}")
            for row in rows:
                cand_id = str(row.get("inventory_id") or row.get("id") or "").strip()
                if cand_id == inv_id:
                    return normalize_inventory_record(row, source=f"snapshot:{snap.name}")
            raise KeyError(f"Inventory ID {inv_id!r} not found in snapshot")

        if self.config.mode == "http_configured":
            if not self.config.http_url_template or "{inventory_id}" not in self.config.http_url_template:
                raise ValueError("http_configured mode requires explicit http_url_template with '{inventory_id}'")
            url = self.config.http_url_template.replace("{inventory_id}", quote(inv_id, safe=""))
            req = urllib.request.Request(url, method="GET", headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            if isinstance(raw, list):
                raw = raw[0] if raw else {}
            if not raw.get("inventory_id") and not raw.get("id"):
                raw = {**raw, "inventory_id": inv_id}
            return normalize_inventory_record(raw, source=self.config.base_url)

        raise ValueError(f"Unsupported inventory mode: {self.config.mode!r}")
