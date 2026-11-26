"""Read protected original assets and report drift; never modify the original."""
from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    baseline = json.loads((ROOT / "reference/original/baseline.json").read_text(encoding="utf-8"))
    settings = json.loads((ROOT / "local.settings.json").read_text(encoding="utf-8"))
    original = Path(baseline["original_root"]).resolve()
    errors = []
    if ROOT == original or ROOT.is_relative_to(original) or original.is_relative_to(ROOT):
        errors.append("Original project and workspace are not separate trees")
    if Path(settings["original_project"]).resolve() != original:
        errors.append("Original project path differs from captured baseline")
    if settings["experimental_port"] == settings["existing_service_port_do_not_touch"]:
        errors.append("Experiment port conflicts with protected service port")
    if settings["automatic_service_start"]:
        errors.append("Automatic experimental service start must remain disabled")
    for item in baseline["protected_files"]:
        path = original / item["path"]
        if not path.is_file():
            errors.append("Missing original file: " + item["path"])
        elif hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            errors.append("Original file changed: " + item["path"])
    for item in baseline["large_assets_metadata_only"]:
        path = original / item["path"]
        if not path.is_file():
            errors.append("Missing original large asset: " + item["path"])
            continue
        info = path.stat()
        if info.st_size != item["bytes"] or info.st_mtime_ns != item["mtime_ns"]:
            errors.append("Original large-asset metadata changed: " + item["path"])
    links = []
    for base in [ROOT / "sources", ROOT / "build", ROOT / "engine", ROOT / "models"]:
        if not base.exists():
            continue
        # Walk without following symlinks or Windows junctions.
        pending = [base]
        while pending:
            entry = pending.pop()
            if entry.is_symlink() or (hasattr(entry, "is_junction") and entry.is_junction()):
                links.append(str(entry.relative_to(ROOT)))
            elif entry.is_dir():
                pending.extend(entry.iterdir())
    if links:
        errors.append("Links/junctions require explicit isolation review: " + ", ".join(links[:10]))
    result = {
        "status": "pass" if not errors else "failed",
        "checked_local_time": datetime.datetime.now().astimezone().isoformat(),
        "workspace": str(ROOT),
        "original_project": str(original),
        "protected_file_hashes_checked": len(baseline["protected_files"]),
        "large_asset_metadata_checked": len(baseline["large_assets_metadata_only"]),
        "original_active_logs_excluded": True,
        "large_assets_fully_hashed": False,
        "service_or_gpu_operations_performed": False,
        "errors": errors,
    }
    destination = ROOT / "results/isolation-check.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
