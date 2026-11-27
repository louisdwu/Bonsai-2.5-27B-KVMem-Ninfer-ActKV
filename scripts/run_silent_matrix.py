"""Silent-GPU matrix runner for Phase 1 post-optimization benchmarks on 127.0.0.1:8081.

Covers:
  1. 47k 30-turn stability for actkv-b16k, legacy-b16k, actkv-b32k, layerwise-b32k.
  2. 88.5k stress + larger-B probe (24576, 32768, 40960) on actkv and legacy + layerwise-b32k.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import secrets
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_suite  # noqa: E402
import run_g4_ab  # noqa: E402

SETTINGS = json.loads((ROOT / "local.settings.json").read_text(encoding="utf-8"))
PORTED_EXE = ROOT / "build" / "ninfer-sm75" / "portable" / "ninfer-serve.exe"

COMMON_KVMEM = [
    "--max-context", "131072", "--rope-yarn", "--kv-dtype", "rk4v4", "--gdn-state-fp16",
    "--kvmem", "--kvmem-gen-reserve", "1024", "--prefill-chunk", "512",
    "--spec", "mtp", "--draft-tokens", "3",
]


def boot_and_run(tag: str, log_path: Path, extra_args: list[str], fn: Any) -> dict[str, Any]:
    host = SETTINGS["experimental_host"]
    port = int(SETTINGS["experimental_port"])
    if port == int(SETTINGS["existing_service_port_do_not_touch"]):
        raise RuntimeError("Refusing protected port 8080")
    if run_g4_ab.port_open(host, port):
        raise RuntimeError(f"Port {host}:{port} already in use")

    tmp_dir = ROOT / "cache" / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TEMP"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)

    tok = secrets.token_hex(12)
    base_url = f"http://{host}:{port}"
    cmd = [
        str(PORTED_EXE), SETTINGS["model_path"],
        "--model-id", SETTINGS["model_id"], "--host", host, "--port", str(port),
        "--admin-token", tok, *COMMON_KVMEM, *extra_args,
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(ROOT), env=env)
        try:
            load_info = run_g4_ab.wait_ready(base_url, proc, timeout_s=120)
            res = fn(base_url, load_info)
            return {"booted": True, "kv_capacity_tokens": load_info.get("capacity", {}).get("kv_capacity_tokens"), "result": res}
        except Exception as exc:
            return {"booted": False, "error": str(exc)}
        finally:
            run_g4_ab.shutdown_server(base_url, tok, proc)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["30t", "85k-largeb", "all"], default="all")
    args = parser.parse_args()

    if args.part in ("30t", "all"):
        arms_30t = [
            ("actkv-b16k", ["--kvmem-actkv", "--kvmem-recall-strategy", "legacy", "--kvmem-query-scorer", "page-softmax", "--kvmem-budget", "16384"]),
            ("legacy-b16k", ["--kvmem-recall-strategy", "legacy", "--kvmem-query-scorer", "page-softmax", "--kvmem-budget", "16384"]),
            ("actkv-b32k", ["--kvmem-actkv", "--kvmem-recall-strategy", "legacy", "--kvmem-query-scorer", "page-softmax", "--kvmem-budget", "32768"]),
            ("layerwise-b32k", ["--kvmem-recall-strategy", "layerwise", "--kvmem-budget", "32768"]),
        ]
        summary_30t: dict[str, Any] = {"timestamp": datetime.datetime.now().astimezone().isoformat(), "arms": {}}
        for name, extra in arms_30t:
            out_arm = ROOT / "results" / f"opt-g3-30t-{name}.json"
            run = boot_and_run(
                f"30t-{name}",
                ROOT / "logs" / f"opt-g3-30t-{name}.log",
                extra,
                lambda url, _li: eval_suite.run_g3_quality_and_stability(url, SETTINGS["model_id"], target_tokens_approx=45000, stability_turns=30),
            )
            if run["booted"]:
                r = run["result"]
                r["timestamp"] = datetime.datetime.now().astimezone().isoformat()
                out_arm.write_text(json.dumps(r, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                s = r["stability_30_turns"]
                m = r["multi_needle_and_agent"]
                summary_30t["arms"][name] = {
                    "status": r["status"], "kv_capacity_tokens": run["kv_capacity_tokens"],
                    "recall": m["recall"], "failures": s["failures"],
                    "cold_ttft_s": m["result"]["ttft_s"],
                    "median_ttft_s": s["median_ttft_s"],
                    "median_decode_tps": s["median_decode_tps"],
                    "min_decode_tps": s["min_decode_tps"],
                    "max_decode_tps": s["max_decode_tps"],
                    "median_mtp_accept_rate": s["median_mtp_accept_rate"],
                    "peak_vram_used_mib": m["result"]["vram"].get("used_mib"),
                    "host_kv_bytes": r["load_after"].get("kvmem", {}).get("physical_payload_bytes"),
                }
            else:
                summary_30t["arms"][name] = run
            print(f"[30t {name}] {summary_30t['arms'][name]}", flush=True)
        (ROOT / "results" / "opt-g3-30t-summary.json").write_text(json.dumps(summary_30t, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.part in ("85k-largeb", "all"):
        arms_85k = [
            ("actkv-b16k", ["--kvmem-actkv", "--kvmem-recall-strategy", "legacy", "--kvmem-query-scorer", "page-softmax", "--kvmem-budget", "16384"]),
            ("legacy-b16k", ["--kvmem-recall-strategy", "legacy", "--kvmem-query-scorer", "page-softmax", "--kvmem-budget", "16384"]),
            ("actkv-b24k", ["--kvmem-actkv", "--kvmem-recall-strategy", "legacy", "--kvmem-query-scorer", "page-softmax", "--kvmem-budget", "24576"]),
            ("legacy-b24k", ["--kvmem-recall-strategy", "legacy", "--kvmem-query-scorer", "page-softmax", "--kvmem-budget", "24576"]),
            ("actkv-b32k", ["--kvmem-actkv", "--kvmem-recall-strategy", "legacy", "--kvmem-query-scorer", "page-softmax", "--kvmem-budget", "32768"]),
            ("legacy-b32k", ["--kvmem-recall-strategy", "legacy", "--kvmem-query-scorer", "page-softmax", "--kvmem-budget", "32768"]),
            ("layerwise-b32k", ["--kvmem-recall-strategy", "layerwise", "--kvmem-budget", "32768"]),
            ("actkv-b40k", ["--kvmem-actkv", "--kvmem-recall-strategy", "legacy", "--kvmem-query-scorer", "page-softmax", "--kvmem-budget", "40960"]),
        ]
        summary_85k: dict[str, Any] = {"timestamp": datetime.datetime.now().astimezone().isoformat(), "arms": {}}
        for name, extra in arms_85k:
            run = boot_and_run(
                f"85k-{name}",
                ROOT / "logs" / f"opt-85k-{name}.log",
                extra,
                lambda url, _li: run_g4_ab.run_long_workload(url, SETTINGS["model_id"], target_tokens=85000, turns=5),
            )
            summary_85k["arms"][name] = run
            print(f"[85k {name}] booted={run.get('booted')} kv_cap={run.get('kv_capacity_tokens')} res={run.get('result') or run.get('error')}", flush=True)
        (ROOT / "results" / "opt-85k-and-largeB.json").write_text(json.dumps(summary_85k, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
