"""G4 Fair A/B Comparison runner (>=3 cold-start runs per arm on 127.0.0.1:8081).

Reuses eval_suite.py primitives under identical GPU, model, sampling (temperature=0.0),
and fixed prompt workloads without touching port 8080 or modifying the original directory.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import secrets
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_suite  # noqa: E402

SETTINGS = json.loads((ROOT / "local.settings.json").read_text(encoding="utf-8"))
PORTED_EXE = ROOT / "build" / "ninfer-sm75" / "portable" / "ninfer-serve.exe"
ORIG_EXE = Path(
    r"C:\Users\Louis\Documents\vibecoding\2080ti-llm\Bonsai-2.5-27B-ninfer-q2-rk4v4\engine\ninfer-windows-x64-cuda13.4-sm75-80-86-89-120a-9ba127602246\ninfer-serve.exe"
)


def port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def wait_ready(base_url: str, proc: subprocess.Popen[bytes], timeout_s: int = 120) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    last_err = ""
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"ninfer-serve exited early with code {proc.returncode}")
        try:
            data = eval_suite.http_json(f"{base_url}/v1/load", timeout=2)
            if data.get("loaded", True):
                return data
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.5)
    raise TimeoutError(f"Server not ready within {timeout_s}s: {last_err}")


def shutdown_server(base_url: str, admin_token: str, proc: subprocess.Popen[bytes]) -> None:
    try:
        req = urllib.request.Request(
            f"{base_url}/shutdown",
            data=b"{}",
            headers={"Authorization": f"Bearer {admin_token}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10):
            pass
        proc.wait(timeout=15)
        return
    except Exception:
        pass
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def run_short_workload(base_url: str, model: str, turns: int = 5) -> dict[str, Any]:
    # ~1.8k-token technical prompt + 5 follow-up turns for apples-to-apples speed comparison.
    blocks = [eval_suite.build_filler_block(i, approx_words=150) for i in range(6)]
    corpus = "\n".join(blocks)
    conv: list[dict[str, Any]] = [
        {"role": "system", "content": "Be accurate and concise."},
        {"role": "user", "content": f"Reference logs (anchor CODE=AMBER-204):\n{corpus}\nConfirm CODE and summarize subsystem health in 2 bullets."},
    ]
    cold = eval_suite.chat_request(base_url, model, conv, max_tokens=512, stream=True)
    conv.append({"role": "assistant", "content": cold["content"]})
    follow_ups = []
    for t in range(1, turns + 1):
        conv.append({"role": "user", "content": f"Turn {t}: repeat anchor CODE and list shard count=6 in one line."})
        r = eval_suite.chat_request(base_url, model, conv, max_tokens=256, stream=True)
        follow_ups.append(r)
        conv.append({"role": "assistant", "content": r["content"]})
    dec_rates = [x["prometheus_delta"]["decode_tps"] for x in follow_ups if x["prometheus_delta"]["decode_tps"]]
    acc_rates = [x["prometheus_delta"]["mtp_accept_rate"] for x in follow_ups if x["prometheus_delta"]["mtp_accept_rate"] is not None]
    ttfts = [x["ttft_s"] for x in follow_ups if x["ttft_s"] is not None]
    return {
        "ok": ("AMBER-204" in cold["content"]) and all("AMBER-204" in x["content"] and x["finish_reason"] == "stop" for x in follow_ups),
        "cold_prompt_tokens": cold["prometheus_delta"]["prompt_tokens"],
        "cold_ttft_s": cold["ttft_s"],
        "cold_prefill_tps": cold["prometheus_delta"]["prefill_tps"],
        "cold_decode_tps": cold["prometheus_delta"]["decode_tps"],
        "cold_mtp_accept": cold["prometheus_delta"]["mtp_accept_rate"],
        "followup_median_ttft_s": round(statistics.median(ttfts), 4) if ttfts else None,
        "followup_median_decode_tps": round(statistics.median(dec_rates), 2) if dec_rates else None,
        "followup_median_mtp_accept": round(statistics.median(acc_rates), 4) if acc_rates else None,
        "peak_vram_used_mib": max([cold["vram"].get("used_mib", 0), *[x["vram"].get("used_mib", 0) for x in follow_ups]]),
    }


def run_long_workload(base_url: str, model: str, target_tokens: int = 45000, turns: int = 5) -> dict[str, Any]:
    try:
        res = eval_suite.run_g3_quality_and_stability(base_url, model, target_tokens_approx=target_tokens, stability_turns=turns)
        m = res["multi_needle_and_agent"]
        r = m["result"]
        s = res["stability_30_turns"]
        km = res["load_after"].get("kvmem", {})
        return {
            "status": res["status"],
            "error": None,
            "cold_prompt_tokens": r["prometheus_delta"]["prompt_tokens"],
            "cold_ttft_s": r["ttft_s"],
            "cold_prefill_tps": r["prometheus_delta"]["prefill_tps"],
            "cold_decode_tps": r["prometheus_delta"]["decode_tps"],
            "cold_mtp_accept": r["prometheus_delta"]["mtp_accept_rate"],
            "recall": m["recall"],
            "stale_leaked": m["stale_leaked"],
            "followup_failures": s["failures"],
            "followup_median_ttft_s": s["median_ttft_s"],
            "followup_median_decode_tps": s["median_decode_tps"],
            "followup_median_mtp_accept": s["median_mtp_accept_rate"],
            "host_kv_bytes": km.get("physical_payload_bytes", res["load_after"].get("occupancy", {}).get("host_kv_bytes", 0)),
            "history_restored_bytes": km.get("history_restored_bytes", 0),
            "peak_vram_used_mib": r["vram"].get("used_mib"),
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


def summarize_metric(values: list[float | None]) -> dict[str, Any]:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {"n": 0, "median": None, "min": None, "max": None}
    return {
        "n": len(clean),
        "median": round(statistics.median(clean), 4),
        "min": round(min(clean), 4),
        "max": round(max(clean), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--long-tokens", type=int, default=45000)
    parser.add_argument("--arms", default="orig-mtp-d3,orig-no-mtp,ported-legacy-mtp3-b32k,ported-actkv-ps-mtp3-b32k,ported-layerwise-mtp3-b32k")
    parser.add_argument("--out", default="results/g4-ab-comparison.json")
    args = parser.parse_args()

    host = SETTINGS["experimental_host"]
    port = int(SETTINGS["experimental_port"])
    if port == int(SETTINGS["existing_service_port_do_not_touch"]):
        raise RuntimeError("Refusing protected port 8080")

    common_orig = [
        "--kv-capacity", "auto", "--kv-headroom-mib", "0",
        "--device-snapshot-slots", "1", "--kv-dtype", "rk4v4", "--gdn-state-fp16",
        "--rope-yarn", "--host-cache-mib", "auto",
    ]
    common_kvmem = [
        "--rope-yarn", "--kv-dtype", "rk4v4", "--gdn-state-fp16",
        "--kvmem", "--kvmem-gen-reserve", "1024", "--prefill-chunk", "512",
    ]

    all_arms = [
        {"name": "orig-mtp-d3", "exe": ORIG_EXE, "context_tiers": [65536, 49152, 32768], "args": [*common_orig, "--spec", "mtp", "--draft-tokens", "3"]},
        {"name": "orig-no-mtp", "exe": ORIG_EXE, "context_tiers": [131072, 98304, 65536, 49152], "args": [*common_orig, "--spec", "none"]},
        {"name": "ported-legacy-mtp3-b32k", "exe": PORTED_EXE, "context_tiers": [131072], "args": [*common_kvmem, "--kvmem-recall-strategy", "legacy", "--kvmem-budget", "32768", "--spec", "mtp", "--draft-tokens", "3"]},
        {"name": "ported-actkv-ps-mtp3-b32k", "exe": PORTED_EXE, "context_tiers": [131072], "args": [*common_kvmem, "--kvmem-actkv", "--kvmem-recall-strategy", "legacy", "--kvmem-query-scorer", "page-softmax", "--kvmem-budget", "32768", "--spec", "mtp", "--draft-tokens", "3"]},
        {"name": "ported-layerwise-mtp3-b32k", "exe": PORTED_EXE, "context_tiers": [131072], "args": [*common_kvmem, "--kvmem-recall-strategy", "layerwise", "--kvmem-budget", "32768", "--spec", "mtp", "--draft-tokens", "3"]},
        {"name": "ported-legacy-mtp3-b16k", "exe": PORTED_EXE, "context_tiers": [131072], "args": [*common_kvmem, "--kvmem-recall-strategy", "legacy", "--kvmem-budget", "16384", "--spec", "mtp", "--draft-tokens", "3"]},
        {"name": "ported-actkv-ps-mtp3-b16k", "exe": PORTED_EXE, "context_tiers": [131072], "args": [*common_kvmem, "--kvmem-actkv", "--kvmem-recall-strategy", "legacy", "--kvmem-query-scorer", "page-softmax", "--kvmem-budget", "16384", "--spec", "mtp", "--draft-tokens", "3"]},
    ]
    selected = {x.strip() for x in args.arms.split(",") if x.strip()}
    arms = [a for a in all_arms if a["name"] in selected]

    tmp_dir = ROOT / "cache" / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TEMP"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)

    report: dict[str, Any] = {
        "stage": "G4",
        "timestamp": datetime.datetime.now().astimezone().isoformat(),
        "repeats": args.repeats,
        "long_tokens_target": args.long_tokens,
        "arms": {},
    }

    for arm in arms:
        arm_runs: list[dict[str, Any]] = []
        for rep in range(1, args.repeats + 1):
            if port_open(host, port):
                raise RuntimeError(f"Port {host}:{port} busy before {arm['name']} rep {rep}")
            token = secrets.token_hex(12)
            base_url = f"http://{host}:{port}"
            loaded_tier = None
            last_exc: Exception | None = None
            for ctx_tier in arm["context_tiers"]:
                log_path = ROOT / "logs" / f"g4-{arm['name']}-rep{rep}.log"
                cmd = [
                    str(arm["exe"]),
                    SETTINGS["model_path"],
                    "--model-id", SETTINGS["model_id"],
                    "--host", host,
                    "--port", str(port),
                    "--admin-token", token,
                    "--max-context", str(ctx_tier),
                    *arm["args"],
                ]
                with log_path.open("wb") as log_f:
                    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, cwd=str(ROOT), env=env)
                    try:
                        load_info = wait_ready(base_url, proc, timeout_s=120)
                        loaded_tier = ctx_tier
                        short_res = run_short_workload(base_url, SETTINGS["model_id"], turns=5)
                        long_res = run_long_workload(base_url, SETTINGS["model_id"], target_tokens=args.long_tokens, turns=5)
                        arm_runs.append({
                            "rep": rep,
                            "booted_max_context": ctx_tier,
                            "kv_capacity_tokens": load_info.get("capacity", {}).get("kv_capacity_tokens"),
                            "short": short_res,
                            "long": long_res,
                        })
                        print(f"[{arm['name']} rep={rep}] ctx={ctx_tier} kv_cap={arm_runs[-1]['kv_capacity_tokens']} short_dec={short_res['followup_median_decode_tps']} long={long_res.get('status')} long_dec={long_res.get('followup_median_decode_tps')}", flush=True)
                        break
                    except Exception as exc:
                        last_exc = exc
                        print(f"[{arm['name']} rep={rep}] ctx={ctx_tier} failed to boot: {exc}", flush=True)
                    finally:
                        shutdown_server(base_url, token, proc)
            if loaded_tier is None:
                raise RuntimeError(f"All context tiers failed for {arm['name']} rep {rep}: {last_exc}")

        report["arms"][arm["name"]] = {
            "booted_max_contexts": [r["booted_max_context"] for r in arm_runs],
            "kv_capacity_tokens": [r["kv_capacity_tokens"] for r in arm_runs],
            "short_summary": {
                "pass_count": sum(1 for r in arm_runs if r["short"]["ok"]),
                "cold_ttft_s": summarize_metric([r["short"]["cold_ttft_s"] for r in arm_runs]),
                "followup_decode_tps": summarize_metric([r["short"]["followup_median_decode_tps"] for r in arm_runs]),
                "followup_mtp_accept": summarize_metric([r["short"]["followup_median_mtp_accept"] for r in arm_runs]),
                "peak_vram_used_mib": summarize_metric([r["short"]["peak_vram_used_mib"] for r in arm_runs]),
            },
            "long_summary": {
                "pass_count": sum(1 for r in arm_runs if r["long"].get("status") == "pass"),
                "recall": summarize_metric([r["long"].get("recall") for r in arm_runs]),
                "cold_ttft_s": summarize_metric([r["long"].get("cold_ttft_s") for r in arm_runs]),
                "cold_prefill_tps": summarize_metric([r["long"].get("cold_prefill_tps") for r in arm_runs]),
                "followup_ttft_s": summarize_metric([r["long"].get("followup_median_ttft_s") for r in arm_runs]),
                "followup_decode_tps": summarize_metric([r["long"].get("followup_median_decode_tps") for r in arm_runs]),
                "followup_mtp_accept": summarize_metric([r["long"].get("followup_median_mtp_accept") for r in arm_runs]),
                "peak_vram_used_mib": summarize_metric([r["long"].get("peak_vram_used_mib") for r in arm_runs]),
                "errors": [r["long"].get("error") for r in arm_runs if r["long"].get("error")],
            },
            "runs": arm_runs,
        }
        out_path = ROOT / args.out
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
