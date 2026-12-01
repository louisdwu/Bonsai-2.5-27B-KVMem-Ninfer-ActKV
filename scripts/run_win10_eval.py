"""Reproducible Win10 + NVIDIA 621.40 benchmark & quality suite for v3 (actkv-b16k + MTP d3 adaptive).

Runs on 127.0.0.1:8081 without touching port 8080 or modifying existing Win11 result archives:
1. Uninstrumented v3-c512: 1.8K short + 47.3K (+ Pressure crossing), and fresh 88.5K (cold + follow-ups).
2. Uninstrumented v3-c1024 (--prefill-chunk 1024): 1.8K short + 47.3K (+ Pressure crossing).
3. 45K 30-turn stability (eval_suite g3) on v3-c512.
4. 48K Coding-Agent tool-loop stress on v3-c512.
5. Nsight Systems 47.3K (+ Pressure crossing) on v3-c512 for WDDM/cuda_graph.launch breakdown.
"""
from __future__ import annotations

import argparse
import datetime
import json
import platform
import statistics
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_nsys_p1  # noqa: E402
import eval_suite  # noqa: E402
import run_dfly2_p1_profile as p1  # noqa: E402
import run_opt_ab  # noqa: E402

SETTINGS = json.loads((ROOT / "local.settings.json").read_text(encoding="utf-8"))


def summarize_req(rec: dict[str, Any]) -> dict[str, Any]:
    spec = rec.get("speculative") or {}
    return {
        "ttft_s": rec.get("ttft_s"),
        "prefill_tps": rec.get("prefill_tps"),
        "wall_decode_tps": rec.get("timings_predicted_tps"),
        "prom_decode_tps": rec.get("decode_tps"),
        "ms_per_round": round(spec["ms_per_round"], 3) if spec.get("ms_per_round") is not None else None,
        "tokens_per_round": round(spec["tokens_per_round"], 3) if spec.get("tokens_per_round") is not None else None,
        "mtp_accept_rate": rec.get("mtp_accept_rate"),
        "prompt_tokens": rec.get("prompt_tokens"),
        "cached_tokens": rec.get("cached_tokens"),
        "output_tokens": spec.get("output_tokens", rec.get("completion_tokens")),
        "vram_used_mib": (rec.get("vram") or {}).get("used_mib"),
    }


def summarize_session(sess: dict[str, Any], cold_key: str) -> dict[str, Any]:
    reqs = {}
    for r in sess["requests"]:
        lbl = r["label"]
        if lbl.startswith("cold_"):
            lbl = cold_key
        reqs[lbl] = summarize_req(r)
    return {
        "recall": sess["recall"],
        "hits": sess["hits"],
        "stale_leaked": sess["stale_leaked"],
        "followup_ok": sess["followup_ok"],
        "requests": reqs,
    }


def run_nsys_47k_clean(host: str, port: int, model: str) -> dict[str, Any]:
    rep_base = ROOT / "logs" / "p1-nsys-win10-47k"
    for ext in (".nsys-rep", ".sqlite"):
        rep_base.with_suffix(ext).unlink(missing_ok=True)
    log_path = ROOT / "logs" / "p1-nsys-win10-47k.log"
    proc, tok, _ = p1.launch_server(host, port, log_path, nsys_rep_base=rep_base)
    try:
        sess = p1.run_long_profile_session(
            f"http://{host}:{port}", model, 45000, num_followups=5, include_pressure_turn=True
        )
    finally:
        # Allow nsys up to 240s to finalize .qdstrm -> .nsys-rep after /shutdown
        try:
            req = urllib.request.Request(
                f"http://{host}:{port}/shutdown",
                data=b"{}",
                headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15):
                pass
            proc.wait(timeout=240)
        except Exception:
            p1.stop_server(host, port, tok, proc)
        else:
            lf = getattr(proc, "_log_handle", None)
            if lf is not None:
                lf.close()

    rep_file = rep_base.with_suffix(".nsys-rep")
    sqlite_file = rep_base.with_suffix(".sqlite")
    subprocess.run(
        [str(p1.NSYS_EXE), "export", "--type=sqlite", "--force-overwrite=true", "-o", str(sqlite_file), str(rep_file)],
        check=True,
    )
    labels = ["startup_warmup"] + [r["label"] for r in sess["requests"]]
    analysis_out = ROOT / "logs" / "p1-nsys-win10-47k-analysis.json"
    nsys_summary = analyze_nsys_p1.analyze_sqlite(sqlite_file, labels)
    analysis_out.write_text(json.dumps(nsys_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"session": sess, "nsys_summary": nsys_summary}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/win10-621.40-benchmark.json")
    parser.add_argument("--skip-nsys", action="store_true")
    parser.add_argument("--nsys-only", action="store_true")
    args = parser.parse_args()

    host = SETTINGS["experimental_host"]
    port = int(SETTINGS["experimental_port"])
    model = SETTINGS["model_id"]
    base_url = f"http://{host}:{port}"
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.nsys_only and out_path.is_file():
        report = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        report = {
            "timestamp": datetime.datetime.now().astimezone().isoformat(),
            "os": {
                "platform": platform.platform(),
                "release": platform.release(),
                "version": platform.version(),
            },
            "gpu_pre": p1.gpu_env_snapshot(),
            "v3_c512": {},
            "v3_c1024": {},
            "g3_45k_30turns": {},
            "coding_agent_48k": {},
            "nsys_47k": {},
        }

    def save_report() -> None:
        report["updated_timestamp"] = datetime.datetime.now().astimezone().isoformat()
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not args.nsys_only:
        # 1. Uninstrumented v3-c512: 1.8K + 47.3K
        print("[1/5] Running v3-c512 uninstrumented 1.8K + 47.3K...", flush=True)
        proc, tok, load0 = p1.launch_server(host, port, ROOT / "logs" / "win10-v3-c512-47k.log")
        try:
            short_512 = p1.run_short_session(base_url, model)
            long_47_512 = p1.run_long_profile_session(base_url, model, 45000, num_followups=5, include_pressure_turn=True)
        finally:
            p1.stop_server(host, port, tok, proc)
        report["v3_c512"]["capacity"] = load0.get("capacity")
        report["v3_c512"]["short_1_8k"] = {
            "ok": short_512["ok"],
            "cold_decode_tps": short_512["requests"][0]["timings_predicted_tps"],
            "cold_prom_decode_tps": short_512["requests"][0]["decode_tps"],
            "followup_median_ttft_s": short_512["short_followup_median_ttft_s"],
            "followup_median_decode_tps": round(statistics.median([r["timings_predicted_tps"] for r in short_512["requests"][1:]]), 2),
            "followup_median_prom_decode_tps": short_512["short_followup_median_decode_tps"],
            "followup_median_mtp_accept": short_512["short_followup_median_mtp_accept"],
            "requests": short_512["requests"],
        }
        report["v3_c512"]["long_47k"] = summarize_session(long_47_512, "cold_47000")
        save_report()
        print(f"  -> c512 short={report['v3_c512']['short_1_8k']['cold_decode_tps']}/{report['v3_c512']['short_1_8k']['followup_median_decode_tps']}, 47k cold_ttft={report['v3_c512']['long_47k']['requests']['cold_47000']['ttft_s']}s", flush=True)

        # 2. Uninstrumented v3-c512: fresh 88.5K
        print("[2/5] Running v3-c512 uninstrumented 88.5K...", flush=True)
        proc, tok, _ = p1.launch_server(host, port, ROOT / "logs" / "win10-v3-c512-88k.log")
        try:
            long_88_512 = p1.run_long_profile_session(base_url, model, 85000, num_followups=5, include_pressure_turn=False)
        finally:
            p1.stop_server(host, port, tok, proc)
        report["v3_c512"]["long_88_5k"] = summarize_session(long_88_512, "cold_88500")
        save_report()
        print(f"  -> c512 88.5k cold_ttft={report['v3_c512']['long_88_5k']['requests']['cold_88500']['ttft_s']}s dec={report['v3_c512']['long_88_5k']['requests']['cold_88500']['wall_decode_tps']}", flush=True)

        # 3. Uninstrumented v3-c1024: 1.8K + 47.3K
        print("[3/5] Running v3-c1024 uninstrumented 1.8K + 47.3K...", flush=True)
        proc, tok, load0_1024 = p1.launch_server(
            host, port, ROOT / "logs" / "win10-v3-c1024-47k.log",
            extra_args=["--prefill-chunk", "1024"],
        )
        try:
            short_1024 = p1.run_short_session(base_url, model)
            long_47_1024 = p1.run_long_profile_session(base_url, model, 45000, num_followups=5, include_pressure_turn=True)
        finally:
            p1.stop_server(host, port, tok, proc)
        report["v3_c1024"]["capacity"] = load0_1024.get("capacity")
        report["v3_c1024"]["short_1_8k"] = {
            "ok": short_1024["ok"],
            "cold_decode_tps": short_1024["requests"][0]["timings_predicted_tps"],
            "cold_prom_decode_tps": short_1024["requests"][0]["decode_tps"],
            "followup_median_ttft_s": short_1024["short_followup_median_ttft_s"],
            "followup_median_decode_tps": round(statistics.median([r["timings_predicted_tps"] for r in short_1024["requests"][1:]]), 2),
            "followup_median_prom_decode_tps": short_1024["short_followup_median_decode_tps"],
            "followup_median_mtp_accept": short_1024["short_followup_median_mtp_accept"],
            "requests": short_1024["requests"],
        }
        report["v3_c1024"]["long_47k"] = summarize_session(long_47_1024, "cold_47000")
        save_report()
        print(f"  -> c1024 short={report['v3_c1024']['short_1_8k']['cold_decode_tps']}/{report['v3_c1024']['short_1_8k']['followup_median_decode_tps']}, 47k cold_ttft={report['v3_c1024']['long_47k']['requests']['cold_47000']['ttft_s']}s", flush=True)

        # 4. 45K 30-turn stability + 48K Coding-Agent tool-loop stress
        print("[4/5] Running v3-c512 45K 30-turn stability & 48K Coding-Agent...", flush=True)
        proc, tok, _ = p1.launch_server(host, port, ROOT / "logs" / "win10-v3-c512-30t.log")
        try:
            g3_res = eval_suite.run_g3_quality_and_stability(base_url, model, target_tokens_approx=45000, stability_turns=30)
        finally:
            p1.stop_server(host, port, tok, proc)
        (ROOT / "results" / "win10-g3-30t-actkv-b16k.json").write_text(
            json.dumps(g3_res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        report["g3_45k_30turns"] = {
            "status": g3_res["status"],
            "recall": g3_res["multi_needle_and_agent"]["recall"],
            "stale_leaked": g3_res["multi_needle_and_agent"]["stale_leaked"],
            "turns": g3_res["stability_30_turns"]["turns"],
            "failures": g3_res["stability_30_turns"]["failures"],
            "median_ttft_s": g3_res["stability_30_turns"]["median_ttft_s"],
            "median_decode_tps": g3_res["stability_30_turns"]["median_decode_tps"],
            "min_decode_tps": g3_res["stability_30_turns"]["min_decode_tps"],
            "max_decode_tps": g3_res["stability_30_turns"]["max_decode_tps"],
            "median_mtp_accept_rate": g3_res["stability_30_turns"]["median_mtp_accept_rate"],
        }

        proc, tok, _ = p1.launch_server(
            host, port, ROOT / "logs" / "win10-v3-c512-agent.log",
            extra_args=["--kvmem-verify-transfers"],
        )
        try:
            agent_res = run_opt_ab.run_coding_agent_workload(base_url, model)
        finally:
            p1.stop_server(host, port, tok, proc)
        report["coding_agent_48k"] = {k: v for k, v in agent_res.items() if k != "content"}
        save_report()
        print(f"  -> 30t={report['g3_45k_30turns']['status']} med={report['g3_45k_30turns']['median_decode_tps']}, agent={report['coding_agent_48k']['status']}", flush=True)

    # 5. Optional Nsight Systems 47.3K for WDDM/cuda_graph.launch attribution
    if not args.skip_nsys and p1.NSYS_EXE.is_file():
        print("[5/5] Running Nsight Systems 47.3K profile on v3-c512...", flush=True)
        nsys_47 = run_nsys_47k_clean(host, port, model)
        report["nsys_47k"] = nsys_47["nsys_summary"]
    else:
        print("[5/5] Skipping Nsight Systems phase.", flush=True)

    report["gpu_post"] = p1.gpu_env_snapshot()
    report["completed_timestamp"] = datetime.datetime.now().astimezone().isoformat()
    save_report()
    print(f"Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
