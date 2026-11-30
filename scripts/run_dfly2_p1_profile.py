"""P1 Baseline & Bottleneck Profiler for actkv-b16k + MTP draft=3 adaptive on 127.0.0.1:8081.

Executes strictly separated phases without altering inference source code or touching port 8080:
1. Uninstrumented baseline: short (~1.8k), 47.3k (cold + cached follow-ups + Pressure-crossing gen),
   and 88.5k (cold + cached follow-ups).
2. Diagnostic transfer/selection-count run (--kvmem-verify-transfers) on 47.3k + Pressure-crossing.
3. Nsight Systems (--trace=cuda,nvtx --cuda-graph-trace=node) runs on 47.3k and 88.5k,
   followed by SQLite attribution via analyze_nsys_p1.py.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import secrets
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_suite  # noqa: E402
import analyze_nsys_p1  # noqa: E402

SETTINGS = json.loads((ROOT / "local.settings.json").read_text(encoding="utf-8"))
SERVER_EXE = ROOT / "build" / "ninfer-sm75" / "portable" / "ninfer-serve.exe"
NSYS_EXE = Path(r"C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe")

BASE_ARGS = [
    "--max-context", "131072",
    "--rope-yarn",
    "--kv-dtype", "rk4v4",
    "--gdn-state-fp16",
    "--kvmem",
    "--kvmem-actkv",
    "--kvmem-recall-strategy", "legacy",
    "--kvmem-query-scorer", "page-softmax",
    "--kvmem-budget", "16384",
    "--kvmem-gen-reserve", "1024",
    "--kvmem-query-max-tokens", "512",
    "--kvmem-query-replay-max-tokens", "2048",
    "--prefill-chunk", "512",
    "--spec", "mtp",
    "--draft-tokens", "3",
    "--adaptive-mtp",
]


def port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def gpu_env_snapshot() -> dict[str, Any]:
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=timestamp,name,driver_version,temperature.gpu,clocks.gr,clocks.mem,utilization.gpu,memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}
    parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
    return {
        "timestamp": parts[0],
        "name": parts[1],
        "driver_version": parts[2],
        "temp_c": float(parts[3]),
        "clocks_gr_mhz": int(parts[4]),
        "clocks_mem_mhz": int(parts[5]),
        "util_gpu_pct": int(parts[6]),
        "vram_total_mib": int(parts[7]),
        "vram_used_mib": int(parts[8]),
        "vram_free_mib": int(parts[9]),
    }


def wait_ready(base_url: str, proc: subprocess.Popen[bytes], timeout_s: int = 180) -> dict[str, Any]:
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
        with urllib.request.urlopen(req, timeout=15):
            pass
        proc.wait(timeout=30)
        return
    except Exception:
        pass
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def launch_server(
    host: str, port: int, log_path: Path, extra_args: list[str] | None = None,
    nsys_rep_base: Path | None = None,
) -> tuple[subprocess.Popen[bytes], str, dict[str, Any]]:
    if port == int(SETTINGS["existing_service_port_do_not_touch"]):
        raise RuntimeError("Refusing protected port 8080")
    if port_open(host, port):
        raise RuntimeError(f"Port {host}:{port} already occupied")
    tok = secrets.token_hex(12)
    server_cmd = [
        str(SERVER_EXE), SETTINGS["model_path"],
        "--model-id", SETTINGS["model_id"],
        "--host", host, "--port", str(port),
        "--admin-token", tok,
        *BASE_ARGS,
        *(extra_args or []),
    ]
    if nsys_rep_base is not None:
        cmd = [
            str(NSYS_EXE), "profile",
            "-o", str(nsys_rep_base), "-f", "true",
            "--trace=cuda,nvtx", "--cuda-graph-trace=node", "--sample=none",
            *server_cmd,
        ]
    else:
        cmd = server_cmd
    tmp_dir = ROOT / "cache" / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TEMP"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lf = log_path.open("wb")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(ROOT), env=env)
    proc._log_handle = lf  # type: ignore[attr-defined]
    load_info = wait_ready(f"http://{host}:{port}", proc, timeout_s=180)
    return proc, tok, load_info


def stop_server(host: str, port: int, tok: str, proc: subprocess.Popen[bytes]) -> None:
    try:
        shutdown_server(f"http://{host}:{port}", tok, proc)
    finally:
        lf = getattr(proc, "_log_handle", None)
        if lf is not None:
            lf.close()


def build_long_conv(target_tokens_approx: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    needles = [
        ("alpha_module.py", "ALPHA_KEY", "CEDAR-4109", 0.05),
        ("beta_config.toml", "BETA_PORT", "PORT-8842", 0.25),
        ("gamma_schema.sql", "GAMMA_SHARD", "SHARD-907B", 0.50),
        ("delta_ops.md", "DELTA_POLICY", "ROTATE-OLD-1122", 0.65),
        ("delta_ops_override.md", "DELTA_POLICY", "ROTATE-NEW-7755", 0.85),
    ]
    total_blocks = max(60, target_tokens_approx // 330)
    slots: dict[int, str] = {}
    for fname, key, val, depth in needles:
        idx = min(total_blocks - 1, max(0, int(depth * total_blocks)))
        while idx in slots:
            idx += 1
        note = " (SUPERSEDED)" if val == "ROTATE-OLD-1122" else (" (CURRENT AUTHORITATIVE OVERRIDE)" if val == "ROTATE-NEW-7755" else "")
        slots[idx] = f"\n--- FILE: {fname} ---\n{key} = {val}{note}\n"

    chunks: list[str] = []
    for i in range(total_blocks):
        chunks.append(eval_suite.build_filler_block(i))
        if i in slots:
            chunks.append(slots[i])

    num_shards = 5
    shard_size = max(1, (len(chunks) + num_shards - 1) // num_shards)
    shards = ["\n".join(chunks[i * shard_size:(i + 1) * shard_size]) for i in range(num_shards)]

    tools_schema = [{
        "type": "function",
        "function": {
            "name": "read_shard",
            "description": "Read a numbered archive shard or config file.",
            "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        },
    }]
    conv: list[dict[str, Any]] = [
        {"role": "system", "content": (
            "You are a precise code/document auditor. Always verify facts strictly from the provided archive shards. "
            "When a later file overrides an earlier setting, report ONLY the authoritative current value and cite filenames."
        )},
        {"role": "user", "content": "Audit the 5 archive shards (shard_0..shard_4) plus omega_gate.env via read_shard, then answer final verification questions."},
    ]
    for s_idx, s_body in enumerate(shards):
        cid = f"call_shard_{s_idx}"
        conv.append({
            "role": "assistant", "content": f"Reading archive shard_{s_idx}.",
            "tool_calls": [{"id": cid, "type": "function", "function": {"name": "read_shard", "arguments": json.dumps({"name": f"shard_{s_idx}"})}}],
        })
        conv.append({"role": "tool", "tool_call_id": cid, "content": s_body})
    conv.append({
        "role": "assistant", "content": "Now reading omega_gate.env.",
        "tool_calls": [{"id": "call_omega", "type": "function", "function": {"name": "read_shard", "arguments": "{\"name\": \"omega_gate.env\"}"}}],
    })
    conv.append({
        "role": "tool", "tool_call_id": "call_omega",
        "content": "--- FILE: omega_gate.env ---\nOMEGA_GATE = FALCON-6631\nCross-check ALPHA_KEY, BETA_PORT, GAMMA_SHARD, and current DELTA_POLICY.",
    })
    conv.append({
        "role": "user",
        "content": "Summarize strictly in one concise list with filenames: (1) ALPHA_KEY, (2) BETA_PORT, (3) GAMMA_SHARD, (4) current authoritative DELTA_POLICY, (5) OMEGA_GATE.",
    })
    return conv, tools_schema, ["CEDAR-4109", "PORT-8842", "SHARD-907B", "ROTATE-NEW-7755", "FALCON-6631"]


def compact_chat_record(label: str, res: dict[str, Any], load_before: dict[str, Any], load_after: dict[str, Any]) -> dict[str, Any]:
    kb = load_before.get("kvmem", {})
    ka = load_after.get("kvmem", {})
    spec = (res.get("kvmem") or {}).get("speculative") or {}
    cache_reuse = (res.get("kvmem") or {}).get("cache_reuse") or {}
    return {
        "label": label,
        "ttft_s": res["ttft_s"],
        "elapsed_s": res["elapsed_s"],
        "finish_reason": res["finish_reason"],
        "prompt_tokens": (res.get("usage") or {}).get("prompt_tokens"),
        "cached_tokens": ((res.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
        "completion_tokens": (res.get("usage") or {}).get("completion_tokens"),
        "reasoning_tokens": ((res.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "prefill_tps": res["prometheus_delta"].get("prefill_tps"),
        "decode_tps": res["prometheus_delta"].get("decode_tps"),
        "timings_predicted_tps": round(res["timings"]["predicted_per_second"], 2) if res.get("timings", {}).get("predicted_per_second") else None,
        "mtp_accept_rate": res["prometheus_delta"].get("mtp_accept_rate"),
        "speculative": spec,
        "cache_reuse": cache_reuse,
        "vram": res["vram"],
        "kvmem_delta": {
            "history_hits": ka.get("history_hits", 0) - kb.get("history_hits", 0),
            "history_misses": ka.get("history_misses", 0) - kb.get("history_misses", 0),
            "history_swaps": ka.get("history_swaps", 0) - kb.get("history_swaps", 0),
            "history_evictions": ka.get("history_evictions", 0) - kb.get("history_evictions", 0),
            "history_retention_evictions": ka.get("history_retention_evictions", 0) - kb.get("history_retention_evictions", 0),
            "history_restored_bytes": ka.get("history_restored_bytes", 0) - kb.get("history_restored_bytes", 0),
            "history_spilled_bytes": ka.get("history_spilled_bytes", 0) - kb.get("history_spilled_bytes", 0),
            "host_payload_bytes_after": ka.get("host_payload_bytes", 0),
            "statistics_bytes_after": ka.get("statistics_bytes", 0),
            "transfer_staging_bytes_after": ka.get("transfer_staging_bytes", 0),
        },
    }


def run_short_session(base_url: str, model: str) -> dict[str, Any]:
    blocks = [eval_suite.build_filler_block(i, approx_words=150) for i in range(6)]
    corpus = "\n".join(blocks)
    conv: list[dict[str, Any]] = [
        {"role": "system", "content": "Be accurate and concise."},
        {"role": "user", "content": f"Reference logs (anchor CODE=AMBER-204):\n{corpus}\nConfirm CODE and summarize subsystem health in 2 bullets."},
    ]
    lb = eval_suite.http_json(f"{base_url}/v1/load")
    cold = eval_suite.chat_request(base_url, model, conv, max_tokens=512, stream=True)
    la = eval_suite.http_json(f"{base_url}/v1/load")
    records = [compact_chat_record("short_cold", cold, lb, la)]
    conv.append({"role": "assistant", "content": cold["content"]})
    ok = "AMBER-204" in cold["content"]
    for t in range(1, 6):
        conv.append({"role": "user", "content": f"Turn {t}: repeat anchor CODE and list shard count=6 in one line."})
        lb = eval_suite.http_json(f"{base_url}/v1/load")
        r = eval_suite.chat_request(base_url, model, conv, max_tokens=256, stream=True)
        la = eval_suite.http_json(f"{base_url}/v1/load")
        records.append(compact_chat_record(f"short_followup_{t}", r, lb, la))
        ok = ok and ("AMBER-204" in r["content"]) and (r["finish_reason"] == "stop")
        conv.append({"role": "assistant", "content": r["content"]})
    f_dec = [x["decode_tps"] for x in records[1:] if x["decode_tps"]]
    f_ttft = [x["ttft_s"] for x in records[1:] if x["ttft_s"] is not None]
    f_acc = [x["mtp_accept_rate"] for x in records[1:] if x["mtp_accept_rate"] is not None]
    return {
        "ok": ok,
        "short_followup_median_ttft_s": round(statistics.median(f_ttft), 4),
        "short_followup_median_decode_tps": round(statistics.median(f_dec), 2),
        "short_followup_median_mtp_accept": round(statistics.median(f_acc), 4),
        "requests": records,
    }


def run_long_profile_session(
    base_url: str, model: str, target_tokens: int,
    num_followups: int = 5, include_pressure_turn: bool = True,
) -> dict[str, Any]:
    conv, tools_schema, expected = build_long_conv(target_tokens)
    lb = eval_suite.http_json(f"{base_url}/v1/load")
    cold = eval_suite.chat_request(base_url, model, conv, max_tokens=2048, stream=True, tools=tools_schema)
    la = eval_suite.http_json(f"{base_url}/v1/load")
    hits = [k for k in expected if k in cold["content"]]
    stale_leaked = "ROTATE-OLD-1122" in cold["content"] and "supersede" not in cold["content"].lower() and "override" not in cold["content"].lower()
    records = [compact_chat_record(f"cold_{target_tokens}", cold, lb, la)]
    conv.append({"role": "assistant", "content": cold["content"]})

    followup_ok = True
    for t in range(1, num_followups + 1):
        code = f"TURN-{t:02d}-{(t * 37) % 100:02d}"
        if t == 1:
            q = f"Remember marker {code} for later, and confirm GAMMA_SHARD again."
            must_all = ["SHARD-907B"]
        else:
            q = f"Acknowledge {code} and repeat BETA_PORT and current DELTA_POLICY."
            must_all = ["PORT-8842", "ROTATE-NEW-7755"]
        conv.append({"role": "user", "content": q})
        lb = eval_suite.http_json(f"{base_url}/v1/load")
        r = eval_suite.chat_request(base_url, model, conv, max_tokens=512, stream=True, tools=tools_schema)
        la = eval_suite.http_json(f"{base_url}/v1/load")
        followup_ok = followup_ok and (r["finish_reason"] == "stop") and all(m in r["content"] for m in must_all)
        records.append(compact_chat_record(f"followup_{t}", r, lb, la))
        conv.append({"role": "assistant", "content": r["content"]})

    if include_pressure_turn:
        # Cross R=1024 reserve in a single long generation turn to observe DecodePressure in steady-state decode.
        q_long = (
            "Write a comprehensive, thorough technical audit report covering all 5 archive shards and omega_gate.env. "
            "Include 12 numbered sections: (1) Scope & methodology, (2) alpha_module.py details, (3) beta_config.toml details, "
            "(4) gamma_schema.sql details, (5) delta_ops.md vs delta_ops_override.md reconciliation, (6) omega_gate.env verification, "
            "(7) telemetry shard parity summary, (8) risk assessment, (9) remediation checklist with 10 action items, "
            "(10) verification criteria, (11) rollback plan, and (12) final sign-off values (ALPHA_KEY, BETA_PORT, GAMMA_SHARD, DELTA_POLICY, OMEGA_GATE, TURN-01-37). "
            "Be exhaustive and explicit in every section (target ~1100-1400 words)."
        )
        conv.append({"role": "user", "content": q_long})
        lb = eval_suite.http_json(f"{base_url}/v1/load")
        r_press = eval_suite.chat_request(base_url, model, conv, max_tokens=1600, stream=True, tools=tools_schema)
        la = eval_suite.http_json(f"{base_url}/v1/load")
        records.append(compact_chat_record("pressure_crossing_gen", r_press, lb, la))
        conv.append({"role": "assistant", "content": r_press["content"]})

        conv.append({"role": "user", "content": "Post-audit check: confirm TURN-01-37, ALPHA_KEY, DELTA_POLICY, and OMEGA_GATE concisely."})
        lb = eval_suite.http_json(f"{base_url}/v1/load")
        r_post = eval_suite.chat_request(base_url, model, conv, max_tokens=512, stream=True, tools=tools_schema)
        la = eval_suite.http_json(f"{base_url}/v1/load")
        followup_ok = followup_ok and all(m in r_post["content"] for m in ["TURN-01-37", "CEDAR-4109", "ROTATE-NEW-7755", "FALCON-6631"])
        records.append(compact_chat_record("post_pressure_followup", r_post, lb, la))
        conv.append({"role": "assistant", "content": r_post["content"]})

    return {
        "recall": len(hits) / len(expected),
        "hits": hits,
        "stale_leaked": stale_leaked,
        "followup_ok": followup_ok,
        "load_end": eval_suite.http_json(f"{base_url}/v1/load"),
        "requests": records,
    }


def parse_diag_log(log_path: Path) -> dict[str, Any]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    counts = {
        "KVMEM_RETRIEVAL": len(re.findall(r"KVMEM_RETRIEVAL ", text)),
        "KVMEM_REPLAY_QUERY_SELECTION": len(re.findall(r"KVMEM_REPLAY_QUERY_SELECTION ", text)),
        "KVMEM_PRESSURE_prefill": len(re.findall(r"KVMEM_PRESSURE phase=prefill", text)),
        "KVMEM_PRESSURE_decode": len(re.findall(r"KVMEM_PRESSURE phase=decode", text)),
        "KVMEM_ACTIVE_KV_mtp": len(re.findall(r"KVMEM_ACTIVE_KV route=mtp", text)),
        "KVMEM_ACTKV_PROTECT": len(re.findall(r"KVMEM_ACTKV_PROTECT ", text)),
        "KVMEM_ACTKV_PIN_FALLBACK": len(re.findall(r"KVMEM_ACTKV_PIN_FALLBACK ", text)),
        "KVMEM_PRESSURE_cold_mandatory": len(re.findall(r"KVMEM_PRESSURE cold_mandatory=", text)),
    }
    samples = {
        "retrievals": re.findall(r"KVMEM_RETRIEVAL logical=\d+ query_tokens=\d+ cold=\d+", text),
        "pressures": re.findall(r"KVMEM_PRESSURE phase=\w+ logical=\d+ candidates=\d+ selected=\d+ graph=\d+", text),
        "protects": re.findall(r"KVMEM_ACTKV_PROTECT [^\r\n]+", text)[:10],
    }
    return {"counts": counts, "samples": samples}


def run_nsys_phase(host: str, port: int, tag: str, target_tokens: int, num_followups: int, include_pressure: bool) -> dict[str, Any]:
    rep_base = ROOT / "logs" / f"p1-nsys-{tag}"
    for ext in (".nsys-rep", ".sqlite"):
        rep_base.with_suffix(ext).unlink(missing_ok=True)
    log_path = ROOT / "logs" / f"p1-nsys-{tag}.log"
    proc, tok, load0 = launch_server(host, port, log_path, nsys_rep_base=rep_base)
    try:
        sess = run_long_profile_session(f"http://{host}:{port}", SETTINGS["model_id"], target_tokens,
                                        num_followups=num_followups, include_pressure_turn=include_pressure)
    finally:
        stop_server(host, port, tok, proc)
    rep_file = rep_base.with_suffix(".nsys-rep")
    sqlite_file = rep_base.with_suffix(".sqlite")
    subprocess.run([str(NSYS_EXE), "export", "--type=sqlite", "--force-overwrite=true", "-o", str(sqlite_file), str(rep_file)], check=True)
    labels = ["startup_warmup"] + [r["label"] for r in sess["requests"]]
    analysis_out = ROOT / "logs" / f"p1-nsys-{tag}-analysis.json"
    nsys_summary = analyze_nsys_p1.analyze_sqlite(sqlite_file, labels)
    analysis_out.write_text(json.dumps(nsys_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "session": sess,
        "nsys_summary": nsys_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="logs/p1-raw-profile.json")
    parser.add_argument("--reuse-diag-log", default="")
    parser.add_argument("--reuse-nsys-47k-sqlite", default="")
    args = parser.parse_args()

    host = SETTINGS["experimental_host"]
    port = int(SETTINGS["experimental_port"])
    model = SETTINGS["model_id"]
    base_url = f"http://{host}:{port}"

    report: dict[str, Any] = {
        "stage": "P0+P1",
        "status": "running",
        "timestamp": datetime.datetime.now().astimezone().isoformat(),
        "preset": "actkv-b16k",
        "port": port,
        "protected_port_untouched": int(SETTINGS["existing_service_port_do_not_touch"]),
        "gpu_pre": gpu_env_snapshot(),
    }

    # 1. Uninstrumented 1.8k + 47.3k (+ Pressure crossing)
    proc, tok, load0_47 = launch_server(host, port, ROOT / "logs" / "p1-uninst-47k.log")
    try:
        short_res = run_short_session(base_url, model)
        long_47_res = run_long_profile_session(base_url, model, 45000, num_followups=5, include_pressure_turn=True)
    finally:
        stop_server(host, port, tok, proc)

    # 2. Uninstrumented 88.5k (fresh server start for cold cache isolation)
    proc, tok, load0_88 = launch_server(host, port, ROOT / "logs" / "p1-uninst-88k.log")
    try:
        long_88_res = run_long_profile_session(base_url, model, 85000, num_followups=5, include_pressure_turn=False)
    finally:
        stop_server(host, port, tok, proc)

    # 3. Diagnostic --kvmem-verify-transfers on 47.3k (+ Pressure crossing)
    if args.reuse_diag_log:
        diag_parsed = parse_diag_log(ROOT / args.reuse_diag_log)
        diag_47_summary = {"reused_log": args.reuse_diag_log}
    else:
        diag_log = ROOT / "logs" / "p1-diag-47k-transfers.log"
        proc, tok, _ = launch_server(host, port, diag_log, extra_args=["--kvmem-verify-transfers"])
        try:
            diag_47_res = run_long_profile_session(base_url, model, 45000, num_followups=5, include_pressure_turn=True)
        finally:
            stop_server(host, port, tok, proc)
        diag_parsed = parse_diag_log(diag_log)
        diag_47_summary = {
            "recall": diag_47_res["recall"],
            "followup_ok": diag_47_res["followup_ok"],
            "requests": [{"label": r["label"], "decode_tps": r["decode_tps"], "ttft_s": r["ttft_s"], "completion_tokens": r["completion_tokens"]} for r in diag_47_res["requests"]],
        }

    # 4. Nsight Systems 47.3k (+ Pressure crossing)
    if args.reuse_nsys_47k_sqlite:
        labels_47 = ["startup_warmup", "cold_45000", "followup_1_cold_tools_diff", "followup_2", "followup_3", "followup_4", "followup_5", "pressure_crossing_gen", "post_pressure_followup"]
        nsys_47 = {
            "session": {"reused_sqlite": args.reuse_nsys_47k_sqlite},
            "nsys_summary": analyze_nsys_p1.analyze_sqlite(ROOT / args.reuse_nsys_47k_sqlite, labels_47),
        }
    else:
        nsys_47 = run_nsys_phase(host, port, "47k", 45000, num_followups=5, include_pressure=True)

    # 5. Nsight Systems 88.5k (Cold + Follow-ups)
    nsys_88 = run_nsys_phase(host, port, "88k", 85000, num_followups=3, include_pressure=False)

    report["gpu_post"] = gpu_env_snapshot()
    report["uninstrumented"] = {
        "load_init_47k": load0_47.get("capacity"),
        "short_1_8k": short_res,
        "long_47k": long_47_res,
        "long_88k": long_88_res,
    }
    report["diagnostic_transfers_47k"] = {
        "session_summary": diag_47_summary,
        "log_analysis": diag_parsed,
    }
    report["nsys_47k"] = nsys_47
    report["nsys_88k"] = nsys_88
    report["status"] = "pass"
    report["completed_timestamp"] = datetime.datetime.now().astimezone().isoformat()

    out_path = ROOT / args.out
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} -> status=pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
