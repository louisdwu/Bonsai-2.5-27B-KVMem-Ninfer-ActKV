"""Dedicated GPU regression tests for melis2023 §3.1 / §3.2 / §3.3 on 127.0.0.1:8081.

Tests:
  1. §3.1 Client abort mid-stream + prefix-diverged / tool-continuation fallback (zero 500/crash).
  2. §3.3 Multi-round tool errors (4 errors -> latest 2 mandatory) + repeated same-file reads
     with mixed path separators / tool-name casing (deduplicated) + mutations across >B+R.
  3. §3.2 Sequential multi-turn restore + prefill pressure escalation across >B+R.
"""
from __future__ import annotations

import datetime
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_suite  # noqa: E402
import run_g4_ab  # noqa: E402

SETTINGS = json.loads((ROOT / "local.settings.json").read_text(encoding="utf-8"))
PORTED_EXE = ROOT / "build" / "ninfer-sm75" / "portable" / "ninfer-serve.exe"


def run_abort_and_boundary_test(base_url: str, model: str) -> dict[str, Any]:
    """§3.1: Abort a streaming prefill mid-flight (3s TCP close), then probe overlapping & tool continuations."""
    import http.client
    from urllib.parse import urlparse

    filler = "\n".join(eval_suite.build_filler_block(i) for i in range(56))  # ~19k tokens (>B+R)
    abort_messages = [
        {"role": "system", "content": "Be concise and accurate."},
        {"role": "user", "content": "Inspect the telemetry shards and summarize."},
        {"role": "assistant", "content": "Reading shard A.",
         "tool_calls": [{"id": "ab_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"shard_a.log\"}"}}]},
        {"role": "tool", "tool_call_id": "ab_1", "content": f"KEY_ABORT_TEST = ZEBRA-101\n{filler}"},
        {"role": "user", "content": "Confirm KEY_ABORT_TEST concisely."},
    ]
    parsed = urlparse(base_url)
    body = json.dumps({
        "model": model, "messages": abort_messages, "temperature": 0.0,
        "max_tokens": 512, "stream": True,
    }).encode("utf-8")
    aborted_after_s = None
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=4.0)
    try:
        conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        try:
            resp = conn.getresponse()
            resp.read(64)
        except Exception:
            pass
    finally:
        aborted_after_s = round(time.perf_counter() - t0, 3)
        conn.close()

    time.sleep(2.0)
    health_after_abort = eval_suite.http_json(f"{base_url}/v1/load", timeout=60)

    # Immediately send a modified prefix + tool continuation without QueryReplay boundary match.
    cont_messages = [
        {"role": "system", "content": "Be concise and accurate."},
        {"role": "user", "content": "Inspect the telemetry shards and summarize."},
        {"role": "assistant", "content": "Reading shard A.",
         "tool_calls": [{"id": "ab_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"shard_a.log\"}"}}]},
        {"role": "tool", "tool_call_id": "ab_1", "content": f"KEY_ABORT_TEST = ZEBRA-101\n{filler}"},
        {"role": "user", "content": "Also note KEY_AFTER_ABORT = PUMA-909. Confirm KEY_AFTER_ABORT and KEY_ABORT_TEST concisely."},
    ]
    r1 = eval_suite.chat_request(base_url, model, cont_messages, max_tokens=2048, stream=True)
    # Also send an overlapping boundary tool-continuation (assistant tool_call + tool result, no new user msg)
    cont_messages.append({"role": "assistant", "content": r1["content"], "tool_calls": [
        {"id": "tc_abort_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"ops/check.txt\"}"}}
    ]})
    cont_messages.append({"role": "tool", "tool_call_id": "tc_abort_1", "content": "CHECK_TOKEN = LYNX-771"})
    r2 = eval_suite.chat_request(base_url, model, cont_messages, max_tokens=2048, stream=True)

    # Tool-continuation boundary test: request A has assistant tool_call at end (cached),
    # then request B restores past that assistant message and appends ONLY the tool result.
    tc_start = list(cont_messages)
    tc_start.append({"role": "assistant", "content": "Checking final status.", "tool_calls": [
        {"id": "tc_bound_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"ops/final.txt\"}"}}
    ]})
    r_pre = eval_suite.chat_request(base_url, model, tc_start, max_tokens=256, stream=True)
    tc_cont = list(tc_start)
    tc_cont.append({"role": "tool", "tool_call_id": "tc_bound_1", "content": "BOUNDARY_TOKEN = FALCON-314"})
    r3 = eval_suite.chat_request(base_url, model, tc_cont, max_tokens=2048, stream=True)
    tc_cont.append({"role": "assistant", "content": r3["content"]})
    tc_cont.append({"role": "user", "content": "Without calling any tools, state BOUNDARY_TOKEN concisely."})
    r3_confirm = eval_suite.chat_request(base_url, model, tc_cont, max_tokens=512, stream=True)

    ok = (
        bool(health_after_abort.get("loaded", True))
        and r1["finish_reason"] == "stop"
        and "PUMA-909" in r1["content"]
        and "ZEBRA-101" in r1["content"]
        and r2["finish_reason"] == "stop"
        and "LYNX-771" in r2["content"]
        and r3["finish_reason"] == "stop"
        and r3_confirm["finish_reason"] == "stop"
        and "FALCON-314" in r3_confirm["content"]
    )
    return {
        "status": "pass" if ok else "failed",
        "aborted_after_s": aborted_after_s,
        "server_loaded_after_abort": health_after_abort.get("loaded", True),
        "post_abort_r1_finish": r1["finish_reason"],
        "post_abort_r1_hits": [k for k in ("PUMA-909", "ZEBRA-101") if k in r1["content"]],
        "post_abort_tool_cont_finish": r2["finish_reason"],
        "post_abort_tool_cont_hit": "LYNX-771" in r2["content"],
        "post_cached_assistant_tool_cont_finish": r3["finish_reason"],
        "post_cached_assistant_tool_cont_hit": "FALCON-314" in r3_confirm["content"],
    }


def run_multi_error_and_dedup_test(base_url: str, model: str) -> dict[str, Any]:
    """§3.2/§3.3: Multi-turn progressive >B+R workflow with 4 tool errors, 4 same-file reads, and 3 mutations."""
    tools_schema = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read file.",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Edit file.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "patch": {"type": "string"}},
                    "required": ["path", "patch"],
                },
            },
        },
    ]
    shards = ["\n".join(eval_suite.build_filler_block(i + k * 25) for i in range(25)) for k in range(6)]
    conv: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a precise engineer. Always report the latest file state and latest errors accurately."},
        {"role": "user", "content": "Debug router.py and db.py across shards, resolve edit failures, and summarize final state."},
        # 1st read of router.py (Windows backslash) -> stale
        {"role": "assistant", "content": "Read router.py v1.",
         "tool_calls": [{"id": "r1", "type": "function", "function": {"name": "Read_File", "arguments": "{\"path\": \"src\\\\core\\\\router.py\"}"}}]},
        {"role": "tool", "tool_call_id": "r1", "content": "ROUTER_MODE = STALE_V1\n" + shards[0]},
        # Error 1 & Error 2 (older errors)
        {"role": "assistant", "content": "Edit 1.",
         "tool_calls": [{"id": "e1", "type": "function", "function": {"name": "edit_file", "arguments": "{\"path\": \"src/core/router.py\", \"patch\": \"v2\"}"}}]},
        {"role": "tool", "tool_call_id": "e1", "content": "{\"status\": \"error\", \"code\": \"ERR_OLD_SYNTAX_101\"}\n" + shards[1]},
        {"role": "assistant", "content": "Read router.py v2.",
         "tool_calls": [{"id": "r2", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"src/core/router.py\"}"}}]},
        {"role": "tool", "tool_call_id": "r2", "content": "ROUTER_MODE = STALE_V2\n" + shards[2]},
        {"role": "assistant", "content": "Edit 2.",
         "tool_calls": [{"id": "e2", "type": "function", "function": {"name": "edit_file", "arguments": "{\"path\": \"src/core/router.py\", \"patch\": \"v3\"}"}}]},
        {"role": "tool", "tool_call_id": "e2", "content": "Traceback: ERR_OLD_LOCK_202\n" + shards[3]},
        # 3rd read of router.py (mixed case + double backslash) -> stale
        {"role": "assistant", "content": "Read router.py v3.",
         "tool_calls": [{"id": "r3", "type": "function", "function": {"name": "READ_FILE", "arguments": "{\"path\": \"src\\\\core\\\\router.py\"}"}}]},
        {"role": "tool", "tool_call_id": "r3", "content": "ROUTER_MODE = STALE_V3\n" + shards[4]},
        # Error 3 & Error 4 (latest 2 errors -> mandatory!)
        {"role": "assistant", "content": "Edit 3.",
         "tool_calls": [{"id": "e3", "type": "function", "function": {"name": "edit_file", "arguments": "{\"path\": \"src/core/router.py\", \"patch\": \"v4\"}"}}]},
        {"role": "tool", "tool_call_id": "e3", "content": "{\"status\": \"error\", \"code\": \"ERR_RECENT_HASH_303\"}"},
        {"role": "assistant", "content": "Edit 4 on db.py.",
         "tool_calls": [{"id": "e4", "type": "function", "function": {"name": "edit_file", "arguments": "{\"path\": \"src/core/db.py\", \"patch\": \"pool=8\"}"}}]},
        {"role": "tool", "tool_call_id": "e4", "content": "fatal: ERR_RECENT_PERM_404"},
        # Separate read of db.py across shard 5
        {"role": "assistant", "content": "Read db.py.",
         "tool_calls": [{"id": "r_db", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"src/core/db.py\"}"}}]},
        {"role": "tool", "tool_call_id": "r_db", "content": "DB_POOL = QUARTZ-512\n" + shards[5]},
        # 4th (latest) read of router.py + 2 successful mutations
        {"role": "assistant", "content": "Read router.py latest.",
         "tool_calls": [{"id": "r4", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"src/core/router.py\"}"}}]},
        {"role": "tool", "tool_call_id": "r4", "content": "ROUTER_MODE = AUTHORITATIVE_V4_COBALT\n"},
        {"role": "assistant", "content": "Success edit router.py.",
         "tool_calls": [{"id": "e5", "type": "function", "function": {"name": "edit_file", "arguments": "{\"path\": \"src/core/router.py\", \"patch\": \"final\"}"}}]},
        {"role": "tool", "tool_call_id": "e5", "content": "OK updated src/core/router.py (TAG=MAPLE-8801)"},
        {"role": "user", "content": "State concisely: (1) latest ROUTER_MODE, (2) DB_POOL, (3) latest two error codes, (4) TAG from the successful edit."},
    ]
    r_turn1 = eval_suite.chat_request(base_url, model, conv, max_tokens=2048, stream=True)
    conv.append({"role": "assistant", "content": r_turn1["content"]})

    # Sequential turn with proper user turn + large shard (>B) to exercise multi-turn restore + PrefillPressure
    conv.append({"role": "user", "content": "Now inspect logs/late.log and merge it with our previous findings."})
    conv.append({"role": "assistant", "content": "Reading late telemetry shard.",
                 "tool_calls": [{"id": "r_late", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"logs/late.log\"}"}}]})
    extra_shard = "\n".join(eval_suite.build_filler_block(i + 500) for i in range(45))  # ~15k extra tokens
    conv.append({"role": "tool", "tool_call_id": "r_late", "content": f"LATE_BEACON = GRANITE-9920\n{extra_shard}"})
    conv.append({"role": "user", "content": "Without calling any tools (all files are already provided in the conversation), state concisely in plain text: (1) LATE_BEACON, (2) latest ROUTER_MODE, (3) TAG, (4) ERR_RECENT_PERM_404."})
    r_turn2 = eval_suite.chat_request(base_url, model, conv, max_tokens=2048, stream=True)

    exp1 = ["AUTHORITATIVE_V4_COBALT", "QUARTZ-512", "ERR_RECENT_HASH_303", "ERR_RECENT_PERM_404", "MAPLE-8801"]
    exp2 = ["GRANITE-9920", "AUTHORITATIVE_V4_COBALT", "MAPLE-8801", "ERR_RECENT_PERM_404"]
    hits1 = [k for k in exp1 if k in r_turn1["content"]]
    hits2 = [k for k in exp2 if k in r_turn2["content"]]
    stale_leaked = any(s in r_turn1["content"] for s in ("STALE_V1", "STALE_V2", "STALE_V3"))

    ok = (
        r_turn1["finish_reason"] == "stop"
        and r_turn2["finish_reason"] == "stop"
        and len(hits1) == len(exp1)
        and len(hits2) == len(exp2)
        and not stale_leaked
    )
    return {
        "status": "pass" if ok else "failed",
        "turn1_prompt_tokens": r_turn1["prometheus_delta"]["prompt_tokens"],
        "turn1_hits": hits1,
        "turn1_expected": exp1,
        "stale_leaked": stale_leaked,
        "turn1_decode_tps": r_turn1["prometheus_delta"]["decode_tps"],
        "turn2_prompt_tokens": r_turn2["prometheus_delta"]["prompt_tokens"],
        "turn2_hits": hits2,
        "turn2_expected": exp2,
        "turn2_ttft_s": r_turn2["ttft_s"],
        "turn2_decode_tps": r_turn2["prometheus_delta"]["decode_tps"],
        "turn2_content_preview": r_turn2["content"][:400],
    }


def main() -> int:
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

    log_path = ROOT / "logs" / "opt-melis-regressions.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    tok = secrets.token_hex(12)
    base_url = f"http://{host}:{port}"
    cmd = [
        str(PORTED_EXE), SETTINGS["model_path"],
        "--model-id", SETTINGS["model_id"], "--host", host, "--port", str(port),
        "--admin-token", tok,
        "--max-context", "131072", "--rope-yarn", "--kv-dtype", "rk4v4", "--gdn-state-fp16",
        "--kvmem", "--kvmem-actkv", "--kvmem-recall-strategy", "legacy", "--kvmem-query-scorer", "page-softmax",
        "--kvmem-budget", "16384", "--kvmem-gen-reserve", "1024", "--prefill-chunk", "512",
        "--kvmem-verify-transfers", "--spec", "mtp", "--draft-tokens", "3",
    ]
    report: dict[str, Any] = {"timestamp": datetime.datetime.now().astimezone().isoformat()}
    with log_path.open("wb") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(ROOT), env=env)
        try:
            run_g4_ab.wait_ready(base_url, proc, timeout_s=120)
            report["abort_and_boundary"] = run_abort_and_boundary_test(base_url, SETTINGS["model_id"])
            print(f"[abort_and_boundary] {report['abort_and_boundary']}", flush=True)
            report["multi_error_and_dedup"] = run_multi_error_and_dedup_test(base_url, SETTINGS["model_id"])
            print(f"[multi_error_and_dedup] {report['multi_error_and_dedup']}", flush=True)
        finally:
            run_g4_ab.shutdown_server(base_url, tok, proc)

    log_text = log_path.read_text(encoding="utf-8", errors="ignore")
    protect_lines = [l for l in log_text.splitlines() if "KVMEM_ACTKV_PROTECT" in l]
    pressure_lines = [l for l in log_text.splitlines() if "KVMEM_PRESSURE" in l]
    replay_skip_lines = [l for l in log_text.splitlines() if "KVMEM_QUERY_REPLAY_SKIPPED" in l]
    cold_mand_lines = [l for l in log_text.splitlines() if "cold_mandatory=" in l]
    report["log_telemetry"] = {
        "protect_count": len(protect_lines),
        "protect_samples": protect_lines[-4:],
        "pressure_count": len(pressure_lines),
        "replay_skipped_count": len(replay_skip_lines),
        "replay_skipped_samples": replay_skip_lines,
        "cold_mandatory_count": len(cold_mand_lines),
        "cold_mandatory_samples": cold_mand_lines,
    }
    overall_ok = (
        report["abort_and_boundary"]["status"] == "pass"
        and report["multi_error_and_dedup"]["status"] == "pass"
    )
    report["status"] = "pass" if overall_ok else "failed"
    out = ROOT / "results" / "opt-melis-regressions.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out} -> status={report['status']}", flush=True)
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
