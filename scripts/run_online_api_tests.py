"""Online-API readiness tests for Bonsai 2.5 27B on 127.0.0.1:8081.

Tests real client-facing behaviors observed in production logs:
  1. pin-fallback: 22k-25k 2-message auto-compact prompt (with PIN_FALLBACK)
     comparing default (query_max_tokens=0) vs --kvmem-query-max-tokens 512 --kvmem-query-replay-max-tokens 2048,
     plus 88.5k multi-needle verification with bounded query.
  2. cache-multi: Interleaved tools-16 main session + tools-4/tools-5 helper calls
     checking prefix-cache retention and <60s cold prefill safe token ceiling.
  3. concurrency-errors: Simultaneous main+helper queueing, HTTP 499 mid-prefill abort recovery,
     and clean HTTP 4xx on >128k / vision_disabled / empty messages without server exit.
  4. agent-long: Multi-turn tools-16 + thinking workflow with task-2 / task-3 topic switches.
"""
from __future__ import annotations

import argparse
import concurrent.futures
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
import run_g4_ab  # noqa: E402

SETTINGS = json.loads((ROOT / "local.settings.json").read_text(encoding="utf-8"))
PORTED_EXE = ROOT / "build" / "ninfer-sm75" / "portable" / "ninfer-serve.exe"

BASE_ACTKV_B16K = [
    "--max-context", "131072", "--rope-yarn", "--kv-dtype", "rk4v4", "--gdn-state-fp16",
    "--kvmem", "--kvmem-actkv", "--kvmem-recall-strategy", "legacy", "--kvmem-query-scorer", "page-softmax",
    "--kvmem-budget", "16384", "--kvmem-gen-reserve", "1024", "--prefill-chunk", "512",
    "--spec", "mtp", "--draft-tokens", "3", "--adaptive-mtp",
]


def build_compact_prompt(approx_tokens: int = 22000) -> tuple[list[dict[str, Any]], list[str]]:
    # ~330 tokens per filler block -> ~66 blocks ~ 22k tokens
    total_blocks = max(40, approx_tokens // 330)
    needles = [
        (int(total_blocks * 0.10), "COMPACT_ALPHA", "ZIRCON-3141"),
        (int(total_blocks * 0.50), "COMPACT_BETA", "COBALT-8827"),
        (int(total_blocks * 0.90), "COMPACT_GAMMA", "QUARTZ-5590"),
    ]
    needle_map = {idx: f"\n[SUMMARY_ANCHOR] {k} = {v}\n" for idx, k, v in needles}
    parts = ["<compacted_session_summary>\n"]
    for i in range(total_blocks):
        parts.append(eval_suite.build_filler_block(i))
        if i in needle_map:
            parts.append(needle_map[i])
    parts.append("\n</compacted_session_summary>\n")
    parts.append(
        "From the compacted summary above, list concisely: "
        "(1) COMPACT_ALPHA, (2) COMPACT_BETA, (3) COMPACT_GAMMA."
    )
    conv = [
        {"role": "system", "content": "You are a precise assistant. Answer strictly from the provided summary."},
        {"role": "user", "content": "\n".join(parts)},
    ]
    return conv, [v for _, _, v in needles]


def make_tools(count: int) -> list[dict[str, Any]]:
    base = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from disk by path.",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Edit a file on disk.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "patch": {"type": "string"}},
                    "required": ["path", "patch"],
                },
            },
        },
    ]
    out = list(base)
    for idx in range(len(base), count):
        out.append({
            "type": "function",
            "function": {
                "name": f"aux_tool_{idx:02d}",
                "description": f"Auxiliary workspace helper #{idx} for inspection and verification.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target": {"type": "string"},
                        "mode": {"type": "string"},
                    },
                    "required": ["target"],
                },
            },
        })
    return out[:count]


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
        "--admin-token", tok, *BASE_ACTKV_B16K, *extra_args,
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


def run_pin_fallback_part(model: str) -> dict[str, Any]:
    conv_22k, expected = build_compact_prompt(approx_tokens=22000)

    def test_arm(url: str, _li: Any, run_85k: bool) -> dict[str, Any]:
        r0 = eval_suite.chat_request(url, model, list(conv_22k), max_tokens=512, stream=True)
        hits0 = [x for x in expected if x in r0["content"]]

        # Multi-turn extension past 35k after PIN_FALLBACK
        conv = list(conv_22k) + [{"role": "assistant", "content": r0["content"]}]
        followup_ok = 0
        followup_details = []
        extra_filler = "\n".join(eval_suite.build_filler_block(1000 + i) for i in range(12))
        for t in range(1, 5):
            if t == 1:
                q = f"Store note EXTRA_NOTE=AMETHYST-9012:\n{extra_filler}\nConfirm COMPACT_ALPHA and COMPACT_BETA."
                must = ["ZIRCON-3141", "COBALT-8827"]
            else:
                q = f"Turn {t}: repeat COMPACT_GAMMA and EXTRA_NOTE concisely."
                must = ["QUARTZ-5590", "AMETHYST-9012"]
            conv.append({"role": "user", "content": q})
            rt = eval_suite.chat_request(url, model, conv, max_tokens=512, stream=True)
            ok = rt["finish_reason"] == "stop" and all(m in rt["content"] for m in must)
            if ok:
                followup_ok += 1
            followup_details.append({
                "turn": t, "ok": ok, "ttft_s": rt["ttft_s"],
                "prompt_tokens": rt["usage"].get("prompt_tokens"),
                "decode_tps": rt["prometheus_delta"].get("decode_tps"),
                "reused_prompt_tokens": rt["prometheus_delta"].get("reused_prompt_tokens"),
            })
            conv.append({"role": "assistant", "content": rt["content"]})

        res: dict[str, Any] = {
            "compact_22k": {
                "prompt_tokens": r0["usage"].get("prompt_tokens") or r0["prometheus_delta"].get("prompt_tokens"),
                "ttft_s": r0["ttft_s"],
                "elapsed_s": r0["elapsed_s"],
                "prefill_tps": r0["prometheus_delta"].get("prefill_tps"),
                "decode_tps": r0["prometheus_delta"].get("decode_tps"),
                "recall": len(hits0) / len(expected),
                "hits": hits0,
                "finish_reason": r0["finish_reason"],
            },
            "followup_after_fallback": {
                "passed": f"{followup_ok}/4",
                "details": followup_details,
            },
        }
        if run_85k:
            res["verify_85k_bounded_query"] = run_g4_ab.run_long_workload(url, model, target_tokens=85000, turns=5)
        return res

    out: dict[str, Any] = {}
    out["default_unbounded_query"] = boot_and_run(
        "pinfb-unbounded",
        ROOT / "logs" / "online-pinfb-unbounded.log",
        [],
        lambda u, li: test_arm(u, li, run_85k=False),
    )
    out["bounded_query_512_replay_2048"] = boot_and_run(
        "pinfb-bounded-512",
        ROOT / "logs" / "online-pinfb-bounded512.log",
        ["--kvmem-query-max-tokens", "512", "--kvmem-query-replay-max-tokens", "2048"],
        lambda u, li: test_arm(u, li, run_85k=True),
    )
    return out


def run_cache_multi_part(model: str) -> dict[str, Any]:
    tools16 = make_tools(16)
    tools5 = make_tools(5)
    tools4 = make_tools(4)

    def test_cache(url: str, _li: Any) -> dict[str, Any]:
        shards = ["\n".join(eval_suite.build_filler_block(2000 + k * 25 + i) for i in range(25)) for k in range(3)]
        main_conv: list[dict[str, Any]] = [
            {"role": "system", "content": "You are a precise coding assistant."},
            {"role": "user", "content": "Inspect project_state.cfg and confirm MAIN_TOKEN."},
            {"role": "assistant", "content": "Reading project_state.cfg.",
             "tool_calls": [{"id": "m1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"project_state.cfg\"}"}}]},
            {"role": "tool", "tool_call_id": "m1", "content": "MAIN_TOKEN=BERYL-7741\n" + shards[0] + "\n" + shards[1]},
            {"role": "user", "content": "Confirm MAIN_TOKEN concisely."},
        ]
        r_main1 = eval_suite.chat_request(url, model, main_conv, max_tokens=256, stream=True, tools=tools16)
        main_conv.append({"role": "assistant", "content": r_main1["content"]})

        # Interleave helper calls with different tool schemas (tools=4 and tools=5)
        r_h4 = eval_suite.chat_request(
            url, model,
            [{"role": "system", "content": "Short helper."}, {"role": "user", "content": "Reply OK-H4."}],
            max_tokens=64, stream=True, tools=tools4,
        )
        r_h5 = eval_suite.chat_request(
            url, model,
            [{"role": "system", "content": "Subagent helper."}, {"role": "user", "content": f"Summarize:\n{shards[2]}"}],
            max_tokens=128, stream=True, tools=tools5,
        )

        # Resume main tools-16 conversation and check prefix-cache retention!
        main_conv.append({"role": "user", "content": "Repeat MAIN_TOKEN one more time."})
        r_main2 = eval_suite.chat_request(url, model, main_conv, max_tokens=128, stream=True, tools=tools16)

        # Measure TRUE cold prefill scaling around the 60s timeout boundary (disjoint prefixes)
        cold_probes = {}
        for label, offset, n_blocks in [("cold_35k", 4000, 105), ("cold_48k", 9000, 145)]:
            text = "\n".join(eval_suite.build_filler_block(offset + i) for i in range(n_blocks))
            rc = eval_suite.chat_request(
                url, model,
                [{"role": "system", "content": "Be concise."}, {"role": "user", "content": f"Anchor PROBE=ONYX-1199\n{text}\nRepeat PROBE."}],
                max_tokens=512, stream=True, tools=tools5,
            )
            cold_probes[label] = {
                "prompt_tokens": rc["usage"].get("prompt_tokens") or rc["prometheus_delta"].get("prompt_tokens"),
                "ttft_s": rc["ttft_s"],
                "elapsed_s": rc["elapsed_s"],
                "prefill_tps": rc["prometheus_delta"].get("prefill_tps"),
                "reused_prompt_tokens": rc["prometheus_delta"].get("reused_prompt_tokens"),
                "finish_reason": rc["finish_reason"],
                "ok_under_60s": (rc["ttft_s"] or 999) < 60.0 and "ONYX-1199" in rc["content"] and rc["finish_reason"] == "stop",
            }

        p2 = r_main2["usage"].get("prompt_tokens") or r_main2["prometheus_delta"].get("prompt_tokens") or 1
        reused2 = r_main2["prometheus_delta"].get("reused_prompt_tokens") or 0
        return {
            "main_initial": {
                "prompt_tokens": r_main1["usage"].get("prompt_tokens"),
                "ttft_s": r_main1["ttft_s"],
                "ok": "BERYL-7741" in r_main1["content"],
            },
            "helper_tools4_ttft_s": r_h4["ttft_s"],
            "helper_tools5_prompt": r_h5["usage"].get("prompt_tokens"),
            "helper_tools5_ttft_s": r_h5["ttft_s"],
            "main_resumed_after_helpers": {
                "prompt_tokens": p2,
                "reused_prompt_tokens": reused2,
                "reuse_ratio": round(reused2 / p2, 4) if p2 else 0.0,
                "ttft_s": r_main2["ttft_s"],
                "decode_tps": r_main2["prometheus_delta"].get("decode_tps"),
                "ok": "BERYL-7741" in r_main2["content"],
            },
            "cold_prefill_60s_probes": cold_probes,
        }

    return boot_and_run(
        "cache-multi-bounded512",
        ROOT / "logs" / "online-cache-multi.log",
        ["--kvmem-query-max-tokens", "512", "--kvmem-query-replay-max-tokens", "2048"],
        test_cache,
    )


def raw_post_status(url: str, payload: dict[str, Any], timeout: float = 30.0) -> tuple[int, str]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def run_concurrency_errors_part(model: str) -> dict[str, Any]:
    tools16 = make_tools(16)
    tools4 = make_tools(4)

    def test_ce(url: str, _li: Any) -> dict[str, Any]:
        # 1. Concurrent requests (12k main + 1.7k helper 0.3s later)
        blocks_12k = "\n".join(eval_suite.build_filler_block(5000 + i) for i in range(36))
        c_main = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": f"Anchor CONC=TOPAZ-3030\n{blocks_12k}\nConfirm CONC."},
        ]
        c_help = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Reply exactly HELP-OK."},
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(eval_suite.chat_request, url, model, c_main, 512, True, tools16)
            time.sleep(0.3)
            f2 = pool.submit(eval_suite.chat_request, url, model, c_help, 256, True, tools4)
            r1 = f1.result()
            r2 = f2.result()

        # 2. HTTP 499 mid-prefill abort on ~32k prompt, followed by immediate valid request
        blocks_32k = "\n".join(eval_suite.build_filler_block(6000 + i) for i in range(95))
        abort_payload = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": f"Summarize:\n{blocks_32k}"}],
            "temperature": 0.0,
            "max_tokens": 256,
            "stream": True,
        }).encode("utf-8")
        host, port = url.replace("http://", "").split(":")
        sock = socket.create_connection((host, int(port)), timeout=10)
        sock.sendall(
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: {host}:{port}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(abort_payload)}\r\nConnection: close\r\n\r\n".encode("ascii")
            + abort_payload
        )
        time.sleep(2.5)
        sock.close()
        time.sleep(1.0)
        r_post_abort = eval_suite.chat_request(
            url, model,
            [{"role": "user", "content": "Reply with exactly RECOVERED-499."}],
            max_tokens=64, stream=True,
        )

        # 3. Error boundary tests: >128k context, image_url without --vision, empty messages
        huge_text = ("word " * 140000)
        code_over, body_over = raw_post_status(
            f"{url}/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": huge_text}], "max_tokens": 32},
            timeout=60.0,
        )
        code_img, body_img = raw_post_status(
            f"{url}/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
            ]}], "max_tokens": 32},
        )
        code_empty, body_empty = raw_post_status(
            f"{url}/v1/chat/completions",
            {"model": model, "messages": [], "max_tokens": 32},
        )
        r_alive = eval_suite.chat_request(
            url, model,
            [{"role": "user", "content": "Confirm server alive with ALIVE-OK."}],
            max_tokens=256, stream=False,
        )

        return {
            "concurrent_queue": {
                "main_ok": "TOPAZ-3030" in r1["content"] and r1["finish_reason"] == "stop",
                "main_elapsed_s": r1["elapsed_s"],
                "helper_ok": "HELP-OK" in r2["content"] and r2["finish_reason"] == "stop",
                "helper_elapsed_s": r2["elapsed_s"],
            },
            "abort_499_recovery": {
                "ok": "RECOVERED-499" in r_post_abort["content"] and r_post_abort["finish_reason"] == "stop",
                "ttft_s": r_post_abort["ttft_s"],
            },
            "error_boundaries": {
                "over_128k": {"status": code_over, "body_head": body_over[:220]},
                "vision_disabled": {"status": code_img, "body_head": body_img[:220]},
                "empty_messages": {"status": code_empty, "body_head": body_empty[:220]},
                "server_alive_after_errors": "ALIVE-OK" in r_alive["content"] and r_alive["finish_reason"] == "stop",
            },
        }

    return boot_and_run(
        "concurrency-errors",
        ROOT / "logs" / "online-concurrency-errors.log",
        ["--kvmem-query-max-tokens", "512", "--kvmem-query-replay-max-tokens", "2048"],
        test_ce,
    )


def run_agent_long_part(model: str) -> dict[str, Any]:
    tools16 = make_tools(16)

    def test_agent(url: str, _li: Any) -> dict[str, Any]:
        shards = ["\n".join(eval_suite.build_filler_block(7000 + k * 42 + i) for i in range(42)) for k in range(4)]
        conv: list[dict[str, Any]] = [
            {"role": "system", "content": "You are a precise software engineer. Cite exact values from files and tool outputs."},
            {"role": "user", "content": "Task 1: Inspect service_a.py and service_b.py, then answer Task 1 questions."},
            {"role": "assistant", "content": "Reading service_a.py.",
             "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"src/service_a.py\"}"}}]},
            {"role": "tool", "tool_call_id": "t1", "content": "SERVICE_A_SECRET=OPAL-4041\n" + shards[0] + "\n" + shards[1]},
            {"role": "assistant", "content": "Reading service_b.py.",
             "tool_calls": [{"id": "t2", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"src/service_b.py\"}"}}]},
            {"role": "tool", "tool_call_id": "t2", "content": "SERVICE_B_PORT=9443\n" + shards[2]},
            {"role": "user", "content": "State SERVICE_A_SECRET and SERVICE_B_PORT concisely."},
        ]
        r1 = eval_suite.chat_request(url, model, conv, max_tokens=512, stream=True, tools=tools16)
        conv.append({"role": "assistant", "content": r1["content"]})

        # Task 2 (completely new unrelated user task in the same session, adding ~14k more tokens)
        conv.append({"role": "user", "content": (
            f"New Task 2 (unrelated to Task 1): Inspect billing_ledger.csv below and record BILLING_KEY.\n"
            f"BILLING_KEY=GARNET-6120\n{shards[3]}\nConfirm BILLING_KEY."
        )})
        r2 = eval_suite.chat_request(url, model, conv, max_tokens=512, stream=True, tools=tools16)
        conv.append({"role": "assistant", "content": r2["content"]})

        # Task 3 + cross-task recall across Task 1 and Task 2 (~70k+ tokens)
        conv.append({"role": "user", "content": (
            "New Task 3: Confirm ALL three keys from earlier in this conversation in one line: "
            "SERVICE_A_SECRET, SERVICE_B_PORT, and BILLING_KEY."
        )})
        r3 = eval_suite.chat_request(url, model, conv, max_tokens=512, stream=True, tools=tools16)
        expected = ["OPAL-4041", "9443", "GARNET-6120"]
        hits3 = [x for x in expected if x in r3["content"]]

        return {
            "task1": {
                "prompt_tokens": r1["usage"].get("prompt_tokens"),
                "ttft_s": r1["ttft_s"],
                "decode_tps": r1["prometheus_delta"].get("decode_tps"),
                "ok": "OPAL-4041" in r1["content"] and "9443" in r1["content"],
            },
            "task2": {
                "prompt_tokens": r2["usage"].get("prompt_tokens"),
                "ttft_s": r2["ttft_s"],
                "decode_tps": r2["prometheus_delta"].get("decode_tps"),
                "ok": "GARNET-6120" in r2["content"],
            },
            "task3_cross_task_recall": {
                "prompt_tokens": r3["usage"].get("prompt_tokens"),
                "ttft_s": r3["ttft_s"],
                "decode_tps": r3["prometheus_delta"].get("decode_tps"),
                "mtp_accept_rate": r3["prometheus_delta"].get("mtp_accept_rate"),
                "hits": hits3,
                "recall": len(hits3) / len(expected),
                "ok": len(hits3) == len(expected) and r3["finish_reason"] == "stop",
            },
        }

    return boot_and_run(
        "agent-long-task-switch",
        ROOT / "logs" / "online-agent-long.log",
        ["--kvmem-query-max-tokens", "512", "--kvmem-query-replay-max-tokens", "2048"],
        test_agent,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["pin-fallback", "cache-multi", "concurrency-errors", "agent-long", "all"], default="all")
    args = parser.parse_args()

    out_path = ROOT / "results" / "online-api-tests.json"
    report: dict[str, Any] = {}
    if out_path.exists():
        try:
            report = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            report = {}
    report["timestamp"] = datetime.datetime.now().astimezone().isoformat()

    model = SETTINGS["model_id"]
    if args.part in ("pin-fallback", "all"):
        report["pin_fallback"] = run_pin_fallback_part(model)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.part in ("cache-multi", "all"):
        report["cache_multi"] = run_cache_multi_part(model)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.part in ("concurrency-errors", "all"):
        report["concurrency_errors"] = run_concurrency_errors_part(model)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.part in ("agent-long", "all"):
        report["agent_long"] = run_agent_long_part(model)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
