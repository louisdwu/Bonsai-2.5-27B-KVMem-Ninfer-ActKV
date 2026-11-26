"""Post-optimization verification & A/B benchmark on 127.0.0.1:8081.

1. Verifies ActKV tool-anchor classification, read deduplication, error retention,
   and KVMEM_PRESSURE stability on a ~48k coding-agent tool workflow.
2. Runs 3-repeat A/B comparison on actkv-b16k across --draft-tokens 2, 3, and --adaptive-mtp.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import secrets
import sys
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_suite  # noqa: E402
import run_g4_ab  # noqa: E402

SETTINGS = json.loads((ROOT / "local.settings.json").read_text(encoding="utf-8"))
PORTED_EXE = ROOT / "build" / "ninfer-sm75" / "portable" / "ninfer-serve.exe"


def run_coding_agent_workload(base_url: str, model: str) -> dict[str, Any]:
    tools_schema = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file by path.",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Edit a file by path.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "patch": {"type": "string"}},
                    "required": ["path", "patch"],
                },
            },
        },
    ]
    # Build ~46k archive filler shards plus realistic repeated read -> edit error -> read -> edit success sequence.
    filler_shards = ["\n".join(eval_suite.build_filler_block(i + k * 28) for i in range(28)) for k in range(4)]
    conv: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a precise software engineer. Verify exact facts from tool outputs and logs."},
        {"role": "user", "content": "Inspect the auth service shards and config files, resolve the TTL issue, and answer final verification questions."},
        # Early duplicate read of auth_guard.py (stale TTL=300)
        {"role": "assistant", "content": "Reading auth_guard.py first.",
         "tool_calls": [{"id": "c_r1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"src\\\\auth_guard.py\"}"}}]},
        {"role": "tool", "tool_call_id": "c_r1", "content": "TOKEN_TTL = 300\nSIG_ALG = ED25519\n" + filler_shards[0]},
        # Failed edit on auth_guard.py
        {"role": "assistant", "content": "Attempting edit_file on auth_guard.py.",
         "tool_calls": [{"id": "c_e1", "type": "function", "function": {"name": "edit_file", "arguments": "{\"path\": \"src\\\\auth_guard.py\", \"patch\": \"TOKEN_TTL=900\"}"}}]},
        {"role": "tool", "tool_call_id": "c_e1", "content": "{\"status\": \"error\", \"reason\": \"ERR_LINE_42_CHECKSUM_MISMATCH: expected rev=r8 but got rev=r9\"}\n" + filler_shards[1]},
        # Additional background reads spanning >B+R
        {"role": "assistant", "content": "Checking telemetry_shard_2.",
         "tool_calls": [{"id": "c_r2", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"logs/telemetry_2.log\"}"}}]},
        {"role": "tool", "tool_call_id": "c_r2", "content": "TELEM_CODE = KESTREL-5521\n" + filler_shards[2]},
        {"role": "assistant", "content": "Checking telemetry_shard_3.",
         "tool_calls": [{"id": "c_r3", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"logs/telemetry_3.log\"}"}}]},
        {"role": "tool", "tool_call_id": "c_r3", "content": "VAULT_SHARD = ORIOLE-8814\n" + filler_shards[3]},
        # Latest deduplicated read of auth_guard.py (authoritative rev=r9, TOKEN_TTL=900) + successful mutation
        {"role": "assistant", "content": "Re-reading auth_guard.py at rev=r9.",
         "tool_calls": [{"id": "c_r4", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"src/auth_guard.py\"}"}}]},
        {"role": "tool", "tool_call_id": "c_r4", "content": "REV = r9\nTOKEN_TTL = 900\nSIG_ALG = ED25519\n"},
        {"role": "assistant", "content": "Applying updated patch to auth_guard.py.",
         "tool_calls": [{"id": "c_e2", "type": "function", "function": {"name": "edit_file", "arguments": "{\"path\": \"src/auth_guard.py\", \"patch\": \"ENABLE_STRICT_AUD=true\"}"}}]},
        {"role": "tool", "tool_call_id": "c_e2", "content": "OK: patched src/auth_guard.py (COMMIT_TAG=LARK-4402, ENABLE_STRICT_AUD=true)"},
        {"role": "user", "content": (
            "List cleanly: (1) why the first edit_file failed, (2) latest authoritative TOKEN_TTL and REV in auth_guard.py, "
            "(3) COMMIT_TAG from the successful edit, (4) TELEM_CODE and VAULT_SHARD."
        )},
    ]
    res = eval_suite.chat_request(base_url, model, conv, max_tokens=2048, stream=True, tools=tools_schema)
    expected = ["ERR_LINE_42_CHECKSUM_MISMATCH", "900", "r9", "LARK-4402", "KESTREL-5521", "ORIOLE-8814"]
    hits = [k for k in expected if k in res["content"]]
    conv.append({"role": "assistant", "content": res["content"]})

    # 8 follow-up turns verifying multi-turn persistence after tool synthesis
    turn_fails = 0
    dec_rates = []
    for t in range(1, 9):
        conv.append({"role": "user", "content": f"Follow-up {t}: confirm COMMIT_TAG and TELEM_CODE concisely."})
        r = eval_suite.chat_request(base_url, model, conv, max_tokens=1024, stream=True)
        ok = r["finish_reason"] == "stop" and ("LARK-4402" in r["content"]) and ("KESTREL-5521" in r["content"])
        if not ok:
            turn_fails += 1
        if r["prometheus_delta"].get("decode_tps"):
            dec_rates.append(r["prometheus_delta"]["decode_tps"])
        conv.append({"role": "assistant", "content": r["content"]})

    return {
        "status": "pass" if (len(hits) == len(expected) and turn_fails == 0) else "failed",
        "hits": hits,
        "expected": expected,
        "recall": len(hits) / len(expected),
        "cold_prompt_tokens": res["prometheus_delta"]["prompt_tokens"],
        "cold_ttft_s": res["ttft_s"],
        "cold_decode_tps": res["prometheus_delta"]["decode_tps"],
        "followup_failures": turn_fails,
        "followup_decode_tps": dec_rates,
        "content": res["content"],
    }


def main() -> int:
    host = SETTINGS["experimental_host"]
    port = int(SETTINGS["experimental_port"])
    if port == int(SETTINGS["existing_service_port_do_not_touch"]):
        raise RuntimeError("Refusing protected port 8080")

    tmp_dir = ROOT / "cache" / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TEMP"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)

    common_base = [
        "--max-context", "131072", "--rope-yarn", "--kv-dtype", "rk4v4", "--gdn-state-fp16",
        "--kvmem", "--kvmem-actkv", "--kvmem-recall-strategy", "legacy", "--kvmem-query-scorer", "page-softmax",
        "--kvmem-gen-reserve", "1024", "--prefill-chunk", "512",
    ]
    budget_tiers = [16384, 16384, 12288]

    report: dict[str, Any] = {
        "timestamp": datetime.datetime.now().astimezone().isoformat(),
        "coding_agent_tool_stress": None,
        "mtp_draft_ab": {},
    }

    def launch_and_run(tag: str, log_path: Path, extra_args: list[str], fn: Any) -> tuple[int, Any]:
        last_exc: Exception | None = None
        for attempt, b in enumerate(budget_tiers, start=1):
            if run_g4_ab.port_open(host, port):
                raise RuntimeError(f"Port {host}:{port} already in use")
            tok = secrets.token_hex(12)
            cmd = [
                str(PORTED_EXE), SETTINGS["model_path"],
                "--model-id", SETTINGS["model_id"], "--host", host, "--port", str(port),
                "--admin-token", tok, *common_base, "--kvmem-budget", str(b), *extra_args,
            ]
            with log_path.open("wb") as lf:
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(ROOT), env=env)
                try:
                    run_g4_ab.wait_ready(base_url, proc, timeout_s=120)
                    res = fn()
                    return b, res
                except Exception as exc:
                    last_exc = exc
                    print(f"[{tag} attempt={attempt} B={b}] failed: {exc}", flush=True)
                finally:
                    run_g4_ab.shutdown_server(base_url, tok, proc)
        raise RuntimeError(f"All attempts failed for {tag}: {last_exc}")

    # 1. Coding-agent workload with --kvmem-verify-transfers to capture anchor/pressure telemetry
    import subprocess
    base_url = f"http://{host}:{port}"
    used_b, agent_res = launch_and_run(
        "coding-agent",
        ROOT / "logs" / "opt-coding-agent.log",
        ["--kvmem-verify-transfers", "--spec", "mtp", "--draft-tokens", "3"],
        lambda: run_coding_agent_workload(base_url, SETTINGS["model_id"]),
    )
    agent_res["booted_budget"] = used_b
    report["coding_agent_tool_stress"] = agent_res
    print(f"[coding-agent B={used_b}] status={agent_res['status']} recall={agent_res['recall']} tok={agent_res['cold_prompt_tokens']} fails={agent_res['followup_failures']}", flush=True)

    # 2. 3-repeat MTP draft comparison on actkv
    draft_arms = [
        ("actkv-d2", ["--spec", "mtp", "--draft-tokens", "2"]),
        ("actkv-d3", ["--spec", "mtp", "--draft-tokens", "3"]),
        ("actkv-d3-adaptive", ["--spec", "mtp", "--draft-tokens", "3", "--adaptive-mtp"]),
    ]
    for arm_name, arm_args in draft_arms:
        runs = []
        for rep in range(1, 4):
            b_used, pair = launch_and_run(
                f"{arm_name}-rep{rep}",
                ROOT / "logs" / f"opt-{arm_name}-rep{rep}.log",
                arm_args,
                lambda: (
                    run_g4_ab.run_short_workload(base_url, SETTINGS["model_id"], turns=5),
                    run_g4_ab.run_long_workload(base_url, SETTINGS["model_id"], target_tokens=45000, turns=5),
                ),
            )
            short_res, long_res = pair
            runs.append({"rep": rep, "booted_budget": b_used, "short": short_res, "long": long_res})
            print(f"[{arm_name} rep={rep} B={b_used}] short_dec={short_res['followup_median_decode_tps']} long={long_res.get('status')} long_dec={long_res.get('followup_median_decode_tps')} acc={long_res.get('followup_median_mtp_accept')}", flush=True)
        report["mtp_draft_ab"][arm_name] = {
            "short_decode_tps": run_g4_ab.summarize_metric([r["short"]["followup_median_decode_tps"] for r in runs]),
            "short_mtp_accept": run_g4_ab.summarize_metric([r["short"]["followup_median_mtp_accept"] for r in runs]),
            "long_pass_count": sum(1 for r in runs if r["long"].get("status") == "pass"),
            "long_recall": run_g4_ab.summarize_metric([r["long"].get("recall") for r in runs]),
            "long_cold_ttft_s": run_g4_ab.summarize_metric([r["long"].get("cold_ttft_s") for r in runs]),
            "long_followup_ttft_s": run_g4_ab.summarize_metric([r["long"].get("followup_median_ttft_s") for r in runs]),
            "long_decode_tps": run_g4_ab.summarize_metric([r["long"].get("followup_median_decode_tps") for r in runs]),
            "long_mtp_accept": run_g4_ab.summarize_metric([r["long"].get("followup_median_mtp_accept") for r in runs]),
            "runs": runs,
        }

    out = ROOT / "results" / "opt-validation-and-mtp-ab.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
