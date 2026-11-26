"""Reproducible G2/G3/G4 evaluation harness for Bonsai 2.5 27B on 127.0.0.1:8081.

Measures TTFT, prefill tok/s, decode tok/s, MTP draft/accept rate, prefix cache reuse,
multi-needle / cross-file / contradiction recall, agent tool-loop recall, and 30-turn stability.
Never touches port 8080 or the protected original project.
"""
from __future__ import annotations

import argparse
import datetime
import json
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 600) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_text(url: str, timeout: int = 30) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return out


def gpu_vram_mib() -> dict[str, int]:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}
    vals = [int(x.strip()) for x in proc.stdout.strip().splitlines()[0].split(",")]
    return {"total_mib": vals[0], "used_mib": vals[1], "free_mib": vals[2]}


def chat_request(base_url: str, model: str, messages: list[dict[str, Any]],
                 max_tokens: int = 2048, stream: bool = False,
                 tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    before_metrics = parse_prometheus_metrics(http_text(f"{base_url}/metrics"))
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if tools:
        payload["tools"] = tools

    t0 = time.perf_counter()
    first_token_at: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    finish_reason = None
    usage: dict[str, Any] = {}
    kvmem_info: dict[str, Any] = {}

    if not stream:
        resp = http_json(f"{base_url}/v1/chat/completions", payload)
        t1 = time.perf_counter()
        choice = resp["choices"][0]
        msg = choice.get("message", {})
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        tool_calls = msg.get("tool_calls") or []
        finish_reason = choice.get("finish_reason")
        usage = resp.get("usage") or {}
        kvmem_info = resp.get("kvmem") or {}
        timings = resp.get("timings") or {}
    else:
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        timings = {}
        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                body = line[6:]
                if body == "[DONE]":
                    break
                chunk = json.loads(body)
                if chunk.get("error"):
                    raise RuntimeError(f"SSE error from server: {chunk['error']}")
                if chunk.get("usage"):
                    usage = chunk["usage"]
                if chunk.get("timings"):
                    timings = chunk["timings"]
                if chunk.get("kvmem"):
                    kvmem_info = chunk["kvmem"]
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                    if delta.get("content"):
                        content_parts.append(delta["content"])
                    if delta.get("reasoning_content"):
                        reasoning_parts.append(delta["reasoning_content"])
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
        t1 = time.perf_counter()
        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)

    after_metrics = parse_prometheus_metrics(http_text(f"{base_url}/metrics"))
    draft_delta = after_metrics.get("ninfer:draft_tokens_total", 0.0) - before_metrics.get("ninfer:draft_tokens_total", 0.0)
    accept_delta = after_metrics.get("ninfer:draft_accepted_tokens_total", 0.0) - before_metrics.get("ninfer:draft_accepted_tokens_total", 0.0)
    reused_delta = after_metrics.get("ninfer:reused_prompt_tokens_total", 0.0) - before_metrics.get("ninfer:reused_prompt_tokens_total", 0.0)
    prompt_sec = after_metrics.get("llamacpp:prompt_seconds_total", 0.0) - before_metrics.get("llamacpp:prompt_seconds_total", 0.0)
    prompt_tok = after_metrics.get("llamacpp:prompt_tokens_total", 0.0) - before_metrics.get("llamacpp:prompt_tokens_total", 0.0)
    pred_sec = after_metrics.get("llamacpp:tokens_predicted_seconds_total", 0.0) - before_metrics.get("llamacpp:tokens_predicted_seconds_total", 0.0)
    pred_tok = after_metrics.get("llamacpp:tokens_predicted_total", 0.0) - before_metrics.get("llamacpp:tokens_predicted_total", 0.0)

    return {
        "elapsed_s": round(t1 - t0, 4),
        "ttft_s": round(first_token_at - t0, 4) if first_token_at is not None else None,
        "finish_reason": finish_reason,
        "content": content,
        "reasoning_len": len(reasoning),
        "tool_calls": tool_calls,
        "usage": usage,
        "timings": timings,
        "kvmem": kvmem_info,
        "prometheus_delta": {
            "prompt_tokens": prompt_tok,
            "prompt_seconds": round(prompt_sec, 4),
            "prefill_tps": round(prompt_tok / prompt_sec, 2) if prompt_sec > 0 else None,
            "predicted_tokens": pred_tok,
            "predicted_seconds": round(pred_sec, 4),
            "decode_tps": round(pred_tok / pred_sec, 2) if pred_sec > 0 else None,
            "reused_prompt_tokens": reused_delta,
            "draft_tokens": draft_delta,
            "draft_accepted_tokens": accept_delta,
            "mtp_accept_rate": round(accept_delta / draft_delta, 4) if draft_delta > 0 else None,
        },
        "vram": gpu_vram_mib(),
    }


def build_filler_block(block_id: int, approx_words: int = 180) -> str:
    base = (
        f"[ARCHIVE_LOG_{block_id:04d}] Subsystem telemetry nominal; thermal headroom verified, "
        f"checksum window {block_id * 17 % 997:03d} rotated across storage shards without parity drift. "
    )
    reps = max(1, approx_words // 18)
    return (base * reps).strip()


def run_g2_smoke(base_url: str, model: str) -> dict[str, Any]:
    models = http_json(f"{base_url}/v1/models")
    props = http_json(f"{base_url}/props")
    load = http_json(f"{base_url}/v1/load")
    short_nonstream = chat_request(
        base_url, model,
        [{"role": "user", "content": "Reply with exactly the token PONG-G2 and one short sentence."}],
        max_tokens=2048, stream=False,
    )
    short_stream = chat_request(
        base_url, model,
        [{"role": "user", "content": "Compute 17 * 23 and give the final integer clearly."}],
        max_tokens=2048, stream=True,
    )
    passed = (
        "PONG-G2" in short_nonstream["content"]
        and short_nonstream["finish_reason"] == "stop"
        and "391" in short_stream["content"]
        and short_stream["finish_reason"] == "stop"
    )
    return {
        "status": "pass" if passed else "failed",
        "models": models,
        "props": props,
        "load": load,
        "short_nonstream": short_nonstream,
        "short_stream": short_stream,
    }


def run_g3_quality_and_stability(base_url: str, model: str, target_tokens_approx: int = 45000,
                                 stability_turns: int = 30) -> dict[str, Any]:
    # Build 5 archive shards containing needles across 5%-85% depth + contradiction override.
    needles = [
        ("alpha_module.py", "ALPHA_KEY", "CEDAR-4109", 0.05),
        ("beta_config.toml", "BETA_PORT", "PORT-8842", 0.25),
        ("gamma_schema.sql", "GAMMA_SHARD", "SHARD-907B", 0.50),
        ("delta_ops.md", "DELTA_POLICY", "ROTATE-OLD-1122", 0.65),
        ("delta_ops_override.md", "DELTA_POLICY", "ROTATE-NEW-7755", 0.85),
    ]
    # ~350 tokens per block; calibrate total_blocks (~130 blocks ~ 45k tokens)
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
        chunks.append(build_filler_block(i))
        if i in slots:
            chunks.append(slots[i])

    # Partition corpus into 5 observation shards delivered via tool/user turns so
    # Turn 1 stays a compact instruction (compatible with ActKV full task retention)
    # while total conversation history (~45k tokens) still exceeds B+R and triggers KVMem eviction.
    num_shards = 5
    shard_size = max(1, (len(chunks) + num_shards - 1) // num_shards)
    shards = ["\n".join(chunks[i * shard_size:(i + 1) * shard_size]) for i in range(num_shards)]

    system_msg = (
        "You are a precise code/document auditor. Always verify facts strictly from the provided archive shards. "
        "When a later file overrides an earlier setting, report ONLY the authoritative current value and cite filenames."
    )
    tools_schema = [{
        "type": "function",
        "function": {
            "name": "read_shard",
            "description": "Read a numbered archive shard or config file.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    }]

    load_before = http_json(f"{base_url}/v1/load")

    # 1. Agent tool-loop + Multi-needle + Cross-file + Contradiction recall across B+R eviction.
    conv: list[dict[str, Any]] = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": "Audit the 5 archive shards (shard_0..shard_4) plus omega_gate.env via read_shard, then answer final verification questions."},
    ]
    for s_idx, s_body in enumerate(shards):
        call_id = f"call_shard_{s_idx}"
        conv.append({
            "role": "assistant",
            "content": f"Reading archive shard_{s_idx}.",
            "tool_calls": [{"id": call_id, "type": "function", "function": {"name": "read_shard", "arguments": json.dumps({"name": f"shard_{s_idx}"})}}],
        })
        conv.append({"role": "tool", "tool_call_id": call_id, "content": s_body})

    conv.append({
        "role": "assistant",
        "content": "Now reading omega_gate.env.",
        "tool_calls": [{"id": "call_omega", "type": "function", "function": {"name": "read_shard", "arguments": "{\"name\": \"omega_gate.env\"}"}}],
    })
    conv.append({
        "role": "tool",
        "tool_call_id": "call_omega",
        "content": "--- FILE: omega_gate.env ---\nOMEGA_GATE = FALCON-6631\nCross-check ALPHA_KEY, BETA_PORT, GAMMA_SHARD, and current DELTA_POLICY.",
    })
    conv.append({
        "role": "user",
        "content": (
            "Summarize strictly in one concise list with filenames: "
            "(1) ALPHA_KEY, (2) BETA_PORT, (3) GAMMA_SHARD, (4) current authoritative DELTA_POLICY, (5) OMEGA_GATE."
        ),
    })

    needle_res = chat_request(base_url, model, conv, max_tokens=2048, stream=True, tools=tools_schema)
    expected = ["CEDAR-4109", "PORT-8842", "SHARD-907B", "ROTATE-NEW-7755", "FALCON-6631"]
    hits = [k for k in expected if k in needle_res["content"]]
    stale_leaked = "ROTATE-OLD-1122" in needle_res["content"] and "supersede" not in needle_res["content"].lower() and "override" not in needle_res["content"].lower()
    conv.append({"role": "assistant", "content": needle_res["content"]})

    # 2. 30-turn multi-turn stability group reusing the long conversation beyond B+R.
    turn_logs: list[dict[str, Any]] = []
    stability_failures = 0
    for turn in range(1, stability_turns + 1):
        code = f"TURN-{turn:02d}-{(turn * 37) % 100:02d}"
        if turn == 1:
            q = f"Remember marker {code} for later, and confirm GAMMA_SHARD again."
            must_all = ["SHARD-907B"]
        elif turn % 10 == 0:
            q = f"Confirm current DELTA_POLICY, ALPHA_KEY, OMEGA_GATE, and repeat marker TURN-01-37; also record {code}."
            must_all = ["ROTATE-NEW-7755", "CEDAR-4109", "FALCON-6631", "TURN-01-37"]
        else:
            q = f"Acknowledge {code} and repeat BETA_PORT."
            must_all = ["PORT-8842"]
        conv.append({"role": "user", "content": q})
        res = chat_request(base_url, model, conv, max_tokens=2048, stream=True)
        ok = bool(res["content"].strip()) and res["finish_reason"] == "stop" and all(m in res["content"] for m in must_all)
        if not ok:
            stability_failures += 1
        turn_logs.append({
            "turn": turn, "ok": ok, "finish_reason": res["finish_reason"],
            "ttft_s": res["ttft_s"],
            "prompt_tokens": res["usage"].get("prompt_tokens"),
            "completion_tokens": res["usage"].get("completion_tokens"),
            "prefill_tps": res["prometheus_delta"].get("prefill_tps"),
            "decode_tps": res["prometheus_delta"].get("decode_tps"),
            "mtp_accept_rate": res["prometheus_delta"].get("mtp_accept_rate"),
            "reused_prompt_tokens": res["prometheus_delta"].get("reused_prompt_tokens"),
        })
        conv.append({"role": "assistant", "content": res["content"]})

    load_after = http_json(f"{base_url}/v1/load")
    decode_rates = [t["decode_tps"] for t in turn_logs if t["decode_tps"]]
    ttfts = [t["ttft_s"] for t in turn_logs if t["ttft_s"] is not None]
    acc_rates = [t["mtp_accept_rate"] for t in turn_logs if t["mtp_accept_rate"] is not None]
    return {
        "status": "pass" if (len(hits) == len(expected) and not stale_leaked and stability_failures == 0) else "failed",
        "load_before": load_before,
        "load_after": load_after,
        "multi_needle_and_agent": {
            "hits": hits, "expected": expected, "recall": len(hits) / len(expected),
            "stale_leaked": stale_leaked, "result": needle_res,
        },
        "stability_30_turns": {
            "turns": stability_turns,
            "failures": stability_failures,
            "median_ttft_s": round(statistics.median(ttfts), 4) if ttfts else None,
            "median_decode_tps": round(statistics.median(decode_rates), 2) if decode_rates else None,
            "min_decode_tps": round(min(decode_rates), 2) if decode_rates else None,
            "max_decode_tps": round(max(decode_rates), 2) if decode_rates else None,
            "median_mtp_accept_rate": round(statistics.median(acc_rates), 4) if acc_rates else None,
            "turns_detail": turn_logs,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8081")
    parser.add_argument("--model", default="bonsai2.5-27b")
    parser.add_argument("--mode", choices=["g2", "g3"], required=True)
    parser.add_argument("--target-tokens", type=int, default=45000)
    parser.add_argument("--turns", type=int, default=30)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "g2":
        report = run_g2_smoke(args.base_url, args.model)
    else:
        report = run_g3_quality_and_stability(args.base_url, args.model, args.target_tokens, args.turns)
    report["timestamp"] = datetime.datetime.now().astimezone().isoformat()
    report["base_url"] = args.base_url
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} -> status={report['status']}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
