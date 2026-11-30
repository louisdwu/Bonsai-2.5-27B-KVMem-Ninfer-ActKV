"""Analyze Nsight Systems SQLite export for ninfer P1 stage breakdown.

Attributes both CUDA Graph replay kernels (via CUDA_GRAPH_NODE_EVENTS
exec->originalGraphNodeId->capture NVTX tags) and eager kernels/memcpy
(via CUPTI_ACTIVITY_KIND_RUNTIME correlationId -> NVTX ranges) to each
`ninfer:generate` request and its internal stages using O((K + N) log N)
sweep-line / binary-search attribution.
"""
from __future__ import annotations

import argparse
import bisect
from collections import defaultdict
import json
import sqlite3
from pathlib import Path
from typing import Any


def classify_kernel_substage(tags: set[str] | list[str], kname: str) -> str:
    if "decode.mtp.target" in tags:
        if "verify.attention" in tags:
            return "target.verify.attention"
        if "verify.gdn" in tags:
            return "target.verify.gdn"
        if "verify.post_mixer" in tags:
            return "target.verify.post_mixer"
        return "target.other"
    if "decode.mtp.draft" in tags:
        if "mtp.forward" in tags:
            kl = kname.lower()
            if ("causal_attention" in kl or "reduce_output" in kl or "kv_cache" in kl
                    or "rope" in kl or "mtp_split_attn" in kl):
                return "draft.mtp.attention"
            return "draft.mtp.ffn_and_proj"
        if "mtp.proposal" in tags:
            return "draft.mtp.proposal"
        return "draft.bridge_and_prep"
    if "prefill" in tags:
        if "prefill.attention" in tags:
            return "prefill.attention"
        if "prefill.gdn" in tags:
            return "prefill.gdn"
        if "prefill.post_mixer" in tags:
            return "prefill.post_mixer"
        if "prefill.mtp_chunk" in tags or "mtp.forward" in tags or "mtp.proposal" in tags:
            return "prefill.mtp"
        return "prefill.other"
    if "score" in tags or "kvmem.attention.mass-and-readback" in tags or "kvmem.attention.feedback" in tags:
        return "kvmem.scoring_and_feedback"
    return "other"


def sweep_point_tags(
    intervals_by_tid: dict[int, list[tuple[int, int, str]]],
    points_by_tid: dict[int, list[tuple[int, Any]]],
) -> dict[Any, set[str]]:
    """For each tid, find all enclosing interval names for sorted query timestamps in O((N+P) log N)."""
    out: dict[Any, set[str]] = {}
    for tid, pts in points_by_tid.items():
        ivs = intervals_by_tid.get(tid)
        if not ivs:
            for _, key in pts:
                out[key] = set()
            continue
        events: list[tuple[int, int, str]] = []
        # kind 0 = interval start, kind 1 = point query, kind 2 = interval end
        for st, en, name in ivs:
            events.append((st, 0, name))
            events.append((en, 2, name))
        for ts, key in pts:
            events.append((ts, 1, key))
        events.sort(key=lambda e: (e[0], e[1]))
        active: dict[str, int] = defaultdict(int)
        for _, kind, payload in events:
            if kind == 0:
                active[payload] += 1
            elif kind == 2:
                cnt = active[payload] - 1
                if cnt <= 0:
                    active.pop(payload, None)
                else:
                    active[payload] = cnt
            else:
                out[payload] = set(active.keys())
    return out


def analyze_sqlite(sqlite_path: Path, request_labels: list[str] | None = None) -> dict[str, Any]:
    conn = sqlite3.connect(str(sqlite_path))
    cur = conn.cursor()

    nvtx_rows = cur.execute("""
        SELECT n.start, n.end, n.globalTid, COALESCE(s.value, n.text) as name
        FROM NVTX_EVENTS n
        LEFT JOIN StringIds s ON n.textId = s.id
        WHERE n.end IS NOT NULL AND n.eventType IN (59, 60)
        ORDER BY n.start
    """).fetchall()

    by_tid: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    generates: list[tuple[int, int, int]] = []
    engine_loads: list[tuple[int, int]] = []
    for st, en, tid, name in nvtx_rows:
        if not name:
            continue
        by_tid[tid].append((st, en, name))
        if name == "generate":
            generates.append((st, en, tid))
        elif name == "engine.load":
            engine_loads.append((st, en))

    generates.sort(key=lambda x: x[0])
    gen_starts = [g[0] for g in generates]

    def find_gen_idx(ts: int) -> int | None:
        i = bisect.bisect_right(gen_starts, ts) - 1
        if i >= 0 and generates[i][0] <= ts <= generates[i][1]:
            return i
        return None

    # Per-generate NVTX summary
    gen_nvtx_summary: list[dict[str, dict[str, float]]] = [
        defaultdict(lambda: {"count": 0, "total_ms": 0.0}) for _ in generates
    ]
    for tid, items in by_tid.items():
        for st, en, name in items:
            gidx = find_gen_idx((st + en) // 2)
            if gidx is not None:
                d = gen_nvtx_summary[gidx][name]
                d["count"] += 1
                d["total_ms"] += (en - st) / 1e6

    # Capture graph node -> NVTX tags via sweep-line
    cap_pts_by_tid: dict[int, list[tuple[int, int]]] = defaultdict(list)
    exec_to_orig: dict[int, int] = {}
    for nid, orig_nid, st, tid in cur.execute(
        "SELECT graphNodeId, originalGraphNodeId, start, globalTid FROM CUDA_GRAPH_NODE_EVENTS"
    ):
        if orig_nid is None:
            cap_pts_by_tid[tid].append((st, nid))
        else:
            exec_to_orig[nid] = orig_nid
    node_tags = sweep_point_tags(by_tid, cap_pts_by_tid)

    # Load correlationId -> runtime API call
    corr_map: dict[int, tuple[int, int, int]] = {}
    rt_pts_by_tid: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for cid, st, en, tid in cur.execute(
        "SELECT correlationId, start, end, globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME"
    ):
        corr_map[cid] = (st, en, tid)

    # Collect only runtime correlationIds actually referenced by kernels or memcpy inside generates
    kern_rows = cur.execute("""
        SELECT k.start, k.end, k.correlationId, k.graphId, k.graphNodeId, s.value
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.shortName = s.id
    """).fetchall()
    memcpy_rows = cur.execute(
        "SELECT start, end, correlationId, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY"
    ).fetchall()

    needed_cids: set[int] = set()
    for _, _, cid, _, _, _ in kern_rows:
        rt = corr_map.get(cid)
        if rt is not None and find_gen_idx(rt[0]) is not None:
            needed_cids.add(cid)
    for _, _, cid, _, _ in memcpy_rows:
        rt = corr_map.get(cid)
        if rt is not None and find_gen_idx(rt[0]) is not None:
            needed_cids.add(cid)

    for cid in needed_cids:
        st, _, tid = corr_map[cid]
        rt_pts_by_tid[tid].append((st, cid))
    rt_tags_by_cid = sweep_point_tags(by_tid, rt_pts_by_tid)

    per_gen_stage_ns: list[dict[str, int]] = [defaultdict(int) for _ in generates]
    per_gen_stage_cnt: list[dict[str, int]] = [defaultdict(int) for _ in generates]
    per_gen_phase_ns: list[dict[str, int]] = [defaultdict(int) for _ in generates]
    unattributed_kernels = 0

    for st, en, cid, gid, nid, kname in kern_rows:
        dur = en - st
        rt = corr_map.get(cid)
        if rt is None:
            unattributed_kernels += 1
            continue
        gidx = find_gen_idx(rt[0])
        if gidx is None:
            continue
        rt_tags = rt_tags_by_cid.get(cid, set())
        if "prefill" in rt_tags:
            phase = "prefill"
        elif "decode.mtp_round" in rt_tags or "decode.ordinary_round" in rt_tags or "decode" in rt_tags:
            phase = "decode"
        else:
            phase = "other"
        per_gen_phase_ns[gidx][phase] += dur

        if gid != 0:
            orig = exec_to_orig.get(nid, nid)
            cap_tags = node_tags.get(orig, set())
            sub = classify_kernel_substage(cap_tags, kname)
        else:
            sub = classify_kernel_substage(rt_tags, kname)
        per_gen_stage_ns[gidx][f"{phase}:{sub}"] += dur
        per_gen_stage_cnt[gidx][f"{phase}:{sub}"] += 1

    per_gen_memcpy: list[dict[str, dict[str, float]]] = [
        defaultdict(lambda: {"count": 0, "bytes": 0, "gpu_ms": 0.0}) for _ in generates
    ]
    kind_names = {1: "HTOD", 2: "DTOH", 8: "DTOD"}
    for st, en, cid, ckind, nbytes in memcpy_rows:
        rt = corr_map.get(cid)
        if rt is None:
            continue
        gidx = find_gen_idx(rt[0])
        if gidx is None:
            continue
        rt_tags = rt_tags_by_cid.get(cid, set())
        phase = "prefill" if "prefill" in rt_tags else (
            "decode" if ("decode" in rt_tags or "decode.mtp_round" in rt_tags) else "other"
        )
        klabel = f"{phase}:{kind_names.get(ckind, f'KIND_{ckind}')}"
        rec = per_gen_memcpy[gidx][klabel]
        rec["count"] += 1
        rec["bytes"] += int(nbytes)
        rec["gpu_ms"] += (en - st) / 1e6

    requests_out: list[dict[str, Any]] = []
    for idx, (gst, gen, _) in enumerate(generates):
        label = request_labels[idx] if request_labels and idx < len(request_labels) else f"generate_{idx+1}"
        nvtx_clean = {
            k: {"count": int(v["count"]), "total_ms": round(v["total_ms"], 3)}
            for k, v in sorted(gen_nvtx_summary[idx].items(), key=lambda x: -x[1]["total_ms"])
        }
        total_kern_ms = sum(per_gen_stage_ns[idx].values()) / 1e6
        decode_kern_ms = per_gen_phase_ns[idx].get("decode", 0) / 1e6
        prefill_kern_ms = per_gen_phase_ns[idx].get("prefill", 0) / 1e6

        stages_out = {}
        for sk, ns in sorted(per_gen_stage_ns[idx].items(), key=lambda x: -x[1]):
            ms = ns / 1e6
            pct_all = (100.0 * ms / total_kern_ms) if total_kern_ms > 0 else 0.0
            pct_decode = (100.0 * ms / decode_kern_ms) if (sk.startswith("decode:") and decode_kern_ms > 0) else None
            entry: dict[str, Any] = {
                "gpu_ms": round(ms, 3),
                "kernels": per_gen_stage_cnt[idx][sk],
                "pct_of_request_gpu": round(pct_all, 2),
            }
            if pct_decode is not None:
                entry["pct_of_decode_gpu"] = round(pct_decode, 2)
            stages_out[sk] = entry

        memcpy_out = {
            k: {"count": int(v["count"]), "bytes": int(v["bytes"]), "mb": round(v["bytes"] / 1e6, 3), "gpu_ms": round(v["gpu_ms"], 3)}
            for k, v in sorted(per_gen_memcpy[idx].items())
        }

        requests_out.append({
            "index": idx + 1,
            "label": label,
            "wall_ms": round((gen - gst) / 1e6, 3),
            "gpu_kernel_ms_total": round(total_kern_ms, 3),
            "gpu_kernel_ms_prefill": round(prefill_kern_ms, 3),
            "gpu_kernel_ms_decode": round(decode_kern_ms, 3),
            "nvtx_cpu_ranges": nvtx_clean,
            "gpu_kernel_stages": stages_out,
            "gpu_memcpy": memcpy_out,
        })

    return {
        "sqlite": str(sqlite_path),
        "engine_load_ms": [round((e - s) / 1e6, 3) for s, e in engine_loads],
        "generate_count": len(generates),
        "unattributed_kernels": unattributed_kernels,
        "requests": requests_out,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sqlite", required=True)
    parser.add_argument("--labels", default="")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    labels = [x.strip() for x in args.labels.split(",") if x.strip()] if args.labels else None
    result = analyze_sqlite(Path(args.sqlite), labels)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Analyzed {args.sqlite}: {result['generate_count']} generates -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
