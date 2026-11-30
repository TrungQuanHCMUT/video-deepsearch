#!/usr/bin/env python3
"""
Fast Zero-Shot Coarse-to-Fine Left-Boundary Refinement (`run_c2f_refine.py`).

Áp dụng trực tiếp `refine_left_edge_c2f` (chỉ chấm thêm ~4.5 dòng 1-line ngay mép trái bằng
Qwen3-VL-Reranker-2B W8A16 — nạp duy nhất 1 model 2.7 GB VRAM trong ~3 giây, chạy xong
30 bài giảng STEM / 241 câu trong ~2-3 phút trên Colab L4!) lên file dự đoán có sẵn
(vd: `vc_test30_w8a16/predictions_v2_archc_w8a16.jsonl`) mà KHÔNG cần chạy lại Stage-1/Jump.

Mặc định giữ nguyên 100% `DEFAULT_C2F_SPEC` (`tau_abs=0.30, pause_boost=0.25, max_trim_l=25.0`)
từ bộ 16 video EN-VI để đánh giá **Zero-Shot Blind Transfer** (0% data leakage).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import cutter_v2 as c2
from run_v1_benchmark import (
    STAGE2_STEP_INSTR,
    evaluate_predictions,
    print_summary_table,
)


def _exact_mcnemar(a_hits: list[int], b_hits: list[int]) -> tuple[int, int, float]:
    b = sum(1 for x, y in zip(a_hits, b_hits) if x and not y)
    c = sum(1 for x, y in zip(a_hits, b_hits) if not x and y)
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return b, c, min(1.0, p)


def _hit_vectors(queries: list[dict[str, Any]], preds: list[dict[str, Any]]) -> tuple[list[int], list[int]]:
    qmap = {q["query_id"]: q for q in queries}
    r1_hits, seek_hits = [], []
    for p in preds:
        q = qmap[p["query_id"]]
        ex = [(float(iv["exact"]["start_sec"]), float(iv["exact"]["end_sec"])) for iv in q["all_intervals"]]
        al = [(float(iv["allowed"]["start_sec"]), float(iv["allowed"]["end_sec"])) for iv in q["all_intervals"]]
        cs, ce = float(p["clip_start"]), float(p["clip_end"])
        best_iou = 0.0
        for s, e in ex:
            ov = max(0.0, min(ce, e) - max(cs, s))
            un = (ce - cs) + (e - s) - ov
            best_iou = max(best_iou, ov / un if un > 0 else 0.0)
        r1_hits.append(int(best_iou >= 0.5))
        seek_hits.append(int(any(s <= cs <= e for s, e in al)))
    return r1_hits, seek_hits


def _load_video_lines_and_frames(
    vid: str,
    cache_dir: Path,
    shared_frames_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    asr_path = cache_dir / "asr" / f"{vid}.json"
    if not asr_path.is_file():
        raise FileNotFoundError(f"[{vid}] Thiếu ASR cache: {asr_path}")
    lines = json.loads(asr_path.read_text(encoding="utf-8"))

    frames = None
    if shared_frames_dir is not None:
        sm = shared_frames_dir / vid / "frames_manifest.json"
        if sm.is_file():
            frames = json.loads(sm.read_text(encoding="utf-8"))
    if frames is None:
        fm = cache_dir / "frames" / vid / "frames_manifest.json"
        if not fm.is_file():
            raise FileNotFoundError(f"[{vid}] Thiếu frames manifest: {fm}")
        frames = json.loads(fm.read_text(encoding="utf-8"))
    return lines, frames


def _find_cand_meta(
    trace_row: dict[str, Any] | None,
    m_idx: int,
    cs: float,
    ce: float,
    jump_sec: float,
) -> tuple[float, str]:
    """Lấy anchor_t và cut_mode tương ứng với moment m_idx từ stage2_cache.jsonl (nếu có)."""
    anchor_t = jump_sec if m_idx == 0 else 0.5 * (cs + ce)
    cut_mode = "paragraph"
    if not trace_row:
        return anchor_t, cut_mode
    cands = trace_row.get("stage2_candidates") or []
    if not cands:
        return anchor_t, cut_mode

    if m_idx == 0:
        # Match candidate whose anchor_t is closest to jump_sec
        best = min(cands, key=lambda c: abs(float(c["anchor_t"]) - jump_sec))
        return jump_sec, str(best.get("cut_mode", "paragraph"))

    # Match candidate whose anchor_t falls inside [cs - 15, ce + 15]
    inside = [c for c in cands if cs - 15.0 <= float(c["anchor_t"]) <= ce + 15.0]
    if inside:
        best = min(inside, key=lambda c: abs(float(c["anchor_t"]) - 0.5 * (cs + ce)))
        return float(best["anchor_t"]), str(best.get("cut_mode", "paragraph"))
    return anchor_t, cut_mode


def refine_predictions_with_reranker(
    reranker,
    queries: list[dict[str, Any]],
    preds: list[dict[str, Any]],
    traces: dict[str, dict[str, Any]],
    cache_dir: Path,
    shared_frames_dir: Path | None = None,
    top_k: int = 4,
    c2f_spec: dict[str, Any] | None = None,
    batch_size: int = 12,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cfg = c2f_spec or c2.DEFAULT_C2F_SPEC
    max_trim_l = float(cfg.get("max_trim_l", 25.0))
    qmap = {q["query_id"]: q for q in queries}

    preds_by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in preds:
        if p["query_id"] in qmap:
            preds_by_vid[p["video_id"]].append(p)

    refined_by_qid: dict[str, dict[str, Any]] = {}
    cache_rows: list[dict[str, Any]] = []
    vids = sorted(preds_by_vid.keys())
    t_all = time.perf_counter()

    for v_idx, vid in enumerate(vids, start=1):
        t_v = time.perf_counter()
        lines, frames = _load_video_lines_and_frames(vid, cache_dir, shared_frames_dir)
        v_preds = preds_by_vid[vid]
        v_items_count = 0

        for p in v_preds:
            qid = p["query_id"]
            qtext = qmap[qid]["query"]
            tr = traces.get(qid)
            new_p = json.loads(json.dumps(p))
            moms = new_p.get("moments") or []
            jump_sec = float(new_p["jump_seconds"])

            per_mom_cache = []
            for m_idx in range(min(top_k, len(moms))):
                cs = float(moms[m_idx]["start"])
                ce = float(moms[m_idx]["end"])
                anchor_t, cut_mode = _find_cand_meta(tr, m_idx, cs, ce, jump_sec)
                if cut_mode != "paragraph" or not lines:
                    continue

                left_lidxs = c2.select_c2f_left_line_idxs(lines, cs, anchor_t, max_trim_l=max_trim_l)
                if not left_lidxs:
                    continue

                s_items = []
                lsteps = []
                for li in left_lidxs:
                    ln = lines[li]
                    ls = float(ln["start"])
                    le = float(ln["end"])
                    mid = 0.5 * (ls + le)
                    f_ref = min(frames, key=lambda f: abs(float(f["t"]) - mid))
                    nxt_s = float(lines[li + 1]["start"]) if li + 1 < len(lines) else le
                    s_items.append((STAGE2_STEP_INSTR, qtext, f_ref["path"], f"[{ls:.1f}s-{le:.1f}s] {ln['text']}"))
                    lsteps.append({
                        "line_idx": li,
                        "start": ls,
                        "end": le,
                        "next_start": nxt_s,
                    })

                scores = reranker.score_batch(s_items, batch_size=batch_size)
                v_items_count += len(s_items)
                for st, sc_val in zip(lsteps, scores):
                    st["score"] = round(float(sc_val), 5)

                new_cs = c2.refine_left_edge_c2f(cs, ce, anchor_t, lsteps, c2f_spec=cfg)
                moms[m_idx]["start"] = new_cs
                per_mom_cache.append({
                    "moment_idx": m_idx,
                    "orig_start": cs,
                    "orig_end": ce,
                    "refined_start": new_cs,
                    "anchor_t": round(float(anchor_t), 3),
                    "cut_mode": cut_mode,
                    "left_steps": lsteps,
                })

            if moms:
                new_p["clip_start"] = moms[0]["start"]
                new_p["clip_end"] = moms[0]["end"]
            new_p["v2_c2f_applied"] = True
            refined_by_qid[qid] = new_p
            cache_rows.append({
                "query_id": qid,
                "video_id": vid,
                "moments_c2f": per_mom_cache,
            })

        print(
            f"  [{v_idx:2d}/{len(vids)}] {vid}: {len(v_preds):2d} queries, {v_items_count:3d} left-edge lines scored ({time.perf_counter()-t_v:.1f}s)",
            flush=True,
        )

    ordered_refined = [refined_by_qid[p["query_id"]] for p in preds if p["query_id"] in refined_by_qid]
    print(f"[DONE] Refined {len(ordered_refined)} queries across {len(vids)} videos in {time.perf_counter()-t_all:.1f}s.")
    return ordered_refined, cache_rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Fast Zero-Shot C2F Left-Edge Refinement (Qwen3-VL-Reranker W8A16 only).")
    ap.add_argument("--repo-dir", type=Path, required=True, help="Đường dẫn repo video-deepsearch (nhánh improve)")
    ap.add_argument("--int8-dir", type=Path, required=True, help="Thư mục models/int8 trên Drive")
    ap.add_argument("--queries-json", type=Path, required=True, help="File queries_*.json")
    ap.add_argument("--preds-jsonl", type=Path, required=True, help="File predictions*.jsonl cần tinh chỉnh mép trái")
    ap.add_argument("--trace-jsonl", type=Path, default=None, help="File stage2_cache.jsonl (tuỳ chọn, để phân biệt visual vs paragraph)")
    ap.add_argument("--cache-dir", type=Path, required=True, help="Thư mục cache chứa asr/ và frames/ (vd: cache_vc)")
    ap.add_argument("--shared-frames-dir", type=Path, default=None, help="Thư mục frames dùng chung (nếu tách riêng)")
    ap.add_argument("--output-dir", type=Path, required=True, help="Thư mục xuất predictions_c2f.jsonl, summary_c2f.json, c2f_left_cache.jsonl")
    ap.add_argument("--top-k", type=int, default=4, help="Số moments top đầu áp dụng C2F (mặc định 4)")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    sys.path.insert(0, str((args.repo_dir / "src").resolve()))
    import torch
    if str(args.device).startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch không thấy GPU CUDA!")
        torch.cuda.init()
        _ = torch.empty(1, device=args.device)

    from video_search.v1 import int8_engine as _ie, triton_int8_ops as _ti8

    t0 = time.perf_counter()
    reranker = _ie.QwenVLRerankerInt8(ckpt_dir=args.int8_dir / "qwen3-vl-reranker-2b-int8", device=args.device)
    patched = 0
    for m in reranker.backbone.modules():
        if isinstance(m, _ti8.TritonINT8Linear):
            m._w8a8_ok = False
            patched += 1
    print(f"[INIT] Loaded QwenVLRerankerInt8 (W8A16, {patched} layers) in {time.perf_counter()-t0:.2f}s | VRAM={reranker.vram_mib} MiB")

    queries = json.loads(args.queries_json.read_text(encoding="utf-8-sig"))
    preds = [json.loads(l) for l in args.preds_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    traces: dict[str, dict[str, Any]] = {}
    if args.trace_jsonl and args.trace_jsonl.is_file():
        for l in args.trace_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                traces[r["query_id"]] = r

    valid_qids = {p["query_id"] for p in preds}
    valid_qs = [q for q in queries if q["query_id"] in valid_qids]

    base_summary = evaluate_predictions(valid_qs, preds)
    refined_preds, cache_rows = refine_predictions_with_reranker(
        reranker=reranker,
        queries=valid_qs,
        preds=preds,
        traces=traces,
        cache_dir=args.cache_dir,
        shared_frames_dir=args.shared_frames_dir,
        top_k=args.top_k,
        c2f_spec=c2.DEFAULT_C2F_SPEC,
        batch_size=args.batch_size,
    )
    c2f_summary = evaluate_predictions(valid_qs, refined_preds)

    r1_b, sk_b = _hit_vectors(valid_qs, preds)
    r1_c, sk_c = _hit_vectors(valid_qs, refined_preds)
    sk_w, sk_l, sk_p = _exact_mcnemar(sk_c, sk_b)
    r1_w, r1_l, r1_p = _exact_mcnemar(r1_c, r1_b)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_pred = args.output_dir / "predictions_v2_c2f.jsonl"
    out_cache = args.output_dir / "c2f_left_cache.jsonl"
    out_sum = args.output_dir / "summary_v2_c2f.json"

    with out_pred.open("w", encoding="utf-8") as f:
        for r in refined_preds:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with out_cache.open("w", encoding="utf-8") as f:
        for r in cache_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    avg_lines_r1 = statistics.mean(
        [len(m["left_steps"]) for r in cache_rows for m in r["moments_c2f"] if m["moment_idx"] == 0] or [0]
    )
    full_report = {
        "source_preds": str(args.preds_jsonl),
        "c2f_spec_zero_shot": c2.DEFAULT_C2F_SPEC,
        "top_k_refined": args.top_k,
        "avg_left_lines_scored_rank1": round(avg_lines_r1, 2),
        "before": base_summary,
        "after_c2f": c2f_summary,
        "mcnemar_seek_hit1": {"wins": sk_w, "losses": sk_l, "p_value": sk_p},
        "mcnemar_r1_iou05": {"wins": r1_w, "losses": r1_l, "p_value": r1_p},
    }
    out_sum.write_text(json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8")

    print_summary_table("BEFORE C2F (Input Predictions)", base_summary)
    print_summary_table("AFTER C2F (Zero-Shot Blind Left-Edge Refinement)", c2f_summary)
    print(f"\n[McNemar Exact] SeekHit@1 : +{sk_w} wins / -{sk_l} losses | p = {sk_p:.3e}")
    print(f"[McNemar Exact] R@1@0.5   : +{r1_w} wins / -{r1_l} losses | p = {r1_p:.3e}")
    print(f"[INFO] Avg 1-line steps scored on Rank-1: {avg_lines_r1:.2f} lines/query")
    print(f"\nSaved:\n  - {out_pred}\n  - {out_sum}\n  - {out_cache}")


if __name__ == "__main__":
    main()
