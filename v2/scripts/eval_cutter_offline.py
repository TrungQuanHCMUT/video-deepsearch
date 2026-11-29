#!/usr/bin/env python3
"""
Bộ đánh giá Ablation chính thức cho Video Deepsearch v2.0 (`cutter_v2.py`) trên CPU (<1 giây!).

Đọc cấu hình/mô hình đã khóa từ tập Dev (`vc_dev20/v2_locked_models.json`) và chấm công bằng
(Zero Data Leakage) toàn bộ các biến thể lên bất kỳ tập nào (`vc_dev20`, `vc_test30`, `en`, `vi`):
  - v1.0.0 Baseline (Greedy Heuristic)
  - v2.0 Arch A+: Stage-2 Only Calibrated Smoothed DP
  - v2.0 Arch B+: Full-Video Training-Free Fused DP (khi có `global_mini`)
  - v2.0 Arch C+: Lightweight 11-Feature L2-Logistic + Onset-Aware DP + Span Rerank (khi có `global_mini`)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import cutter_v2 as c2
from run_v1_benchmark import evaluate_predictions, print_summary_table


def load_bundle(queries_json: Path, run_dir: Path, trace_file: Path | None = None):
    queries = json.loads(queries_json.read_text(encoding="utf-8-sig"))
    preds = {
        row["query_id"]: row
        for row in (
            json.loads(line)
            for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    tpath = trace_file or (run_dir / "stage2_cache.jsonl")
    traces = {
        row["query_id"]: row
        for row in (
            json.loads(line)
            for line in tpath.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    valid_qs = [q for q in queries if q["query_id"] in preds and q["query_id"] in traces]
    return valid_qs, preds, traces


def main() -> None:
    parser = argparse.ArgumentParser(description="Chấm bảng Ablation v1.0.0 vs v2.0 trên CPU.")
    parser.add_argument("--queries-json", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--trace-file", type=Path, default=None, help="Đường dẫn stage2_cache.jsonl (nếu dùng bản đã ghép global_mini)")
    parser.add_argument("--locked-models", type=Path, required=True, help="File v2_locked_models.json khóa từ tập Dev")
    parser.add_argument("--title", default="Benchmark")
    parser.add_argument("--save-best-preds", type=Path, default=None)
    args = parser.parse_args()

    qs, preds, traces = load_bundle(args.queries_json, args.run_dir, args.trace_file)
    locked = c2.load_locked_models(args.locked_models)
    has_global = all(bool(traces[q["query_id"]].get("global_mini")) for q in qs)

    rows_by_name: list[tuple[str, list[dict]]] = [
        ("v1.0.0 Baseline (Greedy Heuristic)", [preds[q["query_id"]] for q in qs]),
        (
            "v2.0 Arch A+ (Stage-2 Smoothed DP)",
            [c2.apply_cutter_v2_to_query(traces[q["query_id"]], preds[q["query_id"]], "arch_a_stage2_only", locked["arch_a_stage2_only"], enable_rerank=True) for q in qs],
        ),
    ]
    if has_global:
        rows_by_name.extend([
            (
                "v2.0 Arch B+ (Full-Video DP, 0-train)",
                [c2.apply_cutter_v2_to_query(traces[q["query_id"]], preds[q["query_id"]], "arch_b_full_video", locked["arch_b_full_video"], enable_rerank=False) for q in qs],
            ),
            (
                "v2.0 Arch B+ + Span Rerank",
                [c2.apply_cutter_v2_to_query(traces[q["query_id"]], preds[q["query_id"]], "arch_b_full_video", locked["arch_b_full_video"], enable_rerank=True) for q in qs],
            ),
            (
                "v2.0 Arch C+ (Logistic-11 + DP)",
                [c2.apply_cutter_v2_to_query(traces[q["query_id"]], preds[q["query_id"]], "arch_c_logistic", locked["arch_c_logistic"], enable_rerank=False) for q in qs],
            ),
            (
                "v2.0 Arch C+ + Span Rerank (Full)",
                [c2.apply_cutter_v2_to_query(traces[q["query_id"]], preds[q["query_id"]], "arch_c_logistic", locked["arch_c_logistic"], enable_rerank=True) for q in qs],
            ),
        ])
    else:
        print("[INFO] stage2_cache.jsonl chưa có trường `global_mini` -> chỉ chấm v1.0.0 và v2.0 Arch A+.")

    print(f"\n==================== ABLATION TABLE: {args.title} (n={len(qs)}) ====================")
    hdr = f"{'Variant':38s} | {'Jump':>6s} | {'Seek@1':>6s} | {'R1@0.3':>6s} | {'R1@0.5':>6s} | {'R1@0.7':>6s} | {'mIoU':>5s} | {'R8@0.5':>6s} | {'MTGS8':>5s} | {'MedDur':>6s}"
    print(hdr)
    print("-" * len(hdr))
    best_name, best_summary, best_rows = "", None, None
    for name, prows in rows_by_name:
        s = evaluate_predictions(qs, prows)
        md = round(statistics.median([r["clip_end"] - r["clip_start"] for r in prows]), 1)
        print(
            f"{name:38s} | {s['exact_jump_pct']:5.1f}% | {s['seek_hit1_pct']:5.1f}% | "
            f"{s['r1_iou03_pct']:5.1f}% | {s['r1_iou05_pct']:5.1f}% | {s['r1_iou07_pct']:5.1f}% | "
            f"{s['miou_top1_pct']:5.1f} | {s['r8_iou05_pct']:5.1f}% | {s['mtgs8_pct']:5.1f} | {md:5.1f}s"
        )
        best_name, best_summary, best_rows = name, s, prows

    if best_summary is not None:
        print_summary_table(f"{best_name} on {args.title}", best_summary)
    if args.save_best_preds and best_rows is not None:
        args.save_best_preds.parent.mkdir(parents=True, exist_ok=True)
        with args.save_best_preds.open("w", encoding="utf-8") as f:
            for row in best_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[SAVE] Đã lưu dự đoán tốt nhất tại: {args.save_best_preds}")


if __name__ == "__main__":
    main()
