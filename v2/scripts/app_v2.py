#!/usr/bin/env python3
"""
Video Deepsearch v2.0 — Giao diện Web MVP cho CLB Big Data Club (BDC).

Chạy trực tiếp trên MacBook (0 GPU) bằng lệnh:
  streamlit run scripts/app_v2.py

Tính năng:
  - Tab 1 (Tìm kiếm bài giảng): Tìm xuyên toàn bộ kho 16 video EN-VI + 30 video STEM, hiển thị
    Dual-Output (Jump Point tức thì + Pedagogical Explanation Span), phát video cục bộ đúng giây!
  - Tab 2 (So sánh đối chứng v1.0.0 vs v2.0): Soi trực tiếp đồ thị điểm Reranker + thanh thời gian
    3 lớp (Nhãn chuẩn GT vs v1.0.0 cắt cụt vs v2.0 Pedagogical DP) trên toàn bộ các tập benchmark.
"""
from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys

import streamlit as st

SCRIPTS_DIR = Path(__file__).resolve().parent
BENCH_DIR = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from multi_video_search import OfflineCorpusSearch, format_mmss
from run_v1_benchmark import _iou, evaluate_predictions

st.set_page_config(
    page_title="Video Deepsearch v2.0 — BDC Lecture Search",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource
def get_offline_engine() -> OfflineCorpusSearch:
    return OfflineCorpusSearch(BENCH_DIR)


@st.cache_data
def load_benchmark_run(run_name: str):
    run_dir = BENCH_DIR / run_name
    if not run_dir.is_dir():
        return None
    if run_name.startswith("internal_16"):
        qs = json.loads((BENCH_DIR / "vi/queries_vi.json").read_text(encoding="utf-8-sig")) + json.loads(
            (BENCH_DIR / "en/queries_en.json").read_text(encoding="utf-8-sig")
        )
        vs = json.loads((BENCH_DIR / "vi/videos_vi.json").read_text(encoding="utf-8-sig")) + json.loads(
            (BENCH_DIR / "en/videos_en.json").read_text(encoding="utf-8-sig")
        )
    elif run_name.startswith("vc_test30"):
        qs = json.loads((BENCH_DIR / "vidchapters_edu/queries_vidchapters_edu.json").read_text(encoding="utf-8-sig"))
        vs = json.loads((BENCH_DIR / "vidchapters_edu/videos_vidchapters_edu.json").read_text(encoding="utf-8-sig"))
    elif run_name.startswith("vc_dev20"):
        qs = json.loads((BENCH_DIR / "vidchapters_edu_dev/queries_vidchapters_edu_dev.json").read_text(encoding="utf-8-sig"))
        vs = json.loads((BENCH_DIR / "vidchapters_edu_dev/videos_vidchapters_edu_dev.json").read_text(encoding="utf-8-sig"))
    else:
        return None

    v1_file = run_dir / "predictions.jsonl"
    v2_file = next(
        (run_dir / fn for fn in ("predictions_v2_pb.jsonl", "predictions_v2_archc_w8a16.jsonl", "predictions_v2_best.jsonl") if (run_dir / fn).is_file()),
        run_dir / "predictions_v2_best.jsonl",
    )
    t_file = run_dir / "stage2_cache_with_global.jsonl"
    if not t_file.is_file():
        t_file = run_dir / "stage2_cache.jsonl"
    if not (v1_file.is_file() and t_file.is_file()):
        return None

    preds_main = {r["query_id"]: r for r in (json.loads(l) for l in v1_file.read_text(encoding="utf-8").splitlines() if l.strip())}
    preds_v2_alt = (
        {r["query_id"]: r for r in (json.loads(l) for l in v2_file.read_text(encoding="utf-8").splitlines() if l.strip())}
        if v2_file.is_file()
        else None
    )
    traces = {r["query_id"]: r for r in (json.loads(l) for l in t_file.read_text(encoding="utf-8").splitlines() if l.strip())}
    vmap = {v["video_id"]: v for v in vs}

    # Tách sạch dự đoán v1 và v2 từ cùng một tập trace
    v1_map, v2_map = {}, {}
    for q in qs:
        qid = q["query_id"]
        if qid not in preds_main or qid not in traces:
            continue
        pm = preds_main[qid]
        tr = traces[qid]
        cands = tr.get("stage2_candidates") or []
        if run_name in ("internal_16_v3_w8a16", "internal_16_v2", "vc_test30_w8a16", "vc_dev20_w8a16") and cands and "v1_cut" in cands[0]:
            v2_map[qid] = preds_v2_alt[qid] if (preds_v2_alt and qid in preds_v2_alt) else pm
            r1 = dict(pm)
            m1 = [{"start": e["v1_cut"][0], "end": e["v1_cut"][1], "rank_score": e["stage1_score"]} for e in cands] + pm["moments"][len(cands):]
            r1["moments"] = m1[:8]
            r1["clip_start"], r1["clip_end"] = m1[0]["start"], m1[0]["end"]
            if "jump_seconds" in tr:
                r1["jump_seconds"] = tr["jump_seconds"]
            v1_map[qid] = r1
        else:
            v1_map[qid] = pm
            v2_map[qid] = preds_v2_alt[qid] if (preds_v2_alt and qid in preds_v2_alt) else pm

    valid_qs = [q for q in qs if q["query_id"] in v1_map and q["query_id"] in v2_map]
    return {"queries": valid_qs, "vmap": vmap, "v1": v1_map, "v2": v2_map, "traces": traces}


def render_timeline_bar(dur: float, gt: tuple[float, float], v1: tuple[float, float], v2: tuple[float, float], jump: float) -> str:
    dur = max(1.0, dur)
    def pct(x: float) -> float:
        return max(0.0, min(100.0, 100.0 * x / dur))

    def row_html(label: str, s: float, e: float, color: str) -> str:
        l, w = pct(s), max(1.2, pct(e) - pct(s))
        return (
            f"<div style='margin:6px 0;'>"
            f"<div style='font-size:12px;margin-bottom:2px;display:flex;justify-content:space-between;'>"
            f"<b>{label}</b><span>{format_mmss(s)} → {format_mmss(e)} ({e-s:.0f}s)</span></div>"
            f"<div style='position:relative;height:14px;background:#e5e7eb;border-radius:7px;overflow:hidden;'>"
            f"<div style='position:absolute;left:{l:.2f}%;width:{w:.2f}%;height:100%;background:{color};border-radius:7px;'></div>"
            f"<div style='position:absolute;left:{pct(jump):.2f}%;width:3px;height:100%;background:#111827;' title='Jump {format_mmss(jump)}'></div>"
            f"</div></div>"
        )

    return (
        "<div style='padding:12px;border:1px solid #e5e7eb;border-radius:10px;background:#fafafa;'>"
        + row_html("🟩 Ground Truth (Đoạn giảng chuẩn)", gt[0], gt[1], "#16a34a")
        + row_html("🟥 v1.0.0 (Greedy Heuristic)", v1[0], v1[1], "#ef4444")
        + row_html("🟦 v2.0 (Pedagogical Span DP)", v2[0], v2[1], "#2563eb")
        + f"<div style='font-size:12px;color:#374151;margin-top:6px;'>🎯 Vạch đen = <b>Jump Point ({format_mmss(jump)})</b> · Tổng thời lượng video: {format_mmss(dur)}</div>"
        + "</div>"
    )


def main() -> None:
    st.title("🎓 Video Deepsearch v2.0 — Tìm kiếm Bài giảng Đa phương thức")
    st.caption("Always-INT8 (`7.90 GB` VRAM) · Offline Whisper ASR · Optimal 1D Pedagogical Span DP (`cutter_v2.py`) · Multi-Video Search")

    engine = get_offline_engine()

    with st.sidebar:
        st.header("⚙️ Cấu hình Tìm kiếm")
        corpus_choice = st.selectbox(
            "Kho video",
            options=[
                ("all", f"Tất cả ({len(engine.videos)} video)"),
                ("all_16", "16 video Song ngữ Việt–Anh (BDC / Nội bộ)"),
                ("vidchapters_edu", "30 bài giảng STEM (VidChapters-7M Test)"),
                ("vidchapters_edu_dev", "20 bài giảng STEM (VidChapters-7M Dev)"),
            ],
            format_func=lambda x: x[1],
        )[0]
        lang_opt = st.radio("Ngôn ngữ", ["Tất cả", "Tiếng Việt (vi)", "English (en)"], horizontal=True)
        lang_filter = None if lang_opt == "Tất cả" else ("vi" if "(vi)" in lang_opt else "en")

        vids_in_scope = [
            (vid, f"{vid} — {v['title'][:42]}")
            for vid, v in sorted(engine.videos.items())
            if (corpus_choice == "all" or v.get("preset") == corpus_choice)
            and (not lang_filter or v.get("language") == lang_filter)
        ]
        vid_choice = st.selectbox(
            "Phạm vi tìm kiếm",
            options=[("", "🌐 Xuyên toàn bộ kho video (Multi-Video)")] + vids_in_scope,
            format_func=lambda x: x[1],
        )[0]
        top_k = st.slider("Số kết quả hiển thị", 1, 8, 4)

        st.divider()
        st.markdown("**Trạng thái chế độ:** `Offline Demo (CPU MacBook)`")
        st.caption("Phát video trực tiếp đúng giây cho 16 video EN–VI cục bộ, kèm kết quả thực từ GPU `v2.0`.")

    tab_search, tab_bench = st.tabs(["🔍 Tìm kiếm Bài giảng (Multi-Video)", "📊 So sánh Đối chứng v1.0.0 vs v2.0"])

    with tab_search:
        st.markdown("#### Gợi ý câu hỏi thử nhanh (1 click):")
        samples = [
            "ví dụ số phức 5 + 2i và 4 - 3i",
            "trọng lực P = mg và phản lực N trên mặt sàn",
            "quy tắc thay tương đương vô cùng bé",
            "Hydrogen Bonds and Cohesion",
            "How does a nested Fortran DO loop traverse",
        ]
        cols = st.columns(len(samples))
        if "q_input" not in st.session_state:
            st.session_state["q_input"] = samples[0]
        for idx, s_q in enumerate(samples):
            if cols[idx].button(s_q[:26] + ("…" if len(s_q) > 26 else ""), key=f"smp_{idx}", use_container_width=True):
                st.session_state["q_input"] = s_q

        query = st.text_input(
            "Nhập câu hỏi hoặc khái niệm cần tìm (Tiếng Việt / English):",
            key="q_input",
            placeholder="Ví dụ: đoạn nào giảng về đạo hàm riêng / backpropagation...",
        )

        if query.strip():
            out = engine.search(
                query.strip(),
                top_k=top_k,
                corpus_filter=corpus_choice,
                lang_filter=lang_filter,
                video_id_filter=vid_choice or None,
            )
            hits = out["results"]
            st.success(f"Tìm thấy **{len(hits)}** đoạn giảng phù hợp trong **{out['latency_s']*1000:.1f} ms**")

            for idx, h in enumerate(hits, 1):
                with st.container(border=True):
                    c_left, c_right = st.columns([1.35, 1.0])
                    with c_left:
                        st.markdown(f"### #{idx}. {h['title']}")
                        st.markdown(
                            f"`{h['video_id']}` · `{h['language'].upper()}` · **{h['mode_tag']}** · Điểm: `{h['global_score']}`"
                        )
                        m1, m2, m3 = st.columns(3)
                        m1.metric("🎯 Jump Point", format_mmss(h["jump_seconds"]))
                        m2.metric("📖 Bắt đầu đoạn giảng", format_mmss(h["clip_start"]))
                        m3.metric("⏱️ Độ dài đoạn giảng", f"{h['clip_end'] - h['clip_start']:.0f}s")
                        st.markdown(f"**Trích đoạn bằng chứng:**\n> {h['snippet']}")

                        yt_jump = f"{h['source_url']}&t={int(h['jump_seconds'])}s" if h.get("source_url") else ""
                        if yt_jump:
                            st.link_button("▶️ Mở đúng giây trên YouTube", yt_jump)

                    with c_right:
                        mp4 = Path(h.get("mp4_path") or "")
                        if mp4.is_file():
                            play_mode = st.radio(
                                "Chọn mốc phát:",
                                ["🎯 Nhảy đúng Jump Point", "📖 Phát từ đầu đoạn giảng"],
                                key=f"pm_{idx}_{h['video_id']}",
                                horizontal=True,
                            )
                            start_t = int(h["jump_seconds"] if "Jump" in play_mode else h["clip_start"])
                            st.video(str(mp4), start_time=start_t)
                        else:
                            st.info("Video STEM từ YouTube — bấm nút **Mở đúng giây trên YouTube** bên trái để xem trực tiếp!")

    with tab_bench:
        avail_runs = [
            r for r in ("internal_16_v3_w8a16", "vc_test30_w8a16", "vc_dev20_w8a16", "internal_16_v2", "vc_test30", "vc_dev20")
            if (BENCH_DIR / r / "predictions.jsonl").is_file()
        ]
        if not avail_runs:
            st.warning("Chưa thấy thư mục kết quả (`internal_16_v3_w8a16`, `vc_test30_w8a16`, ...).")
        else:
            sel_run = st.selectbox("Chọn bộ benchmark đã chạy:", avail_runs)
            bundle = load_benchmark_run(sel_run)
            if bundle:
                qs = bundle["queries"]
                s1 = evaluate_predictions(qs, [bundle["v1"][q["query_id"]] for q in qs])
                s2 = evaluate_predictions(qs, [bundle["v2"][q["query_id"]] for q in qs])

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("R@1 (tIoU ≥ 0.5)", f"{s2['r1_iou05_pct']:.1f}%", f"{s2['r1_iou05_pct'] - s1['r1_iou05_pct']:+.1f}% vs v1")
                k2.metric("R@1 (tIoU ≥ 0.7)", f"{s2['r1_iou07_pct']:.1f}%", f"{s2['r1_iou07_pct'] - s1['r1_iou07_pct']:+.1f}% vs v1")
                k3.metric("mIoU@1", f"{s2['miou_top1_pct']:.1f}", f"{s2['miou_top1_pct'] - s1['miou_top1_pct']:+.1f} vs v1")
                k4.metric("Exact First Jump", f"{s2['exact_jump_pct']:.1f}%", f"{s2['exact_jump_pct'] - s1['exact_jump_pct']:+.1f}% vs v1")

                st.divider()
                st.subheader("🔎 Soi từng câu hỏi: Nhãn chuẩn (GT) vs v1.0.0 vs v2.0")
                only_improved = st.checkbox("Chỉ lọc các câu v2.0 thắng vượt trội v1.0.0 (ΔIoU ≥ +0.20)", value=True)
                q_opts = []
                for q in qs:
                    qid = q["query_id"]
                    gts = [(iv["exact"]["start_sec"], iv["exact"]["end_sec"]) for iv in q["all_intervals"]]
                    p1, p2 = bundle["v1"][qid], bundle["v2"][qid]
                    i1 = max(_iou((p1["clip_start"], p1["clip_end"]), g) for g in gts)
                    i2 = max(_iou((p2["clip_start"], p2["clip_end"]), g) for g in gts)
                    if only_improved and (i2 - i1) < 0.20:
                        continue
                    q_opts.append((qid, i1, i2, q))
                q_opts.sort(key=lambda x: -(x[2] - x[1]))

                if not q_opts:
                    st.info("Không có câu phù hợp bộ lọc.")
                else:
                    picked = st.selectbox(
                        f"Chọn câu hỏi ({len(q_opts)} câu):",
                        options=q_opts,
                        format_func=lambda x: f"{x[0]} [{x[3]['video_id']}] IoU: v1={x[1]:.2f} → v2={x[2]:.2f} | {x[3]['query'][:65]}",
                    )
                    qid, i1, i2, q = picked
                    vinfo = bundle["vmap"][q["video_id"]]
                    p1, p2 = bundle["v1"][qid], bundle["v2"][qid]
                    gt = (float(q["exact_interval"]["start_sec"]), float(q["exact_interval"]["end_sec"]))
                    st.markdown(f"**Video:** {vinfo['title']} · **Câu hỏi:** *{q['query']}* · **tIoU:** `v1 = {i1:.2f}` → **`v2 = {i2:.2f}`**")
                    st.markdown(
                        render_timeline_bar(
                            float(vinfo["duration_sec"]),
                            gt,
                            (float(p1["clip_start"]), float(p1["clip_end"])),
                            (float(p2["clip_start"]), float(p2["clip_end"])),
                            float(p2["jump_seconds"]),
                        ),
                        unsafe_allow_html=True,
                    )

                    # Biểu đồ đường điểm Qwen3-VL-Reranker Stage-2 theo thời gian
                    tr = bundle["traces"][qid]
                    steps0 = (tr.get("stage2_candidates") or [{}])[0].get("steps") or []
                    if steps0:
                        st.markdown("**Đường cong điểm Qwen3-VL-Reranker Stage-2 theo thời gian (giây):**")
                        chart_data = {
                            "time_s": [round(0.5 * (s["start"] + s["end"]), 1) for s in steps0],
                            "Reranker Logit": [round(float(s["score"]), 3) for s in steps0],
                        }
                        st.line_chart(chart_data, x="time_s", y="Reranker Logit", height=220)


if __name__ == "__main__":
    main()
