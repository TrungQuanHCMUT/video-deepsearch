#!/usr/bin/env python3
"""
End-to-end Benchmark Runner cho Video Deepsearch v1.0.0 (Always-INT8).

Kết nối trực tiếp 3 module lõi trên nhánh `improve` (`v1.0.0`) của repo Big-Data-Club/video-deepsearch:
  - `video_search.v1.int8_engine.UnifiedInt8Stack` (`EmbeddingGemma-2` + `Qwen3-VL-Reranker-2B` + `Kev-4B`)
  - `video_search.v1.cutter` (`active_frames_for_clip`, `has_real_visual_motion`, `cut_span_v1`, `cut_visual_span_v1`)

Hỗ trợ chạy trên cả:
  1) Bộ 16 video EN-VI (`en/`, `vi/`)
  2) Bộ 30+ video bài giảng STEM từ VidChapters-7M (`vidchapters_edu/`)
  3) Bất kỳ bộ nào cùng schema `videos_*.json` & `queries_*.json`

Tự động lưu cache ASR, khung hình, vector index và `stage2_cache.jsonl` để sau này
bạn thử nghiệm `cutter_v2.py` (DP / 1D Refiner) trên CPU trong vài giây mà không cần chạy lại GPU.

Ví dụ:
  # Test nhanh 3 video VidChapters-7M (dùng sẵn phụ đề ASR từ HuggingFace, không cần Groq API):
  python3 run_v1_benchmark.py --repo-dir /content/video-deepsearch \\
      --dataset-dir /content/video_deepsearch_benchmark \\
      --preset vidchapters_edu --asr-mode subs \\
      --video-id vc_001 vc_004 vc_007 \\
      --output /content/drive/MyDrive/video_deepsearch/runs/vc_pilot3

  # Chạy bộ 16 video EN+VI với Groq Whisper Large v3 (đúng chuẩn v1.0.0):
  python3 run_v1_benchmark.py --repo-dir /content/video-deepsearch \\
      --dataset-dir /content/video_deepsearch_benchmark \\
      --preset all_16 --asr-mode groq \\
      --output /content/drive/MyDrive/video_deepsearch/runs/internal_16
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any

import numpy as np


STAGE1_INSTR = (
    "Given a question about a video, retrieve relevant transcript or screen-text passages that answer it."
)
STAGE2_STEP_INSTR = (
    "Given a question about a video, judge whether this local transcript segment and visual frame "
    "belong to the continuous explanation or scene answering it."
)
STAGE2_VIS_INSTR = (
    "Judge whether this video keyframe shows part of the visual scene, diagram, animation, "
    "or slide requested by the viewer query."
)


# ---------------------------------------------------------------------------
# 1. Đọc dataset & chuẩn hóa định dạng chung (hỗ trợ en, vi, vidchapters_edu)
# ---------------------------------------------------------------------------

def load_benchmark_split(
    videos_json: Path,
    queries_json: Path,
    videos_dir: Path,
    subtitles_dir: Path | None = None,
    video_ids: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    videos = json.loads(videos_json.read_text(encoding="utf-8-sig"))
    queries = json.loads(queries_json.read_text(encoding="utf-8-sig"))

    id_filter = set(video_ids) if video_ids else None
    selected_videos = []
    for v in videos:
        vid = v["video_id"]
        if id_filter and vid not in id_filter:
            continue
        mp4 = videos_dir / f"{vid}.mp4"
        v_rec = dict(v)
        v_rec["mp4_path"] = str(mp4)
        v_rec["subtitles_dir"] = str(subtitles_dir) if subtitles_dir else ""
        selected_videos.append(v_rec)

    valid_ids = {v["video_id"] for v in selected_videos}
    selected_queries = [q for q in queries if q["video_id"] in valid_ids]
    return selected_videos, selected_queries


def resolve_preset_splits(dataset_dir: Path, preset: str) -> list[tuple[Path, Path, Path, Path]]:
    if preset == "en":
        return [(dataset_dir / "en/videos_en.json", dataset_dir / "en/queries_en.json",
                 dataset_dir / "en/videos", dataset_dir / "en/subtitles")]
    if preset == "vi":
        return [(dataset_dir / "vi/videos_vi.json", dataset_dir / "vi/queries_vi.json",
                 dataset_dir / "vi/videos", dataset_dir / "vi/subtitles")]
    if preset == "all_16":
        return resolve_preset_splits(dataset_dir, "vi") + resolve_preset_splits(dataset_dir, "en")
    if preset == "vidchapters_edu":
        vc = dataset_dir / "vidchapters_edu"
        return [(vc / "videos_vidchapters_edu.json", vc / "queries_vidchapters_edu.json",
                 vc / "videos", vc / "subtitles")]
    if preset == "vidchapters_edu_dev":
        vc = dataset_dir / "vidchapters_edu_dev"
        return [(vc / "videos_vidchapters_edu_dev.json", vc / "queries_vidchapters_edu_dev.json",
                 vc / "videos", vc / "subtitles")]
    raise ValueError(f"Preset không hỗ trợ: {preset}")


# ---------------------------------------------------------------------------
# 2. Chuẩn bị Media: ASR (Groq Whisper / phụ đề có sẵn) + Trích khung hình
# ---------------------------------------------------------------------------

def _parse_vtt_ts(ts: str) -> float:
    ts = ts.strip().replace(",", ".")
    parts = ts.split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return float(ts)


def load_vtt_segments(vtt_path: Path) -> list[dict[str, Any]]:
    raw = vtt_path.read_text(encoding="utf-8-sig", errors="ignore")
    blocks = re.split(r"\r?\n\r?\n+", raw)
    segs: list[dict[str, Any]] = []
    ts_re = re.compile(r"([0-9:.]+)\s*-->\s*([0-9:.]+)")
    for blk in blocks:
        lines = [l.strip() for l in blk.splitlines() if l.strip()]
        if not lines:
            continue
        ts_idx = next((i for i, l in enumerate(lines) if "-->" in l), None)
        if ts_idx is None:
            continue
        m = ts_re.search(lines[ts_idx])
        if not m:
            continue
        s, e = _parse_vtt_ts(m.group(1)), _parse_vtt_ts(m.group(2))
        txt = " ".join(lines[ts_idx + 1 :])
        txt = re.sub(r"<[^>]+>", "", txt)
        txt = re.sub(r"\s+", " ", txt).strip()
        if not txt or e <= s:
            continue
        if segs and segs[-1]["text"] == txt and abs(segs[-1]["end"] - s) < 1.0:
            segs[-1]["end"] = max(segs[-1]["end"], e)
            continue
        segs.append({"start": round(s, 3), "end": round(e, 3), "text": txt, "words": []})
    return segs


def find_existing_subtitle(vid: str, lang: str, sub_dir: Path) -> Path | None:
    if not sub_dir.is_dir():
        return None
    for cand in [
        sub_dir / f"{vid}.asr.json",
        sub_dir / f"{vid}.{lang}.vtt",
        sub_dir / f"{vid}.{lang}-orig.vtt",
        sub_dir / f"{vid}.en.vtt",
        sub_dir / f"{vid}.vi.vtt",
    ]:
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    return None


def _extract_audio_chunks(mp4_path: Path, work_dir: Path, chunk_sec: int = 600) -> list[tuple[Path, float]]:
    """Tách audio mono 16kHz MP3 thành các đoạn <=10 phút (~5MB/đoạn) để gửi Groq Whisper an toàn."""
    work_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    import cv2

    cap = cv2.VideoCapture(str(mp4_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    dur = (n_frames / fps) if fps > 0 and n_frames > 0 else 0.0
    cap.release()
    if dur <= 0:
        dur = 3600.0

    chunks = []
    offset = 0.0
    idx = 0
    while offset < dur - 0.5:
        out_mp3 = work_dir / f"chunk_{idx:03d}.mp3"
        if not out_mp3.exists() or out_mp3.stat().st_size < 1000:
            cmd = [
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-ss", str(offset), "-t", str(chunk_sec),
                "-i", str(mp4_path),
                "-vn", "-ac", "1", "-ar", "16000", "-b:a", "48k",
                str(out_mp3),
            ]
            subprocess.run(cmd, check=True)
        if out_mp3.exists() and out_mp3.stat().st_size > 500:
            chunks.append((out_mp3, offset))
        offset += chunk_sec
        idx += 1
        if offset >= dur:
            break
    return chunks


def transcribe_groq_word_level(mp4_path: Path, lang: str, tmp_dir: Path) -> list[dict[str, Any]]:
    from groq import Groq

    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Thiếu GROQ_API_KEY trong biến môi trường. Hãy đặt GROQ_API_KEY hoặc dùng --asr-mode subs."
        )
    client = Groq(api_key=api_key)
    chunks = _extract_audio_chunks(mp4_path, tmp_dir, chunk_sec=600)

    all_words: list[dict[str, Any]] = []
    all_segs: list[dict[str, Any]] = []
    for chunk_path, offset in chunks:
        with chunk_path.open("rb") as f:
            resp = client.audio.transcriptions.create(
                file=(chunk_path.name, f.read()),
                model="whisper-large-v3",
                temperature=0.0,
                response_format="verbose_json",
                timestamp_granularities=["word", "segment"],
                language=lang if lang in ("en", "vi") else None,
            )
        words = getattr(resp, "words", None) or (resp.model_dump().get("words") if hasattr(resp, "model_dump") else [])
        segs = getattr(resp, "segments", None) or (resp.model_dump().get("segments") if hasattr(resp, "model_dump") else [])
        if words:
            for w in words:
                wt = (w["word"] if isinstance(w, dict) else w.word).strip()
                ws = float(w["start"] if isinstance(w, dict) else w.start) + offset
                we = float(w["end"] if isinstance(w, dict) else w.end) + offset
                if wt:
                    all_words.append({"word": wt, "start": round(ws, 3), "end": round(we, 3)})
        elif segs:
            for s in segs:
                st = (s["text"] if isinstance(s, dict) else s.text).strip()
                ss = float(s["start"] if isinstance(s, dict) else s.start) + offset
                se = float(s["end"] if isinstance(s, dict) else s.end) + offset
                if st:
                    all_segs.append({"start": round(ss, 3), "end": round(se, 3), "text": st, "words": []})

    if all_words:
        return group_words_into_lines(all_words)
    return all_segs


def group_words_into_lines(
    words: list[dict[str, Any]],
    pause_thr: float = 0.75,
    max_words: int = 18,
    max_dur: float = 8.0,
) -> list[dict[str, Any]]:
    """Gom từ có timestamp thành dòng phụ đề dựa theo dấu câu và khoảng lặng."""
    lines: list[dict[str, Any]] = []
    buf: list[dict[str, Any]] = []

    def flush():
        if not buf:
            return
        text = " ".join(w["word"] for w in buf).strip()
        lines.append({
            "start": round(float(buf[0]["start"]), 3),
            "end": round(float(buf[-1]["end"]), 3),
            "text": text,
            "words": list(buf),
        })
        buf.clear()

    for w in words:
        if buf:
            gap = float(w["start"]) - float(buf[-1]["end"])
            span = float(w["end"]) - float(buf[0]["start"])
            prev_punct = buf[-1]["word"].endswith((".", "?", "!"))
            if gap >= pause_thr or prev_punct or len(buf) >= max_words or span >= max_dur:
                flush()
        buf.append(w)
    flush()
    return lines


def normalize_natural_lines(
    raw_segs: list[dict[str, Any]],
    min_dur: float = 2.0,
    max_words: int = 32,
    max_dur: float = 12.5,
) -> list[dict[str, Any]]:
    """Giu nguyen cau tu nhien cua Whisper (~6-8s/dong giong v1.0.0), chi gop manh qua ngan va tach doan qua dai."""
    split_segs: list[dict[str, Any]] = []
    for seg in raw_segs:
        words = seg.get("words") or []
        dur = float(seg["end"]) - float(seg["start"])
        if words and (len(words) > max_words or dur > max_dur):
            split_segs.extend(
                group_words_into_lines(words, pause_thr=1.0, max_words=max_words, max_dur=max_dur)
            )
        else:
            split_segs.append(seg)

    merged: list[dict[str, Any]] = []
    for seg in split_segs:
        if merged:
            prev = merged[-1]
            gap = float(seg["start"]) - float(prev["end"])
            prev_dur = float(prev["end"]) - float(prev["start"])
            cur_dur = float(seg["end"]) - float(seg["start"])
            comb_dur = float(seg["end"]) - float(prev["start"])
            comb_words = len((prev.get("words") or prev["text"].split())) + len((seg.get("words") or seg["text"].split()))
            if (prev_dur < min_dur or cur_dur < min_dur) and gap < 1.2 and comb_dur <= max_dur and comb_words <= max_words:
                prev["end"] = round(float(seg["end"]), 3)
                prev["text"] = (prev["text"] + " " + seg["text"]).strip()
                if prev.get("words") and seg.get("words"):
                    prev["words"] = list(prev["words"]) + list(seg["words"])
                continue
        merged.append(dict(seg))
    return merged


def transcribe_local_whisper_word_level(
    mp4_path: Path,
    lang: str,
    model_name: str = "large-v3",
    line_style: str = "natural",
) -> list[dict[str, Any]]:
    """ASR chay 100% offline tren GPU (uu tien faster-whisper large-v3, fallback sang openai-whisper)."""
    import gc, torch

    all_words: list[dict[str, Any]] = []
    all_segs: list[dict[str, Any]] = []
    lang_arg = lang if lang in ("en", "vi") else None

    try:
        from faster_whisper import WhisperModel

        model = WhisperModel(model_name, device="cuda", compute_type="float16")
        segments, _ = model.transcribe(
            str(mp4_path),
            language=lang_arg,
            beam_size=5,
            word_timestamps=True,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        for seg in segments:
            seg_words: list[dict[str, Any]] = []
            if seg.words:
                for w in seg.words:
                    wt = (w.word or "").strip()
                    if wt:
                        rec_w = {"word": wt, "start": round(float(w.start), 3), "end": round(float(w.end), 3)}
                        all_words.append(rec_w)
                        seg_words.append(rec_w)
            st = (seg.text or "").strip()
            if st:
                ss = float(seg_words[0]["start"]) if seg_words else float(seg.start)
                se = float(seg_words[-1]["end"]) if seg_words else float(seg.end)
                if se > ss:
                    all_segs.append({"start": round(ss, 3), "end": round(se, 3), "text": st, "words": seg_words})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"  [WARN] faster-whisper gap loi ({e}), tu dong chuyen sang openai-whisper thuan PyTorch...")
        import whisper

        oa_name = "turbo" if "turbo" in model_name else model_name
        model = whisper.load_model(oa_name, device="cuda")
        res = model.transcribe(
            str(mp4_path),
            language=lang_arg,
            word_timestamps=True,
            condition_on_previous_text=False,
            fp16=True,
        )
        for seg in res.get("segments", []):
            ws = seg.get("words") or []
            seg_words = []
            for w in ws:
                wt = str(w.get("word") or "").strip()
                if wt:
                    rec_w = {"word": wt, "start": round(float(w["start"]), 3), "end": round(float(w["end"]), 3)}
                    all_words.append(rec_w)
                    seg_words.append(rec_w)
            st = str(seg.get("text") or "").strip()
            if st:
                ss = float(seg_words[0]["start"]) if seg_words else float(seg["start"])
                se = float(seg_words[-1]["end"]) if seg_words else float(seg["end"])
                if se > ss:
                    all_segs.append({"start": round(ss, 3), "end": round(se, 3), "text": st, "words": seg_words})
        del model
        gc.collect()
        torch.cuda.empty_cache()

    if line_style == "natural" and all_segs:
        return normalize_natural_lines(all_segs)
    if all_words:
        return group_words_into_lines(all_words)
    return all_segs


def get_or_build_lines(
    video: dict[str, Any],
    asr_mode: str,
    cache_dir: Path,
    whisper_model: str = "large-v3",
    line_style: str = "natural",
) -> list[dict[str, Any]]:
    vid = video["video_id"]
    asr_cache = cache_dir / "asr" / f"{vid}.json"
    asr_cache.parent.mkdir(parents=True, exist_ok=True)
    if asr_cache.is_file() and asr_cache.stat().st_size > 10:
        return json.loads(asr_cache.read_text(encoding="utf-8"))

    sub_dir = Path(video["subtitles_dir"]) if video.get("subtitles_dir") else Path("")
    existing_sub = find_existing_subtitle(vid, video.get("language", "en"), sub_dir)

    lines: list[dict[str, Any]] = []
    if asr_mode == "local_whisper":
        mp4_path = Path(video["mp4_path"])
        if not mp4_path.is_file():
            raise FileNotFoundError(f"[{vid}] Thiếu file MP4: {mp4_path}")
        lines = transcribe_local_whisper_word_level(
            mp4_path, video.get("language", "en"), model_name=whisper_model, line_style=line_style
        )
    elif asr_mode == "subs" or (asr_mode == "auto" and existing_sub is not None and not os.environ.get("GROQ_API_KEY")):
        if existing_sub is None:
            raise FileNotFoundError(
                f"[{vid}] Không tìm thấy file phụ đề trong {sub_dir} (chế độ --asr-mode {asr_mode})."
            )
        if existing_sub.suffix == ".json":
            raw = json.loads(existing_sub.read_text(encoding="utf-8"))
            for seg in raw:
                txt = str(seg.get("text") or "").strip()
                s, e = float(seg["start"]), float(seg["end"])
                if txt and e > s:
                    lines.append({"start": round(s, 3), "end": round(e, 3), "text": txt, "words": seg.get("words") or []})
        else:
            lines = load_vtt_segments(existing_sub)
    else:
        mp4_path = Path(video["mp4_path"])
        if not mp4_path.is_file():
            raise FileNotFoundError(f"[{vid}] Thiếu file MP4: {mp4_path}")
        lines = transcribe_groq_word_level(mp4_path, video.get("language", "en"), cache_dir / "tmp_audio" / vid)

    # Đảm bảo mỗi dòng có lời ước lượng words nếu chỉ có segment-level subtitle
    for ln in lines:
        if not ln.get("words"):
            toks = ln["text"].split()
            if toks:
                dt = max(0.05, (ln["end"] - ln["start"]) / len(toks))
                ln["words"] = [
                    {"word": w, "start": round(ln["start"] + i * dt, 3), "end": round(ln["start"] + (i + 1) * dt, 3)}
                    for i, w in enumerate(toks)
                ]

    asr_cache.write_text(json.dumps(lines, ensure_ascii=False, indent=2), encoding="utf-8")
    return lines


def get_or_extract_frames(
    video: dict[str, Any],
    cache_dir: Path,
    sample_step_sec: float = 2.0,
    change_thr: float = 0.045,
    max_gap_sec: float = 15.0,
    shared_frames_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Trích khung hình đại diện kèm chỉ số visual change ratio (0..1) giống v1.0.0."""
    vid = video["video_id"]
    if shared_frames_dir is not None:
        s_manifest = shared_frames_dir / vid / "frames_manifest.json"
        if s_manifest.is_file() and s_manifest.stat().st_size > 10:
            recs = json.loads(s_manifest.read_text(encoding="utf-8"))
            if recs and Path(recs[0]["path"]).is_file():
                return recs
    fdir = cache_dir / "frames" / vid
    manifest = fdir / "frames_manifest.json"
    if manifest.is_file() and manifest.stat().st_size > 10:
        recs = json.loads(manifest.read_text(encoding="utf-8"))
        if recs and Path(recs[0]["path"]).is_file():
            return recs

    mp4_path = Path(video["mp4_path"])
    if not mp4_path.is_file():
        raise FileNotFoundError(f"[{vid}] Thiếu file MP4: {mp4_path}")

    fdir.mkdir(parents=True, exist_ok=True)
    import cv2

    cap = cv2.VideoCapture(str(mp4_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if not math.isfinite(fps) or fps <= 0:
        cap.release()
        raise RuntimeError(f"[{vid}] Không đọc được FPS từ {mp4_path}")

    step_frames = max(1, int(round(fps * sample_step_sec)))
    records: list[dict[str, Any]] = []
    prev_small: np.ndarray | None = None
    last_saved_t = -1e9

    frame_idx = 0
    while frame_idx < n_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        t = round(frame_idx / fps, 3)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

        if prev_small is None:
            chg = 1.0
        else:
            chg = float(np.mean(np.abs(small - prev_small)))

        if prev_small is None or chg >= change_thr or (t - last_saved_t) >= max_gap_sec:
            h, w = bgr.shape[:2]
            if w > 960:
                nh = int(round(h * 960.0 / w))
                bgr_save = cv2.resize(bgr, (960, nh), interpolation=cv2.INTER_AREA)
            else:
                bgr_save = bgr
            fpath = fdir / f"f_{len(records):04d}_{int(t):05d}s.jpg"
            cv2.imwrite(str(fpath), bgr_save, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            records.append({"idx": len(records), "t": t, "path": str(fpath.resolve()), "change": round(chg, 4)})
            prev_small = small
            last_saved_t = t

        frame_idx += step_frames

    cap.release()
    manifest.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return records


# ---------------------------------------------------------------------------
# 3. Xây cửa sổ 15x3 + Lập chỉ mục EmbeddingGemma-2 INT8 (lưu cache .npz)
# ---------------------------------------------------------------------------

def build_windows(lines: list[dict[str, Any]], frames: list[dict[str, Any]], duration_sec: float) -> tuple[list[dict], list[dict]]:
    # Nếu video không có phụ đề (hiếm), fallback chia cửa sổ 15s theo khung hình
    if not lines:
        lines = [
            {"start": float(f["t"]), "end": min(duration_sec, float(f["t"]) + 10.0), "text": "", "words": []}
            for f in frames
        ]

    def nearest_frame_idx(t: float) -> int:
        return min(range(len(frames)), key=lambda i: abs(float(frames[i]["t"]) - t))

    def frame_idxs_in_span(s: float, e: float) -> list[int]:
        idxs = [i for i, f in enumerate(frames) if s - 1.0 <= float(f["t"]) <= e + 1.0]
        if not idxs:
            idxs = [nearest_frame_idx(0.5 * (s + e))]
        return idxs

    # Coarse windows: 15 lines, stride 10 (overlap 5)
    coarse: list[dict] = []
    n = len(lines)
    i = 0
    while i < n:
        j = min(n, i + 15)
        s = float(lines[i]["start"])
        e = float(lines[j - 1]["end"])
        fidxs = frame_idxs_in_span(s, e)
        # Chọn tối đa 8 ảnh trải đều cho cửa sổ coarse
        if len(fidxs) > 8:
            pick = [fidxs[int(round(k * (len(fidxs) - 1) / 7.0))] for k in range(8)]
        else:
            pick = fidxs
        coarse.append({
            "win_id": len(coarse),
            "line_start": i,
            "line_end": j,
            "start": s,
            "end": e,
            "text": " ".join(ln["text"] for ln in lines[i:j]).strip(),
            "frame_idxs": pick,
            "mid_frame_idx": nearest_frame_idx(0.5 * (s + e)),
        })
        if j >= n:
            break
        i += 10

    # Mini-clips: 3 lines, stride 2 (overlap 1)
    mini: list[dict] = []
    i = 0
    while i < n:
        j = min(n, i + 3)
        s = float(lines[i]["start"])
        e = float(lines[j - 1]["end"])
        mid_f = nearest_frame_idx(0.5 * (s + e))
        mini.append({
            "clip_id": len(mini),
            "line_start": i,
            "line_end": j,
            "start": s,
            "end": e,
            "text": " ".join(ln["text"] for ln in lines[i:j]).strip(),
            "mid_frame_idx": mid_f,
            "midpoint": round(0.5 * (float(lines[(i + j - 1) // 2]["start"]) + float(lines[(i + j - 1) // 2]["end"])), 3),
        })
        if j >= n:
            break
        i += 2

    return coarse, mini


def _safe_encode_multimodal(embedder, docs_multi: list[Any], docs_single: list[Any], is_big: bool) -> np.ndarray:
    fn = embedder.encode_big_docs if is_big else embedder.encode_small_docs
    try:
        return fn(docs_multi)
    except Exception:
        try:
            return fn(docs_single)
        except Exception:
            texts = [d["text"] if isinstance(d, dict) else str(d) for d in docs_single]
            return embedder.encode_lines(texts)


def get_or_build_video_index(
    video: dict[str, Any],
    lines: list[dict[str, Any]],
    frames: list[dict[str, Any]],
    coarse: list[dict[str, Any]],
    mini: list[dict[str, Any]],
    gemma,
    cache_dir: Path,
) -> dict[str, np.ndarray]:
    vid = video["video_id"]
    idx_path = cache_dir / "index" / f"{vid}.npz"
    idx_path.parent.mkdir(parents=True, exist_ok=True)
    if idx_path.is_file():
        z = np.load(idx_path)
        if (
            len(z["line_emb"]) == len(lines)
            and len(z["frame_emb"]) == len(frames)
            and len(z["coarse_emb"]) == len(coarse)
            and len(z["mini_emb"]) == len(mini)
        ):
            return {k: z[k] for k in z.files}

    line_emb = gemma.encode_lines([ln["text"] or " " for ln in lines])
    frame_emb = gemma.encode_frames([f["path"] for f in frames])

    big_multi = [
        {"text": w["text"] or " ", "image": [frames[k]["path"] for k in w["frame_idxs"]]}
        for w in coarse
    ]
    big_single = [
        {"text": w["text"] or " ", "image": frames[w["mid_frame_idx"]]["path"]}
        for w in coarse
    ]
    coarse_emb = _safe_encode_multimodal(gemma, big_multi, big_single, is_big=True)

    small_single = [
        {"text": c["text"] or " ", "image": frames[c["mid_frame_idx"]]["path"]}
        for c in mini
    ]
    mini_emb = _safe_encode_multimodal(gemma, small_single, small_single, is_big=False)

    np.savez(
        idx_path,
        line_emb=line_emb,
        frame_emb=frame_emb,
        coarse_emb=coarse_emb,
        mini_emb=mini_emb,
    )
    return {"line_emb": line_emb, "frame_emb": frame_emb, "coarse_emb": coarse_emb, "mini_emb": mini_emb}


# ---------------------------------------------------------------------------
# 4. Pipeline truy vấn v1.0.0: Soft Route -> Shortlist 15 -> Stage-1 -> Jump -> Stage-2
# ---------------------------------------------------------------------------

def _map_time_to_coarse(t: float, coarse: list[dict]) -> list[int]:
    hits = [w["win_id"] for w in coarse if w["start"] - 0.5 <= t <= w["end"] + 0.5]
    if hits:
        return hits
    nearest = min(range(len(coarse)), key=lambda i: abs(0.5 * (coarse[i]["start"] + coarse[i]["end"]) - t))
    return [nearest]


def _kev_speech_jump(kev, video_title: str, lang: str, query_text: str, lines: list[dict], clip: dict) -> tuple[float, str]:
    sub_lines = lines[clip["line_start"] : clip["line_end"]]
    if not sub_lines:
        return float(clip["midpoint"]), "midpoint"

    # Bước 1: chọn dòng phụ đề chứa câu trả lời
    line_opts = [f"[{ln['start']:.1f}s-{ln['end']:.1f}s] {ln['text']}" for ln in sub_lines]
    if len(line_opts) == 1:
        chosen_ln = sub_lines[0]
    else:
        state = f"Video: {video_title}\nLanguage: {lang}\nViewer query: {query_text}\n"
        rec = {
            "state": state,
            "questions": [{
                "instr": "Pick the exact subtitle line where the speaker begins answering the viewer query.",
                "options": line_opts,
                "label": 0,
            }],
        }
        try:
            probs = kev.probs(rec, max_state=2048, max_branch=4096, strict=False)[0]
            best_i = int(np.argmax(probs))
            if float(probs[best_i]) < 0.45:
                return float(clip["midpoint"]), "midpoint"
            chosen_ln = sub_lines[best_i]
        except Exception:
            return float(clip["midpoint"]), "midpoint"

    # Bước 2: chọn từ đầu tiên của cụm trả lời trong dòng đó
    words = chosen_ln.get("words") or []
    if len(words) < 2:
        return round(0.5 * (chosen_ln["start"] + chosen_ln["end"]), 2), "midpoint"
    words = words[:32]
    word_opts = [f"{w['word']} ({w['start']:.2f}s)" for w in words]
    state2 = (
        f"Video: {video_title}\nLanguage: {lang}\nViewer query: {query_text}\n"
        f"Subtitle line: {chosen_ln['text']}\n"
    )
    rec2 = {
        "state": state2,
        "questions": [{
            "instr": "Pick the first word where the exact answer or requested concept starts.",
            "options": word_opts,
            "label": 0,
        }],
    }
    try:
        wprobs = kev.probs(rec2, max_state=2048, max_branch=4096, strict=False)[0]
        wi = int(np.argmax(wprobs))
        if float(wprobs[wi]) < 0.25:
            return round(0.5 * (chosen_ln["start"] + chosen_ln["end"]), 2), "midpoint"
        return round(float(words[wi]["start"]), 2), "word"
    except Exception:
        return float(clip["midpoint"]), "midpoint"


def run_single_query_v1(
    stack,
    cutter_mod,
    video: dict[str, Any],
    lines: list[dict[str, Any]],
    frames: list[dict[str, Any]],
    coarse: list[dict[str, Any]],
    mini: list[dict[str, Any]],
    embs: dict[str, np.ndarray],
    query: dict[str, Any],
    save_stage2_trace: bool = True,
    cutter_version: str = "v2",
    route_screen_thr: float = 0.80,
    stage2_unit: str = "mini",
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    t0 = time.perf_counter()
    qtext = query["query"]
    qlang = query.get("query_lang", video.get("language", "en"))
    dur = float(video["duration_sec"])
    video_obj = {"frames": frames}

    # --- Step 2: Unified EmbeddingGemma-2 search ---
    q_vec = stack.gemma.encode_queries([qtext])[0]
    line_sims = embs["line_emb"] @ q_vec
    frame_sims = embs["frame_emb"] @ q_vec
    coarse_sims = embs["coarse_emb"] @ q_vec
    mini_sims = embs["mini_emb"] @ q_vec

    top_lines = np.argsort(-line_sims)[:20].tolist()
    top_frames = np.argsort(-frame_sims)[:20].tolist()

    # --- Step 3: Kev-4B prior-calibrated soft routing & passage merging ---
    p_speech_raw, p_screen_raw = stack.kev.route_query(video["title"], qlang, qtext)
    eps = 1e-6
    thr_logit = math.log(max(eps, route_screen_thr) / max(eps, 1.0 - route_screen_thr))
    scr_logit = math.log(max(eps, p_screen_raw) / max(eps, 1.0 - p_screen_raw)) - thr_logit
    p_screen_cal = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, scr_logit))))
    p_speech_cal = 1.0 - p_screen_cal
    w_speech = 0.20 + 0.60 * p_speech_cal
    w_screen = 0.20 + 0.60 * p_screen_cal
    p_speech, p_screen = p_speech_raw, p_screen_raw
    route = "screen" if p_screen_raw >= route_screen_thr else "speech"

    rrf = defaultdict(float)
    for rank, li in enumerate(top_lines, start=1):
        t_mid = 0.5 * (float(lines[li]["start"]) + float(lines[li]["end"]))
        for wid in _map_time_to_coarse(t_mid, coarse):
            rrf[wid] += w_speech / (5.0 + rank)
    for rank, fi in enumerate(top_frames, start=1):
        t_f = float(frames[fi]["t"])
        for wid in _map_time_to_coarse(t_f, coarse):
            rrf[wid] += w_screen / (5.0 + rank)

    # Tie-breaker bằng joint EmbeddingGemma-2 rank trên coarse windows
    coarse_order = np.argsort(-coarse_sims).tolist()
    joint_rank = {wid: r for r, wid in enumerate(coarse_order, start=1)}
    for wid in range(len(coarse)):
        rrf[wid] += 0.15 / (5.0 + joint_rank[wid])

    ranked_wids = sorted(range(len(coarse)), key=lambda wid: (-rrf[wid], joint_rank[wid]))

    # Gộp tối đa 3 coarse windows kề nhau thành tối đa 5 passages
    passages: list[dict[str, Any]] = []
    used_wids: set[int] = set()
    for wid in ranked_wids:
        if wid in used_wids:
            continue
        group = [wid]
        used_wids.add(wid)
        for cand in ranked_wids:
            if len(group) >= 3:
                break
            if cand in used_wids:
                continue
            if any(abs(cand - g) <= 1 for g in group):
                group.append(cand)
                used_wids.add(cand)
        group.sort()
        passages.append({
            "wids": group,
            "start": float(coarse[group[0]]["start"]),
            "end": float(coarse[group[-1]]["end"]),
            "score": max(rrf[g] for g in group),
        })
        if len(passages) >= 5:
            break

    # Chọn 15 mini-clips không trùng nhau (tối thiểu 1 clip/passage)
    selected_cids: list[int] = []
    seen_cids: set[int] = set()
    passage_cids: list[list[int]] = []
    for p in passages:
        cids = [
            c["clip_id"] for c in mini
            if not (c["end"] < p["start"] - 0.5 or c["start"] > p["end"] + 0.5)
        ]
        cids.sort(key=lambda cid: -float(mini_sims[cid]))
        passage_cids.append(cids)
        for cid in cids:
            if cid not in seen_cids:
                seen_cids.add(cid)
                selected_cids.append(cid)
                break

    # Lấp đầy tới 15 mini-clips theo điểm mini_sims trong các passages (rồi toàn video)
    pool = []
    for cids in passage_cids:
        pool.extend(cids)
    pool.sort(key=lambda cid: -float(mini_sims[cid]))
    for cid in pool + np.argsort(-mini_sims).tolist():
        if len(selected_cids) >= 15:
            break
        if cid not in seen_cids:
            seen_cids.add(cid)
            selected_cids.append(cid)

    # --- Step 4: Stage-1 2x2 motion-strip blend ---
    single_items = []
    strip_items = []
    strip_positions = []
    clip_objs = [mini[cid] for cid in selected_cids]

    for pos, c in enumerate(clip_objs):
        doc_txt = f"[{c['start']:.1f}s - {c['end']:.1f}s] {c['text']}"
        single_img = frames[c["mid_frame_idx"]]["path"]
        single_items.append((STAGE1_INSTR, qtext, single_img, doc_txt))

        uniq_frames = cutter_mod.active_frames_for_clip(video_obj, c["start"], c["end"], c["mid_frame_idx"])
        if cutter_mod.has_real_visual_motion(uniq_frames, change_thr=0.10):
            strip_items.append((STAGE1_INSTR, qtext, ("hires_strip", uniq_frames), doc_txt))
            strip_positions.append(pos)

    single_scores = stack.reranker.score_batch(single_items, batch_size=12)
    blended_scores = list(single_scores)
    if strip_items:
        strip_scores = stack.reranker.score_batch(strip_items, batch_size=6)
        for pos, sc in zip(strip_positions, strip_scores):
            blended_scores[pos] = 0.5 * blended_scores[pos] + 0.5 * sc

    ranked_stage1 = sorted(
        zip(selected_cids, blended_scores, single_scores),
        key=lambda x: -x[1],
    )
    win_cid, win_s1_score, _ = ranked_stage1[0]
    win_clip = mini[win_cid]

    # --- Step 5: Exact first jump (`jump_seconds`) ---
    midpoint_sec = round(float(win_clip["midpoint"]), 2)
    if route == "speech":
        jump_sec, seek_source = _kev_speech_jump(stack.kev, video["title"], qlang, qtext, lines, win_clip)
    else:
        win_frames = cutter_mod.active_frames_for_clip(video_obj, win_clip["start"], win_clip["end"], win_clip["mid_frame_idx"])
        f_scores = stack.reranker.score_screen_frames(qtext, win_frames, batch_size=12)
        if f_scores and max(f_scores) > 0.0:
            bi = int(np.argmax(f_scores))
            jump_sec = round(float(win_frames[bi]["t"]), 2)
            seek_source = "frame"
        else:
            jump_sec = midpoint_sec
            seek_source = "midpoint"
    jump_sec = round(min(dur, max(0.0, jump_sec)), 2)

    # --- Step 6: Stage-2 paragraph & visual cutter trên Top-4 distinct passages ---
    distinct_clips: list[tuple[int, float]] = []
    for cid, sc, _ in ranked_stage1:
        c = mini[cid]
        if all(abs(0.5 * (c["start"] + c["end"]) - 0.5 * (mini[d]["start"] + mini[d]["end"])) >= 20.0 for d, _ in distinct_clips):
            distinct_clips.append((cid, sc))
        if len(distinct_clips) >= 4:
            break

    if cutter_version == "v2":
        _sdir = str(Path(__file__).resolve().parent)
        if _sdir not in sys.path:
            sys.path.insert(0, _sdir)
        from cutter_v2 import (
            DEFAULT_C2F_SPEC,
            DEFAULT_W8A16_PB_SPEC,
            cut_span_v2_live,
            refine_left_edge_c2f,
            select_c2f_left_line_idxs,
        )

    # Tinh san bien ngu nghia toan video tu EmbeddingGemma-2 (0ms them GPU!) de cutter_v2 dung truc tiep
    mini_emb = embs["mini_emb"]
    adj_sims = [1.0]
    if len(mini_emb) > 1:
        dots = np.sum(mini_emb[1:] * mini_emb[:-1], axis=1)
        adj_sims.extend(round(float(x), 4) for x in dots)
    global_mini = [
        {
            "s": round(float(c["start"]), 2),
            "e": round(float(c["end"]), 2),
            "qsim": round(float(mini_sims[k]), 4),
            "asim": adj_sims[k],
        }
        for k, c in enumerate(mini)
    ]
    global_line: list[dict[str, Any]] | None = None
    if stage2_unit in ("line", "c2f") and lines:
        line_emb = embs["line_emb"]
        l_adj = [1.0]
        if len(line_emb) > 1:
            ldots = np.sum(line_emb[1:] * line_emb[:-1], axis=1)
            l_adj.extend(round(float(x), 4) for x in ldots)
        global_line = [
            {
                "s": round(float(ln["start"]), 2),
                "e": round(float(ln["end"]), 2),
                "qsim": round(float(line_sims[k]), 4),
                "asim": l_adj[k],
            }
            for k, ln in enumerate(lines)
        ]

    is_broad = len(qtext.strip().split()) <= 3
    moments: list[dict[str, Any]] = []
    stage2_trace_entries = []
    v2_rerank_rows: list[dict[str, Any]] = []

    for rank_idx, (cid, s1_sc) in enumerate(distinct_clips):
        c = mini[cid]
        anchor_t = jump_sec if rank_idx == 0 else float(c["midpoint"])

        if cutter_version == "v2":
            # v2.0 bỏ hoàn toàn luật cứng đếm số từ `<=3 từ`, mở cửa sổ bất đối xứng sư phạm [-50s, +75s]
            if rank_idx == 0:
                win_l, win_r = max(0.0, anchor_t - 50.0), min(dur, anchor_t + 75.0)
            else:
                win_l, win_r = max(0.0, anchor_t - 40.0), min(dur, anchor_t + 60.0)
        elif is_broad:
            win_l, win_r = max(0.0, anchor_t - 90.0), min(dur, anchor_t + 90.0)
        elif rank_idx == 0:
            win_l, win_r = max(0.0, anchor_t - 42.0), min(dur, anchor_t + 46.0)
        else:
            win_l, win_r = max(0.0, anchor_t - 32.0), min(dur, anchor_t + 36.0)

        # Kiểm tra nhánh cắt theo keyframe hình ảnh (Fix #3)
        nearby_frames = [f for f in frames if max(0.0, anchor_t - 65.0) <= float(f["t"]) <= min(dur, anchor_t + 65.0)]
        use_visual_cut = (p_screen >= 0.85 and len(nearby_frames) >= 3) or (p_screen >= 0.80 and len(nearby_frames) >= 6)

        if use_visual_cut:
            v_items = []
            vsteps = []
            for fi_idx, fr in enumerate(nearby_frames):
                ft = float(fr["t"])
                fe = float(nearby_frames[fi_idx + 1]["t"]) if fi_idx + 1 < len(nearby_frames) else min(dur, ft + 6.0)
                fe = min(dur, max(ft + 1.5, fe))
                v_items.append((STAGE2_VIS_INSTR, qtext, fr["path"], f"Frame at {ft:.1f}s"))
                vsteps.append({
                    "start": ft,
                    "end": fe,
                    "change": float(fr.get("change", 0.0)),
                    "is_core": (c["start"] - 1.0 <= ft <= c["end"] + 1.0),
                })
            v_scores = stack.reranker.score_batch(v_items, batch_size=12)
            for st, sc_val in zip(vsteps, v_scores):
                st["score"] = float(sc_val)
            cs_v1, ce_v1 = cutter_mod.cut_visual_span_v1(vsteps, c["start"], c["end"], anchor_t)
            cs, ce = (
                cut_span_v2_live(vsteps, anchor_t, dur, c["start"], c["end"], global_mini=global_mini)
                if cutter_version == "v2"
                else (cs_v1, ce_v1)
            )
            cut_mode = "visual"
            steps_for_cache = vsteps
            c2f_left_steps: list[dict[str, Any]] | None = None
            v2_cut_coarse: list[float] | None = None
        else:
            s_items = []
            steps = []
            c2f_left_steps = None
            v2_cut_coarse = None
            if stage2_unit == "line" and lines:
                core_s = int(c["line_start"])
                core_e = int(c["line_end"])
                local_lidxs = [
                    li for li, ln in enumerate(lines)
                    if (float(ln["end"]) >= win_l and float(ln["start"]) <= win_r) or (core_s <= li < core_e)
                ]
                # Chấm từng dòng phụ đề rời rạc (1-line, không overlap) để tránh overlap score-bleeding & bật pause-aware
                for li in local_lidxs:
                    ln = lines[li]
                    ls = float(ln["start"])
                    le = float(ln["end"])
                    mid = 0.5 * (ls + le)
                    f_ref = min(frames, key=lambda f: abs(float(f["t"]) - mid))
                    f_in = [f for f in frames if ls - 0.5 <= float(f["t"]) <= le + 0.5]
                    vis_chg = max((float(f.get("change", 0.0)) for f in f_in), default=float(f_ref.get("change", 0.0)))
                    s_items.append((STAGE2_STEP_INSTR, qtext, f_ref["path"], f"[{ls:.1f}s-{le:.1f}s] {ln['text']}"))
                    steps.append({
                        "start": ls,
                        "end": le,
                        "change": vis_chg,
                        "is_core": (core_s <= li < core_e),
                    })
            else:
                local_cids = [
                    mc["clip_id"] for mc in mini
                    if mc["end"] >= win_l and mc["start"] <= win_r
                ]
                # Chấm từng bước mini-clip (3-line, stride 2) trong cửa sổ cục bộ
                for lcid in local_cids:
                    mc = mini[lcid]
                    f_ref = frames[mc["mid_frame_idx"]]
                    s_items.append((STAGE2_STEP_INSTR, qtext, f_ref["path"], f"[{mc['start']:.1f}s-{mc['end']:.1f}s] {mc['text']}"))
                    steps.append({
                        "start": float(mc["start"]),
                        "end": float(mc["end"]),
                        "change": float(f_ref.get("change", 0.0)),
                        "is_core": (lcid == cid),
                    })
            s_scores = stack.reranker.score_batch(s_items, batch_size=12) if s_items else []
            for st, sc_val in zip(steps, s_scores):
                st["score"] = float(sc_val)
            cs_v1, ce_v1 = cutter_mod.cut_span_v1(steps, anchor_t, qtext)
            cs, ce = (
                cut_span_v2_live(steps, anchor_t, dur, c["start"], c["end"], global_mini=global_mini)
                if cutter_version == "v2"
                else (cs_v1, ce_v1)
            )
            # Coarse-to-Fine Left-Boundary Refinement: chỉ chấm thêm ~4.5 dòng 1-line ngay mép trái (+0.25s/câu)
            if stage2_unit == "c2f" and cutter_version == "v2" and lines:
                v2_cut_coarse = [round(max(0.0, min(dur - 1.0, cs)), 3), round(max(cs + 1.0, min(dur, ce)), 3)]
                left_lidxs = select_c2f_left_line_idxs(
                    lines, cs, anchor_t, max_trim_l=float(DEFAULT_C2F_SPEC["max_trim_l"])
                )
                if left_lidxs:
                    c2f_items = []
                    c2f_left_steps = []
                    for li in left_lidxs:
                        ln = lines[li]
                        ls = float(ln["start"])
                        le = float(ln["end"])
                        mid = 0.5 * (ls + le)
                        f_ref = min(frames, key=lambda f: abs(float(f["t"]) - mid))
                        nxt_s = float(lines[li + 1]["start"]) if li + 1 < len(lines) else le
                        c2f_items.append((STAGE2_STEP_INSTR, qtext, f_ref["path"], f"[{ls:.1f}s-{le:.1f}s] {ln['text']}"))
                        c2f_left_steps.append({
                            "line_idx": li,
                            "start": ls,
                            "end": le,
                            "next_start": nxt_s,
                        })
                    c2f_scores = stack.reranker.score_batch(c2f_items, batch_size=12)
                    for st, sc_val in zip(c2f_left_steps, c2f_scores):
                        st["score"] = float(sc_val)
                    cs = refine_left_edge_c2f(cs, ce, anchor_t, c2f_left_steps, c2f_spec=DEFAULT_C2F_SPEC)
            cut_mode = "paragraph"
            steps_for_cache = steps

        cs = round(max(0.0, min(dur - 1.0, cs)), 3)
        ce = round(max(cs + 1.0, min(dur, ce)), 3)
        cs_v1 = round(max(0.0, min(dur - 1.0, cs_v1)), 3)
        ce_v1 = round(max(cs_v1 + 1.0, min(dur, ce_v1)), 3)
        moments.append({
            "start": cs,
            "end": ce,
            "rank_score": round(float(s1_sc) + (10.0 if rank_idx == 0 else 0.0), 5),
        })
        if cutter_version == "v2":
            sv = sorted((float(x["score"]) for x in steps_for_cache), reverse=True)
            s2_top2 = (sum(sv[:2]) / min(2, len(sv))) if sv else float(s1_sc)
            w_s2 = float(DEFAULT_W8A16_PB_SPEC.get("s2_top2_w", 0.70))
            v2_rerank_rows.append({
                "orig": rank_idx,
                "start": cs,
                "end": ce,
                "anchor_t": anchor_t,
                "sc": float(s1_sc) + w_s2 * s2_top2,
            })
        if save_stage2_trace:
            tr_ent = {
                "rank_idx": rank_idx,
                "clip_id": cid,
                "stage1_score": round(float(s1_sc), 5),
                "anchor_t": round(float(anchor_t), 3),
                "clip_start_raw": round(float(c["start"]), 3),
                "clip_end_raw": round(float(c["end"]), 3),
                "cut_mode": cut_mode,
                "v1_cut": [cs_v1, ce_v1],
                "v2_cut": [cs, ce],
                "steps": steps_for_cache,
            }
            if v2_cut_coarse is not None:
                tr_ent["v2_cut_coarse"] = v2_cut_coarse
            if c2f_left_steps is not None:
                tr_ent["c2f_left_steps"] = c2f_left_steps
            stage2_trace_entries.append(tr_ent)

    # Stage-2 Top-4 Reranking cho v2.0 (ket hop bang chung multi-step Stage-2 voi Stage-1)
    jump_sec_final = jump_sec
    if cutter_version == "v2" and len(v2_rerank_rows) > 1:
        ordered_v2 = sorted(v2_rerank_rows, key=lambda x: -x["sc"])
        moments = [
            {"start": x["start"], "end": x["end"], "rank_score": round(x["sc"], 5)}
            for x in ordered_v2
        ]
        if ordered_v2[0]["orig"] != 0:
            jump_sec_final = round(float(ordered_v2[0]["anchor_t"]), 2)

    # Bổ sung tới đủ 8 moments từ các mini-clips kế tiếp của Stage-1 để chấm R@8 & SeekHit@8
    used_cids = {cid for cid, _ in distinct_clips}
    for cid, s1_sc, _ in ranked_stage1:
        if len(moments) >= 8:
            break
        if cid in used_cids:
            continue
        used_cids.add(cid)
        c = mini[cid]
        cs = round(max(0.0, min(dur - 1.0, float(c["start"]))), 3)
        ce = round(max(cs + 1.0, min(dur, float(c["end"]))), 3)
        moments.append({"start": cs, "end": ce, "rank_score": round(float(s1_sc), 5)})

    elapsed = round(time.perf_counter() - t0, 3)
    pred_row = {
        "query_id": query["query_id"],
        "video_id": query["video_id"],
        "winning_clip_id": win_cid,
        "route": route,
        "p_speech": round(p_speech, 4),
        "p_screen": round(p_screen, 4),
        "seek_source": seek_source,
        "jump_seconds": jump_sec_final,
        "midpoint_seconds": midpoint_sec,
        "clip_start": moments[0]["start"],
        "clip_end": moments[0]["end"],
        "moments": moments,
        "search_seconds": elapsed,
    }
    trace_row = None
    if save_stage2_trace:
        trace_row = {
            "query_id": query["query_id"],
            "video_id": query["video_id"],
            "query": qtext,
            "query_lang": qlang,
            "duration_sec": dur,
            "route": route,
            "p_speech": round(p_speech, 4),
            "p_screen": round(p_screen, 4),
            "jump_seconds": jump_sec,
            "stage2_unit": stage2_unit,
            "stage2_candidates": stage2_trace_entries,
            "global_mini": global_mini,
        }
        if global_line is not None:
            trace_row["global_line"] = global_line
    return pred_row, trace_row


# ---------------------------------------------------------------------------
# 5. Chấm điểm đầy đủ (khớp 100% verify_baseline.py & metrics.py)
# ---------------------------------------------------------------------------

def _overlap(a: tuple[float, float], b: tuple[float, float]) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def _iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    ov = _overlap(a, b)
    union = (a[1] - a[0]) + (b[1] - b[0]) - ov
    return (ov / union) if union > 0 else 0.0


def _merge_spans(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for s, e in sorted(spans):
        if e <= s:
            continue
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
        else:
            merged.append((s, e))
    return merged


def _mtgs(preds: list[tuple[float, float]], gts: list[tuple[float, float]]) -> float:
    mp, mg = _merge_spans(preds), _merge_spans(gts)
    ov = sum(_overlap(p, g) for p in mp for g in mg)
    lp = sum(e - s for s, e in mp)
    lg = sum(e - s for s, e in mg)
    return ov / (lp + lg - ov) if (lp + lg - ov) > 0 else 0.0


def evaluate_predictions(queries: list[dict[str, Any]], preds: list[dict[str, Any]]) -> dict[str, Any]:
    qmap = {q["query_id"]: q for q in queries}
    per_q = []
    for p in preds:
        q = qmap[p["query_id"]]
        exacts = [(float(iv["exact"]["start_sec"]), float(iv["exact"]["end_sec"])) for iv in q["all_intervals"]]
        alloweds = [(float(iv["allowed"]["start_sec"]), float(iv["allowed"]["end_sec"])) for iv in q["all_intervals"]]

        j = float(p["jump_seconds"])
        exact_jump = int(any(s <= j <= e for s, e in exacts))
        acc_jump = int(any(s <= j <= e for s, e in alloweds))

        spans = [(float(m["start"]), float(m["end"])) for m in p["moments"][:8]]
        ious = [[_iou(sp, gt) for gt in exacts] for sp in spans]
        seeks = [any(s <= sp[0] <= e for s, e in alloweds) for sp in spans]

        top1_iou = max(ious[0]) if ious else 0.0
        per_q.append({
            "query_id": q["query_id"],
            "video_id": q["video_id"],
            "query_style": q.get("query_style", "keyword"),
            "variant_group": q.get("variant_group"),
            "exact_jump": exact_jump,
            "accepted_jump": acc_jump,
            "r1_03": int(top1_iou >= 0.3),
            "r1_05": int(top1_iou >= 0.5),
            "r1_07": int(top1_iou >= 0.7),
            "r8_05": int(any(max(row) >= 0.5 for row in ious[:8])),
            "seek_hit1": int(seeks[0]) if seeks else 0,
            "seek_hit8": int(any(seeks[:8])),
            "top1_iou": top1_iou,
            "mtgs8": _mtgs(spans, exacts),
            "search_seconds": float(p.get("search_seconds", 0.0)),
        })

    n = len(per_q)
    if n == 0:
        return {"n": 0}

    def pct(key: str) -> float:
        return round(100.0 * sum(r[key] for r in per_q) / n, 2)

    # Query robustness trên các cặp variant_group (nếu có)
    vg = defaultdict(list)
    for r in per_q:
        if r["variant_group"]:
            vg[r["variant_group"]].append(r)
    vg_pairs = [rows for rows in vg.values() if len(rows) == 2]
    vg_both_hit = sum(1 for a, b in vg_pairs if a["r1_05"] and b["r1_05"])

    latencies = [r["search_seconds"] for r in per_q if r["search_seconds"] > 0]
    summary = {
        "n": n,
        "exact_jump_pct": pct("exact_jump"),
        "exact_jump_cnt": sum(r["exact_jump"] for r in per_q),
        "accepted_jump_pct": pct("accepted_jump"),
        "accepted_jump_cnt": sum(r["accepted_jump"] for r in per_q),
        "r1_iou03_pct": pct("r1_03"),
        "r1_iou05_pct": pct("r1_05"),
        "r1_iou05_cnt": sum(r["r1_05"] for r in per_q),
        "r1_iou07_pct": pct("r1_07"),
        "r8_iou05_pct": pct("r8_05"),
        "seek_hit1_pct": pct("seek_hit1"),
        "seek_hit8_pct": pct("seek_hit8"),
        "miou_top1_pct": round(100.0 * sum(r["top1_iou"] for r in per_q) / n, 2),
        "mtgs8_pct": round(100.0 * sum(r["mtgs8"] for r in per_q) / n, 2),
        "median_latency_s": round(statistics.median(latencies), 3) if latencies else 0.0,
        "variant_pairs_n": len(vg_pairs),
        "variant_both_hit_pct": round(100.0 * vg_both_hit / len(vg_pairs), 2) if vg_pairs else None,
        "by_style": {},
    }
    by_s = defaultdict(list)
    for r in per_q:
        by_s[r["query_style"]].append(r)
    for st, rows in sorted(by_s.items()):
        m = len(rows)
        summary["by_style"][st] = {
            "n": m,
            "exact_jump_pct": round(100.0 * sum(r["exact_jump"] for r in rows) / m, 2),
            "r1_iou05_pct": round(100.0 * sum(r["r1_05"] for r in rows) / m, 2),
            "seek_hit1_pct": round(100.0 * sum(r["seek_hit1"] for r in rows) / m, 2),
        }
    return summary


def print_summary_table(title: str, s: dict[str, Any]) -> None:
    print(f"\n================ {title} (n={s['n']}) ================")
    print(f"  Exact First Jump   : {s['exact_jump_cnt']:3d}/{s['n']} ({s['exact_jump_pct']:.1f}%)")
    print(f"  Accepted First Jump: {s['accepted_jump_cnt']:3d}/{s['n']} ({s['accepted_jump_pct']:.1f}%)")
    print(f"  R@1 (tIoU >= 0.5)  : {s['r1_iou05_cnt']:3d}/{s['n']} ({s['r1_iou05_pct']:.1f}%)")
    print(f"  R@1 (tIoU >= 0.3)  : {s['r1_iou03_pct']:.1f}%   |  R@1 (tIoU >= 0.7): {s['r1_iou07_pct']:.1f}%")
    print(f"  R@8 (tIoU >= 0.5)  : {s['r8_iou05_pct']:.1f}%   |  mIoU@1: {s['miou_top1_pct']:.2f}  |  MTGS@8: {s['mtgs8_pct']:.2f}")
    print(f"  SeekHit@1 / @8     : {s['seek_hit1_pct']:.1f}% / {s['seek_hit8_pct']:.1f}%")
    print(f"  Median Query Time  : {s['median_latency_s']:.2f}s")
    if s.get("variant_pairs_n"):
        print(f"  Variant Robustness : {s['variant_both_hit_pct']:.1f}% both hit ({s['variant_pairs_n']} pairs)")
    if s.get("by_style"):
        print("  By query_style:")
        for st, d in s["by_style"].items():
            print(f"    - {st:15s} (n={d['n']:3d}): Jump={d['exact_jump_pct']:5.1f}% | R1@0.5={d['r1_iou05_pct']:5.1f}% | Seek@1={d['seek_hit1_pct']:5.1f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy benchmark Video Deepsearch v1.0.0 (Always-INT8).")
    parser.add_argument("--repo-dir", type=Path, required=True, help="Đường dẫn thư mục repo video-deepsearch (nhánh improve)")
    parser.add_argument("--int8-dir", type=Path, default=None, help="Thư mục chứa models/int8 (mặc định <repo-dir>/models/int8)")
    parser.add_argument("--dataset-dir", type=Path, default=Path(__file__).resolve().parent.parent, help="Thư mục video_deepsearch_benchmark")
    parser.add_argument("--preset", choices=["en", "vi", "all_16", "vidchapters_edu", "vidchapters_edu_dev"], default="vidchapters_edu")
    parser.add_argument("--videos-json", type=Path, default=None)
    parser.add_argument("--queries-json", type=Path, default=None)
    parser.add_argument("--videos-dir", type=Path, default=None)
    parser.add_argument("--subtitles-dir", type=Path, default=None)
    parser.add_argument("--video-id", nargs="*", default=None, help="Chỉ chạy một số video_id, vd: vc_001 vc_004")
    parser.add_argument("--asr-mode", choices=["auto", "groq", "subs", "local_whisper"], default="auto")
    parser.add_argument("--whisper-model", default="large-v3", help="Model faster-whisper offline (mac dinh: large-v3)")
    parser.add_argument("--line-style", choices=["natural", "short"], default="natural", help="Cach gom dong ASR: natural (~6-8s giong v1.0.0) hoac short (~4s)")
    parser.add_argument("--linear-mode", choices=["w8a16", "reranker_w8a16", "w8a8"], default="w8a16", help="Che do tinh toan INT8: w8a16 (tranh loi outlier Qwen3-VL, giu nguyen 7.90GB VRAM) hoac w8a8")
    parser.add_argument("--cutter", choices=["v1", "v2"], default="v2", help="Chọn bộ cắt Stage-2: v1 (heuristic gốc) hoặc v2 (Pedagogical DP)")
    parser.add_argument("--stage2-unit", choices=["mini", "line", "c2f"], default="mini", help="Đơn vị bước Stage-2 paragraph: mini (3-line, giữ mốc 60.2%), line (1-line thuần), hoặc c2f (Coarse-to-Fine: 3-line + ~4.5 dòng 1-line mép trái, khuyên dùng cho v2.0)")
    parser.add_argument("--route-screen-thr", type=float, default=0.80, help="Ngưỡng hiệu chuẩn Kev-4B rẽ nhánh SCREEN (mặc định 0.80)")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Thư mục cache ASR/frames/embeddings")
    parser.add_argument("--shared-frames-dir", type=Path, default=None, help="Thu muc frames dung chung (de khong phai giai ma lai MP4)")
    parser.add_argument("--output", type=Path, required=True, help="Thư mục lưu predictions.jsonl, summary.json, stage2_cache.jsonl")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    # Nạp thư viện từ repo nhánh improve (chỉ import read-only, không thay đổi repo)
    sys.path.insert(0, str((args.repo_dir / "src").resolve()))
    from video_search.v1 import UnifiedInt8Stack, cutter as cutter_mod, int8_engine as _int8_mod, triton_int8_ops as _ti8_mod

    # Vá tương thích Python 3.13 cho re.sub(r"<\u00a6\1\u00a6>", ...) trong int8_engine._kev_user_tokens
    def _kev_user_tokens_py313(tok: Any, text: str) -> list[int]:
        return tok(_int8_mod._KEV_SPECIAL_RE.sub("<\u00a6\\1\u00a6>", text), add_special_tokens=False).input_ids

    _int8_mod._kev_user_tokens = _kev_user_tokens_py313

    int8_dir = args.int8_dir or (args.repo_dir / "models" / "int8")
    cache_dir = args.cache_dir or (args.output / "_cache")
    args.output.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Tải danh sách video & queries
    all_videos: list[dict[str, Any]] = []
    all_queries: list[dict[str, Any]] = []
    if args.videos_json and args.queries_json and args.videos_dir:
        v_list, q_list = load_benchmark_split(args.videos_json, args.queries_json, args.videos_dir, args.subtitles_dir, args.video_id)
        all_videos.extend(v_list)
        all_queries.extend(q_list)
    else:
        for vj, qj, vd, sd in resolve_preset_splits(args.dataset_dir, args.preset):
            v_list, q_list = load_benchmark_split(vj, qj, vd, sd, args.video_id)
            all_videos.extend(v_list)
            all_queries.extend(q_list)

    missing_mp4 = [v["video_id"] for v in all_videos if not Path(v["mp4_path"]).is_file()]
    if missing_mp4:
        raise FileNotFoundError(
            f"Thiếu {len(missing_mp4)} file MP4: {missing_mp4[:10]}. Hãy tải MP4 trước khi chạy."
        )

    missing_int8 = [
        name for name in ("embeddinggemma-2-int8", "qwen3-vl-reranker-2b-int8", "kev-4b-int8")
        if not (int8_dir / name / "int8_manifest.json").is_file()
    ]
    if missing_int8:
        raise FileNotFoundError(
            f"Thiếu model INT8 trong {int8_dir}: {missing_int8}. Hãy kiểm tra lại kết quả Ô 3 (download_models.py / convert_models_int8.py)!"
        )

    import gc, torch
    if str(args.device).startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch không thấy GPU CUDA! Hãy kiểm tra lại Runtime GPU trên Colab.")
        torch.cuda.init()
        _ = torch.empty(1, device=args.device)

    # Pre-pass: neu dung local_whisper va con video chua co cache ASR, nap Whisper 1 lan duy nhat truoc khi nap stack 7.9GB!
    if args.asr_mode == "local_whisper":
        uncached_vids = [
            v for v in all_videos
            if not ((cache_dir / "asr" / f"{v['video_id']}.json").is_file() and (cache_dir / "asr" / f"{v['video_id']}.json").stat().st_size > 10)
        ]
        if uncached_vids:
            print(f"[ASR] Dang chay offline Whisper ({args.whisper_model}, line_style={args.line_style}) cho {len(uncached_vids)} video chua cache...")
            (cache_dir / "asr").mkdir(parents=True, exist_ok=True)
            t_asr_all = time.perf_counter()
            try:
                from faster_whisper import WhisperModel
                w_model = WhisperModel(args.whisper_model, device="cuda", compute_type="float16")
                for idx_u, v in enumerate(uncached_vids, start=1):
                    t_u = time.perf_counter()
                    vid = v["video_id"]
                    lang_arg = v.get("language", "en")
                    lang_arg = lang_arg if lang_arg in ("en", "vi") else None
                    segments, _ = w_model.transcribe(
                        str(v["mp4_path"]),
                        language=lang_arg,
                        beam_size=5,
                        word_timestamps=True,
                        vad_filter=True,
                        condition_on_previous_text=False,
                    )
                    all_words, all_segs = [], []
                    for seg in segments:
                        seg_words = []
                        if seg.words:
                            for w in seg.words:
                                wt = (w.word or "").strip()
                                if wt:
                                    rec_w = {"word": wt, "start": round(float(w.start), 3), "end": round(float(w.end), 3)}
                                    all_words.append(rec_w)
                                    seg_words.append(rec_w)
                        st = (seg.text or "").strip()
                        if st:
                            ss = float(seg_words[0]["start"]) if seg_words else float(seg.start)
                            se = float(seg_words[-1]["end"]) if seg_words else float(seg.end)
                            if se > ss:
                                all_segs.append({"start": round(ss, 3), "end": round(se, 3), "text": st, "words": seg_words})
                    v_lines = normalize_natural_lines(all_segs) if (args.line_style == "natural" and all_segs) else (group_words_into_lines(all_words) if all_words else all_segs)
                    for ln in v_lines:
                        if not ln.get("words"):
                            toks = ln["text"].split()
                            if toks:
                                dt = max(0.05, (ln["end"] - ln["start"]) / len(toks))
                                ln["words"] = [
                                    {"word": w, "start": round(ln["start"] + i * dt, 3), "end": round(ln["start"] + (i + 1) * dt, 3)}
                                    for i, w in enumerate(toks)
                                ]
                    (cache_dir / "asr" / f"{vid}.json").write_text(json.dumps(v_lines, ensure_ascii=False, indent=2), encoding="utf-8")
                    print(f"  [ASR {idx_u}/{len(uncached_vids)}] {vid}: {len(v_lines)} lines ({time.perf_counter()-t_u:.1f}s)", flush=True)
                del w_model
                gc.collect()
                torch.cuda.empty_cache()
                print(f"[ASR] Xong toan bo {len(uncached_vids)} video trong {time.perf_counter()-t_asr_all:.1f}s!")
            except Exception as e:
                print(f"[ASR WARN] faster-whisper gap loi ({e}), chuyen sang openai-whisper ({args.whisper_model}) nap 1 lan...")
                try:
                    import whisper
                    oa_name = "turbo" if "turbo" in args.whisper_model else args.whisper_model
                    oa_model = whisper.load_model(oa_name, device="cuda")
                    rem_vids = [
                        v for v in uncached_vids
                        if not ((cache_dir / "asr" / f"{v['video_id']}.json").is_file() and (cache_dir / "asr" / f"{v['video_id']}.json").stat().st_size > 10)
                    ]
                    for idx_u, v in enumerate(rem_vids, start=1):
                        t_u = time.perf_counter()
                        vid = v["video_id"]
                        lang_arg = v.get("language", "en")
                        lang_arg = lang_arg if lang_arg in ("en", "vi") else None
                        res = oa_model.transcribe(
                            str(v["mp4_path"]),
                            language=lang_arg,
                            word_timestamps=True,
                            condition_on_previous_text=False,
                            fp16=True,
                        )
                        all_words, all_segs = [], []
                        for seg in res.get("segments", []):
                            seg_words = []
                            for w in (seg.get("words") or []):
                                wt = str(w.get("word") or "").strip()
                                if wt:
                                    rec_w = {"word": wt, "start": round(float(w["start"]), 3), "end": round(float(w["end"]), 3)}
                                    all_words.append(rec_w)
                                    seg_words.append(rec_w)
                            st = str(seg.get("text") or "").strip()
                            if st:
                                ss = float(seg_words[0]["start"]) if seg_words else float(seg["start"])
                                se = float(seg_words[-1]["end"]) if seg_words else float(seg["end"])
                                if se > ss:
                                    all_segs.append({"start": round(ss, 3), "end": round(se, 3), "text": st, "words": seg_words})
                        v_lines = normalize_natural_lines(all_segs) if (args.line_style == "natural" and all_segs) else (group_words_into_lines(all_words) if all_words else all_segs)
                        for ln in v_lines:
                            if not ln.get("words"):
                                toks = ln["text"].split()
                                if toks:
                                    dt = max(0.05, (ln["end"] - ln["start"]) / len(toks))
                                    ln["words"] = [
                                        {"word": w, "start": round(ln["start"] + i * dt, 3), "end": round(ln["start"] + (i + 1) * dt, 3)}
                                        for i, w in enumerate(toks)
                                    ]
                        (cache_dir / "asr" / f"{vid}.json").write_text(json.dumps(v_lines, ensure_ascii=False, indent=2), encoding="utf-8")
                        print(f"  [ASR-OA {idx_u}/{len(rem_vids)}] {vid}: {len(v_lines)} lines ({time.perf_counter()-t_u:.1f}s)", flush=True)
                    del oa_model
                    gc.collect()
                    torch.cuda.empty_cache()
                    print(f"[ASR] Xong toan bo bang openai-whisper trong {time.perf_counter()-t_asr_all:.1f}s!")
                except Exception as e2:
                    print(f"[ASR WARN] Pre-pass fallback loi ({e2}), se xu ly tung video.")

    print(f"[INIT] Sẽ chạy {len(all_videos)} video, {len(all_queries)} câu hỏi (asr_mode={args.asr_mode}, linear_mode={args.linear_mode}, cutter={args.cutter}, stage2_unit={args.stage2_unit}).")
    print(f"[INIT] Đang nạp UnifiedInt8Stack từ {int8_dir} lên {args.device} ...")
    stack = UnifiedInt8Stack(int8_dir=int8_dir, device=args.device)

    # Ap dung che do W8A16 (giu nguyen 7.90GB INT8 VRAM, dequant theo lop bang F.linear BF16 de tranh sap logit outlier Qwen3-VL!)
    if args.linear_mode in ("w8a16", "reranker_w8a16"):
        mods_to_patch = [stack.reranker.backbone] if args.linear_mode == "reranker_w8a16" else [stack.gemma.st, stack.reranker.backbone, stack.kev.lm]
        patched = 0
        for root_m in mods_to_patch:
            for m in root_m.modules():
                if isinstance(m, _ti8_mod.TritonINT8Linear):
                    m._w8a8_ok = False
                    patched += 1
        print(f"[INIT] linear_mode={args.linear_mode}: da chuyen {patched} lop TritonINT8Linear sang W8A16 (BF16 dequant, 0 VRAM tang them).")

    print("[INIT] Model stats:", json.dumps(stack.stats(), indent=2))

    # Hỗ trợ resume nếu Colab bị ngắt giữa chừng
    pred_path = args.output / "predictions.jsonl"
    trace_path = args.output / "stage2_cache.jsonl"
    done_preds: dict[str, dict[str, Any]] = {}
    if pred_path.is_file():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done_preds[row["query_id"]] = row
        print(f"[RESUME] Đã có sẵn {len(done_preds)} dự đoán, sẽ chỉ chạy tiếp các câu còn thiếu.")

    q_by_vid = defaultdict(list)
    for q in all_queries:
        q_by_vid[q["video_id"]].append(q)

    with pred_path.open("a", encoding="utf-8") as fp_pred, trace_path.open("a", encoding="utf-8") as fp_trace:
        for v_idx, v in enumerate(all_videos, start=1):
            vid = v["video_id"]
            v_queries = [q for q in q_by_vid[vid] if q["query_id"] not in done_preds]
            if not v_queries:
                print(f"[{v_idx}/{len(all_videos)}] {vid}: đã xong toàn bộ câu hỏi, bỏ qua.")
                continue

            print(f"\n[{v_idx}/{len(all_videos)}] {vid} ({v['duration_str']}) | {len(v_queries)} queries | {v['title'][:65]}")
            t_prep = time.perf_counter()
            lines = get_or_build_lines(v, args.asr_mode, cache_dir, whisper_model=args.whisper_model, line_style=args.line_style)
            frames = get_or_extract_frames(v, cache_dir, shared_frames_dir=args.shared_frames_dir)
            coarse, mini = build_windows(lines, frames, float(v["duration_sec"]))
            embs = get_or_build_video_index(v, lines, frames, coarse, mini, stack.gemma, cache_dir)
            print(f"  -> Prepared: {len(lines)} lines, {len(frames)} frames, {len(coarse)} coarse, {len(mini)} mini ({time.perf_counter()-t_prep:.1f}s)")

            for q in v_queries:
                pred_row, trace_row = run_single_query_v1(
                    stack, cutter_mod, v, lines, frames, coarse, mini, embs, q,
                    save_stage2_trace=True,
                    cutter_version=args.cutter,
                    route_screen_thr=args.route_screen_thr,
                    stage2_unit=args.stage2_unit,
                )
                fp_pred.write(json.dumps(pred_row, ensure_ascii=False) + "\n")
                fp_pred.flush()
                if trace_row is not None:
                    fp_trace.write(json.dumps(trace_row, ensure_ascii=False) + "\n")
                    fp_trace.flush()
                done_preds[q["query_id"]] = pred_row
                print(
                    f"     {q['query_id']}: route={pred_row['route']:6s} jump={pred_row['jump_seconds']:6.1f}s "
                    f"clip=[{pred_row['clip_start']:.1f}, {pred_row['clip_end']:.1f}] ({pred_row['search_seconds']:.2f}s)"
                )

    ordered_preds = [done_preds[q["query_id"]] for q in all_queries if q["query_id"] in done_preds]
    summary = evaluate_predictions(all_queries, ordered_preds)
    summary["model_stats"] = stack.stats()
    summary["preset"] = args.preset
    summary["asr_mode"] = args.asr_mode
    summary["whisper_model"] = args.whisper_model
    summary["line_style"] = args.line_style
    summary["linear_mode"] = args.linear_mode
    summary["cutter"] = args.cutter
    summary["stage2_unit"] = args.stage2_unit
    summary["route_screen_thr"] = args.route_screen_thr
    summary["n_videos"] = len(all_videos)

    # Tinh nhanh doi chung v1_cut (tu stage2_cache.jsonl) tren CUNG 1 Stage-1 de so sanh 1-doi-1 ngay lap tuc
    if trace_path.is_file():
        v1_ctrl_preds = []
        tmap = {}
        for ln in trace_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                tr = json.loads(ln)
                tmap[tr["query_id"]] = tr
        for p in ordered_preds:
            tr = tmap.get(p["query_id"])
            if tr and tr.get("stage2_candidates"):
                p1 = dict(p)
                moms = [dict(m) for m in p["moments"]]
                for idx_c, c in enumerate(tr["stage2_candidates"]):
                    if idx_c < len(moms) and c.get("v1_cut"):
                        moms[idx_c]["start"], moms[idx_c]["end"] = c["v1_cut"][0], c["v1_cut"][1]
                p1["moments"] = moms
                p1["clip_start"], p1["clip_end"] = moms[0]["start"], moms[0]["end"]
                if "jump_seconds" in tr:
                    p1["jump_seconds"] = tr["jump_seconds"]
                v1_ctrl_preds.append(p1)
            else:
                v1_ctrl_preds.append(p)
        v1_ctrl_summary = evaluate_predictions(all_queries, v1_ctrl_preds)
        summary["v1_cut_control"] = {
            k: v1_ctrl_summary[k]
            for k in ("n", "exact_jump_pct", "r1_iou05_pct", "r1_iou03_pct", "r1_iou07_pct", "r8_iou05_pct", "seek_hit1_pct", "miou_top1_pct")
        }
        print_summary_table(f"CONTROL v1_cut (same W8A16 Stage-1) on {args.preset}", v1_ctrl_summary)

    summary_path = args.output / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print_summary_table(f"{args.cutter} ({args.linear_mode}) on {args.preset}", summary)
    print(f"\nĐã lưu kết quả tại:\n  - {pred_path}\n  - {summary_path}\n  - {trace_path} (dùng cho cutter_v2.py trên CPU!)")


if __name__ == "__main__":
    main()
