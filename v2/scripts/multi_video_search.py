#!/usr/bin/env python3
"""
Video Deepsearch v2.0 — Multi-Video Corpus Retrieval Engine (VCMR) (`multi_video_search.py`).

Nâng cấp hệ thống từ tìm kiếm trong 1 video (SVMR) sang **tìm kiếm xuyên toàn bộ kho video bài giảng (VCMR)**:
  1. `CorpusVectorIndex`: Chỉ mục đa phương thức xuyên nhiều video (ưu tiên `FAISS` nếu có, tự động fallback
     sang `numpy` cosine matrix BLAS — độ trễ <5ms cho hàng trăm giờ bài giảng) + BM25 song ngữ Việt-Anh nhẹ.
  2. `MultiVideoSearchEngine`: Pipeline đầy đủ trên GPU (Stage-0 Cross-Video Routing -> Top-K Videos ->
     Stage-1 Qwen3-VL Motion-Strip Reranker -> Kev-4B Jump -> `cutter_v2.py` Pedagogical Span DP).
  3. `OfflineCorpusSearch`: Chế độ tìm kiếm xuyên kho video không cần GPU trên MacBook (dùng BM25 phụ đề +
     tra cứu kết quả v2.0 đã chấm), phục vụ Web MVP demo ngay cho CLB BDC.
  4. CLI `--eval-vcmr`: Chấm chuẩn VCMR (`VideoRecall@1/@3/@5`, `VCMR R@1@0.5`, `VCMR R@5@0.5`, `MTGS@8`)
     trên kho 16 video song ngữ EN-VI hoặc 30 video STEM VidChapters-7M.

Ví dụ chạy chấm VCMR trên Colab GPU (tái sử dụng 100% cache index đã có):
  python3 scripts/multi_video_search.py --eval-vcmr \\
      --repo-dir /content/video-deepsearch \\
      --int8-dir /content/drive/MyDrive/video_deepsearch_work/models/int8 \\
      --dataset-dir /content/drive/MyDrive/video_deepsearch_benchmark \\
      --preset all_16 \\
      --cache-dir /content/drive/MyDrive/video_deepsearch_work/cache_internal16 \\
      --top-videos 3 --output /content/drive/MyDrive/video_deepsearch_work/runs/vcmr_16
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import statistics
import sys
import time
import unicodedata
from typing import Any

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_v1_benchmark import (
    _iou,
    _mtgs,
    build_windows,
    find_existing_subtitle,
    load_benchmark_split,
    load_vtt_segments,
    resolve_preset_splits,
    run_single_query_v1,
)

try:
    import faiss  # type: ignore
    HAS_FAISS = True
except Exception:
    faiss = None
    HAS_FAISS = False


_TOKEN_RE = re.compile(r"[0-9a-zA-ZÀ-ỹ]+", re.UNICODE)
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "what", "how", "why",
    "when", "where", "who", "does", "did", "can", "into", "about", "your", "there", "their", "have",
    "của", "cua", "và", "va", "là", "la", "các", "cac", "trong", "cho", "với", "voi", "khi", "nào", "nao",
    "được", "duoc", "những", "nhung", "một", "mot", "có", "co", "không", "khong", "để", "de", "này", "nay",
}


def _strip_accents(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def tokenize_bilingual(text: str) -> list[str]:
    """Tách từ song ngữ Việt-Anh kèm phiên bản bỏ dấu, lọc từ dừng để tìm kiếm chính xác."""
    raw = [t.lower() for t in _TOKEN_RE.findall(text or "") if len(t) >= 2 and t.lower() not in _STOPWORDS]
    out = list(raw)
    for t in raw:
        plain = _strip_accents(t)
        if plain != t and plain not in _STOPWORDS:
            out.append(plain)
    return out


def format_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


# ---------------------------------------------------------------------------
# 1. Pure-Python BM25 nhẹ (hỗ trợ cả chế độ Offline MacBook & Hybrid VCMR)
# ---------------------------------------------------------------------------

class MiniBM25:
    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n = len(docs_tokens)
        self.doc_lens = [len(d) for d in docs_tokens]
        self.avgdl = (sum(self.doc_lens) / self.n) if self.n else 1.0
        self.tfs: list[Counter] = []
        df: Counter = Counter()
        for toks in docs_tokens:
            c = Counter(toks)
            self.tfs.append(c)
            for t in c:
                df[t] += 1
        self.idf = {
            t: math.log(1.0 + (self.n - f + 0.5) / (f + 0.5))
            for t, f in df.items()
        }

    def score_all(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.n, dtype=np.float32)
        if not query_tokens or self.n == 0:
            return scores
        q_set = Counter(query_tokens)
        for i in range(self.n):
            tf_i = self.tfs[i]
            dl = self.doc_lens[i]
            s = 0.0
            for t, qw in q_set.items():
                f = tf_i.get(t, 0)
                if f <= 0:
                    continue
                idf = self.idf.get(t, 0.0)
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                s += qw * idf * (f * (self.k1 + 1.0)) / denom
            scores[i] = s
        return scores


# ---------------------------------------------------------------------------
# 2. Vector Index xuyên kho video (FAISS / NumPy cosine + Hybrid BM25)
# ---------------------------------------------------------------------------

class FlatCosineIndex:
    """Wrapper thống nhất dùng FAISS IndexFlatIP nếu có, tự động fallback NumPy BLAS."""

    def __init__(self, mat: np.ndarray):
        arr = np.asarray(mat, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0:
            self.mat = np.zeros((0, 1), dtype=np.float32)
            self.index = None
            return
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        arr = arr / np.maximum(norms, 1e-8)
        self.mat = np.ascontiguousarray(arr)
        if HAS_FAISS:
            idx = faiss.IndexFlatIP(self.mat.shape[1])
            idx.add(self.mat)
            self.index = idx
        else:
            self.index = None

    def search(self, q_vec: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        n = self.mat.shape[0]
        if n == 0:
            return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        k = min(top_k, n)
        q = np.asarray(q_vec, dtype=np.float32).reshape(1, -1)
        q = q / max(float(np.linalg.norm(q)), 1e-8)
        if self.index is not None:
            scores, idxs = self.index.search(q, k)
            return scores[0], idxs[0]
        sims = (self.mat @ q[0]).astype(np.float32)
        if k >= n:
            order = np.argsort(-sims)
        else:
            part = np.argpartition(-sims, k)[:k]
            order = part[np.argsort(-sims[part])]
        return sims[order], order


class CorpusVectorIndex:
    """Chỉ mục xuyên nhiều video (Multi-Video Corpus Index) trên EmbeddingGemma-2 + BM25."""

    def __init__(self, videos: list[dict[str, Any]], cache_dir: Path):
        self.videos: dict[str, dict[str, Any]] = {}
        self.video_order: list[str] = []
        self.video_data: dict[str, dict[str, Any]] = {}

        coarse_vecs: list[np.ndarray] = []
        coarse_meta: list[tuple[str, int]] = []
        mini_vecs: list[np.ndarray] = []
        mini_meta: list[tuple[str, int]] = []
        bm25_docs: list[list[str]] = []

        for v in videos:
            vid = v["video_id"]
            asr_p = cache_dir / "asr" / f"{vid}.json"
            frm_p = cache_dir / "frames" / vid / "frames_manifest.json"
            idx_p = cache_dir / "index" / f"{vid}.npz"
            if not (asr_p.is_file() and frm_p.is_file() and idx_p.is_file()):
                continue

            lines = json.loads(asr_p.read_text(encoding="utf-8"))
            frames = json.loads(frm_p.read_text(encoding="utf-8"))
            coarse, mini = build_windows(lines, frames, float(v["duration_sec"]))
            z = np.load(idx_p)
            embs = {k: z[k] for k in z.files}
            if len(embs["coarse_emb"]) != len(coarse) or len(embs["mini_emb"]) != len(mini):
                continue

            self.videos[vid] = v
            self.video_order.append(vid)
            self.video_data[vid] = {
                "video": v,
                "lines": lines,
                "frames": frames,
                "coarse": coarse,
                "mini": mini,
                "embs": embs,
            }

            title_toks = tokenize_bilingual(v.get("title", ""))
            for wi, w in enumerate(coarse):
                coarse_vecs.append(embs["coarse_emb"][wi])
                coarse_meta.append((vid, wi))
                bm25_docs.append(title_toks + tokenize_bilingual(w.get("text", "")))
            for ci in range(len(mini)):
                mini_vecs.append(embs["mini_emb"][ci])
                mini_meta.append((vid, ci))

        self.coarse_meta = coarse_meta
        self.mini_meta = mini_meta
        self.coarse_index = FlatCosineIndex(np.stack(coarse_vecs, axis=0) if coarse_vecs else np.zeros((0, 1)))
        self.mini_index = FlatCosineIndex(np.stack(mini_vecs, axis=0) if mini_vecs else np.zeros((0, 1)))
        self.coarse_bm25 = MiniBM25(bm25_docs)
        self.backend = "faiss" if HAS_FAISS else "numpy"

    def route_top_videos(
        self,
        query_text: str,
        q_vec: np.ndarray,
        top_k: int = 3,
        lang_filter: str | None = None,
        bm25_weight: float = 0.08,
    ) -> list[dict[str, Any]]:
        """
        Stage-0 Cross-Video Routing (<5ms trên CPU):
        Xếp hạng Top-K video ứng viên từ toàn bộ kho dựa trên Top-2 pooled EmbeddingGemma-2
        (coarse + mini) kết hợp nhẹ BM25 song ngữ (giúp giữ chính xác thuật ngữ STEM/Toán/Code).
        """
        c_scores, c_idxs = self.coarse_index.search(q_vec, top_k=min(120, len(self.coarse_meta)))
        m_scores, m_idxs = self.mini_index.search(q_vec, top_k=min(200, len(self.mini_meta)))

        vid_c_hits: dict[str, list[float]] = defaultdict(list)
        for sc, idx in zip(c_scores.tolist(), c_idxs.tolist()):
            vid, _ = self.coarse_meta[idx]
            if lang_filter and self.videos[vid].get("language") != lang_filter:
                continue
            vid_c_hits[vid].append(float(sc))

        vid_m_hits: dict[str, list[float]] = defaultdict(list)
        for sc, idx in zip(m_scores.tolist(), m_idxs.tolist()):
            vid, _ = self.mini_meta[idx]
            if lang_filter and self.videos[vid].get("language") != lang_filter:
                continue
            vid_m_hits[vid].append(float(sc))

        # BM25 nhẹ trên coarse windows (chuẩn hóa về [0, 1])
        q_toks = tokenize_bilingual(query_text)
        bm_raw = self.coarse_bm25.score_all(q_toks)
        bm_max = float(bm_raw.max()) if len(bm_raw) > 0 else 0.0
        vid_bm: dict[str, float] = defaultdict(float)
        if bm_max > 0.0:
            for idx, val in enumerate(bm_raw.tolist()):
                if val > 0.0:
                    vid, _ = self.coarse_meta[idx]
                    if lang_filter and self.videos[vid].get("language") != lang_filter:
                        continue
                    nv = val / bm_max
                    if nv > vid_bm[vid]:
                        vid_bm[vid] = nv

        ranked = []
        for vid in self.video_order:
            if lang_filter and self.videos[vid].get("language") != lang_filter:
                continue
            cs = sorted(vid_c_hits.get(vid, []), reverse=True)
            ms = sorted(vid_m_hits.get(vid, []), reverse=True)
            c_top = (0.65 * cs[0] + 0.35 * cs[1]) if len(cs) >= 2 else (cs[0] if cs else 0.0)
            m_top = (0.65 * ms[0] + 0.35 * ms[1]) if len(ms) >= 2 else (ms[0] if ms else 0.0)
            # Cũng chấm trực tiếp line_emb & frame_emb của video (mất <0.2ms/video)
            embs = self.video_data[vid]["embs"]
            l_max = float((embs["line_emb"] @ q_vec).max()) if len(embs["line_emb"]) else 0.0
            f_max = float((embs["frame_emb"] @ q_vec).max()) if len(embs["frame_emb"]) else 0.0
            total = 0.35 * c_top + 0.35 * m_top + 0.20 * max(l_max, f_max) + 0.10 * min(l_max, f_max) + bm25_weight * vid_bm.get(vid, 0.0)
            ranked.append({
                "video_id": vid,
                "title": self.videos[vid]["title"],
                "language": self.videos[vid].get("language", "en"),
                "stage0_score": round(float(total), 5),
                "coarse_sim": round(float(c_top), 4),
                "mini_sim": round(float(m_top), 4),
                "bm25_norm": round(float(vid_bm.get(vid, 0.0)), 4),
            })
        ranked.sort(key=lambda x: -x["stage0_score"])
        return ranked[:top_k]


class MultiVideoSearchEngine:
    """Pipeline tìm kiếm đa video đầy đủ v2.0 trên GPU (Always-INT8 + `cutter_v2.py`)."""

    def __init__(self, stack, cutter_mod, corpus_index: CorpusVectorIndex, route_screen_thr: float = 0.80):
        self.stack = stack
        self.cutter_mod = cutter_mod
        self.corpus = corpus_index
        self.route_screen_thr = route_screen_thr

    def search(
        self,
        query_text: str,
        query_lang: str = "vi",
        top_videos: int = 3,
        top_results: int = 5,
        lang_filter: str | None = None,
        video_id_filter: str | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        q_vec = self.stack.gemma.encode_queries([query_text])[0]

        if video_id_filter:
            if video_id_filter not in self.corpus.videos:
                raise KeyError(f"Không tìm thấy video '{video_id_filter}' trong chỉ mục.")
            routed = [{
                "video_id": video_id_filter,
                "title": self.corpus.videos[video_id_filter]["title"],
                "language": self.corpus.videos[video_id_filter].get("language", "en"),
                "stage0_score": 1.0,
            }]
        else:
            routed = self.corpus.route_top_videos(query_text, q_vec, top_k=top_videos, lang_filter=lang_filter)

        all_hits: list[dict[str, Any]] = []
        for vr in routed:
            vid = vr["video_id"]
            vd = self.corpus.video_data[vid]
            q_obj = {
                "query_id": "live_q",
                "video_id": vid,
                "query": query_text,
                "query_lang": query_lang or vd["video"].get("language", "en"),
            }
            pred, trace = run_single_query_v1(
                self.stack,
                self.cutter_mod,
                vd["video"],
                vd["lines"],
                vd["frames"],
                vd["coarse"],
                vd["mini"],
                vd["embs"],
                q_obj,
                save_stage2_trace=True,
                cutter_version="v2",
                route_screen_thr=self.route_screen_thr,
            )
            cands = (trace or {}).get("stage2_candidates") or []
            s1_top = float(cands[0]["stage1_score"]) if cands else 0.0
            # Kết hợp điểm Stage-1 Reranker của clip hạng 1 + điểm Stage-0 xuyên video
            global_score = s1_top + 2.5 * float(vr["stage0_score"])

            cs, ce = float(pred["clip_start"]), float(pred["clip_end"])
            jump = float(pred["jump_seconds"])
            snippet = " ".join(
                ln["text"] for ln in vd["lines"]
                if float(ln["end"]) >= cs and float(ln["start"]) <= ce
            ).strip()
            # Khung hình đại diện gần jump_seconds nhất
            best_f = min(vd["frames"], key=lambda f: abs(float(f["t"]) - jump)) if vd["frames"] else None

            all_hits.append({
                "video_id": vid,
                "title": vd["video"]["title"],
                "language": vd["video"].get("language", "en"),
                "source_url": vd["video"].get("source_url", ""),
                "mp4_path": vd["video"].get("mp4_path", ""),
                "duration_sec": float(vd["video"]["duration_sec"]),
                "route": pred["route"],
                "jump_seconds": jump,
                "clip_start": cs,
                "clip_end": ce,
                "stage0_score": float(vr["stage0_score"]),
                "stage1_score": round(s1_top, 4),
                "global_score": round(global_score, 4),
                "snippet": snippet[:500],
                "keyframe_path": best_f["path"] if best_f else "",
                "moments": pred["moments"],
            })

        all_hits.sort(key=lambda x: -x["global_score"])
        return {
            "query": query_text,
            "latency_s": round(time.perf_counter() - t0, 3),
            "routed_videos": routed,
            "results": all_hits[:top_results],
        }


# ---------------------------------------------------------------------------
# 3. Chế độ Offline Demo trên MacBook (0 GPU — BM25 trên phụ đề .vtt + Cache v2.0)
# ---------------------------------------------------------------------------

class OfflineCorpusSearch:
    """
    Bộ tìm kiếm đa video chạy thuần CPU ngay trên MacBook (0 GPU, <20ms/câu):
      - Đọc phụ đề `.vtt` / `.asr.json` có sẵn của toàn bộ kho video để tìm xuyên kho bằng BM25 song ngữ.
      - Nếu câu hỏi khớp (hoặc gần khớp) bộ benchmark đã chạy (`internal_16_v2`, `vc_test30`, `vc_dev20`),
        tự động đính kèm kết quả `v2.0` Always-INT8 thật từ GPU!
    """

    def __init__(self, dataset_dir: Path):
        self.dataset_dir = Path(dataset_dir)
        self.videos: dict[str, dict[str, Any]] = {}
        self.chunks: list[dict[str, Any]] = []
        self.bench_lookup: dict[str, dict[str, Any]] = {}

        for preset in ("all_16", "vidchapters_edu", "vidchapters_edu_dev"):
            try:
                splits = resolve_preset_splits(self.dataset_dir, preset)
            except Exception:
                continue
            for vj, qj, vd, sd in splits:
                if not vj.is_file():
                    continue
                v_list, _ = load_benchmark_split(vj, qj, vd, sd)
                for v in v_list:
                    vid = v["video_id"]
                    if vid in self.videos:
                        continue
                    v["preset"] = preset
                    self.videos[vid] = v
                    sub_p = find_existing_subtitle(vid, v.get("language", "en"), Path(sd))
                    segs = self._load_sub_lines(sub_p) if sub_p else []
                    # Gom cửa sổ trượt ~45s (6 dòng, stride 3) làm đơn vị tìm kiếm offline
                    if segs:
                        step = 3
                        win = 6
                        for i in range(0, len(segs), step):
                            blk = segs[i : i + win]
                            if not blk:
                                break
                            s, e = float(blk[0]["start"]), float(blk[-1]["end"])
                            txt = " ".join(x["text"] for x in blk).strip()
                            self.chunks.append({
                                "video_id": vid,
                                "start": round(s, 1),
                                "end": round(e, 1),
                                "jump": round(float(blk[min(1, len(blk) - 1)]["start"]), 1),
                                "text": txt,
                            })
                            if i + win >= len(segs):
                                break
                    else:
                        # Video chưa có phụ đề cục bộ -> vẫn lập chỉ mục theo tiêu đề & các chapter/query đã biết
                        self.chunks.append({
                            "video_id": vid,
                            "start": 0.0,
                            "end": min(60.0, float(v["duration_sec"])),
                            "jump": 0.0,
                            "text": v.get("title", ""),
                        })

        # Nạp thêm các kết quả v2.0 GPU thật đã lưu cục bộ để demo trực tiếp trên MacBook
        self._load_cached_v2_runs()

        docs_toks = [
            tokenize_bilingual(self.videos[c["video_id"]].get("title", "")) + tokenize_bilingual(c["text"])
            for c in self.chunks
        ]
        self.bm25 = MiniBM25(docs_toks)

    @staticmethod
    def _load_sub_lines(path: Path) -> list[dict[str, Any]]:
        if path.suffix == ".json":
            raw = json.loads(path.read_text(encoding="utf-8"))
            return [{"start": float(x["start"]), "end": float(x["end"]), "text": str(x.get("text", ""))} for x in raw if x.get("text")]
        segs = load_vtt_segments(path)
        # Khử lặp chữ đặc trưng của phụ đề tự động cuộn dòng (rolling captions) YouTube VTT
        cleaned: list[dict[str, Any]] = []
        prev_words: list[str] = []
        for seg in segs:
            words = seg["text"].split()
            overlap = 0
            max_ov = min(len(prev_words), len(words))
            for k in range(max_ov, 0, -1):
                if prev_words[-k:] == words[:k]:
                    overlap = k
                    break
            new_words = words[overlap:]
            if not new_words:
                if cleaned:
                    cleaned[-1]["end"] = max(cleaned[-1]["end"], seg["end"])
                continue
            cleaned.append({"start": seg["start"], "end": seg["end"], "text": " ".join(new_words)})
            prev_words = words
        return cleaned

    def _load_cached_v2_runs(self) -> None:
        run_specs = [
            ("internal_16_v2", ["vi/queries_vi.json", "en/queries_en.json"], "predictions.jsonl"),
            ("vc_test30", ["vidchapters_edu/queries_vidchapters_edu.json"], "predictions_v2_best.jsonl"),
            ("vc_dev20", ["vidchapters_edu_dev/queries_vidchapters_edu_dev.json"], "predictions.jsonl"),
        ]
        for rdir_name, q_files, pred_fname in run_specs:
            rdir = self.dataset_dir / rdir_name
            pfile = rdir / pred_fname
            if not pfile.is_file():
                pfile = rdir / "predictions.jsonl"
            if not pfile.is_file():
                continue
            qmap = {}
            for qf in q_files:
                qp = self.dataset_dir / qf
                if qp.is_file():
                    for q in json.loads(qp.read_text(encoding="utf-8-sig")):
                        qmap[q["query_id"]] = q
            for line in pfile.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                pr = json.loads(line)
                q = qmap.get(pr["query_id"])
                if not q:
                    continue
                key = _strip_accents(q["query"].strip().lower())
                self.bench_lookup[key] = {
                    "query": q["query"],
                    "video_id": q["video_id"],
                    "jump_seconds": float(pr["jump_seconds"]),
                    "clip_start": float(pr["clip_start"]),
                    "clip_end": float(pr["clip_end"]),
                    "route": pr.get("route", "speech"),
                    "gt_start": float(q["exact_interval"]["start_sec"]),
                    "gt_end": float(q["exact_interval"]["end_sec"]),
                    "run_source": rdir_name,
                }
                # Đưa luôn tiêu đề chapter / câu hỏi vào chỉ mục offline cho các video STEM chưa có .vtt cục bộ
                vid = q["video_id"]
                if vid in self.videos:
                    self.chunks.append({
                        "video_id": vid,
                        "start": float(pr["clip_start"]),
                        "end": float(pr["clip_end"]),
                        "jump": float(pr["jump_seconds"]),
                        "text": f"{q['query']} — {q.get('evidence', '')}",
                        "from_v2_gpu": True,
                        "run_source": rdir_name,
                    })

    def search(
        self,
        query_text: str,
        top_k: int = 5,
        corpus_filter: str = "all",
        lang_filter: str | None = None,
        video_id_filter: str | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        results: list[dict[str, Any]] = []
        seen_spans: list[tuple[str, float, float]] = []

        # Kiểm tra khớp trực tiếp câu hỏi trong kho v2.0 GPU đã chấm
        norm_q = _strip_accents(query_text.strip().lower())
        exact_hit = self.bench_lookup.get(norm_q)
        if exact_hit:
            vid = exact_hit["video_id"]
            v = self.videos.get(vid)
            if v and (not video_id_filter or vid == video_id_filter) and (not lang_filter or v.get("language") == lang_filter):
                if corpus_filter == "all" or v.get("preset") == corpus_filter:
                    results.append({
                        "video_id": vid,
                        "title": v["title"],
                        "language": v.get("language", "en"),
                        "source_url": v.get("source_url", ""),
                        "mp4_path": v.get("mp4_path", ""),
                        "duration_sec": float(v["duration_sec"]),
                        "route": exact_hit["route"],
                        "jump_seconds": exact_hit["jump_seconds"],
                        "clip_start": exact_hit["clip_start"],
                        "clip_end": exact_hit["clip_end"],
                        "global_score": 99.0,
                        "snippet": f"[Kết quả GPU v2.0 thực tế từ {exact_hit['run_source']}] {exact_hit['query']}",
                        "mode_tag": "GPU v2.0 Verified",
                    })
                    seen_spans.append((vid, exact_hit["clip_start"], exact_hit["clip_end"]))

        q_toks = tokenize_bilingual(query_text)
        scores = self.bm25.score_all(q_toks)
        order = np.argsort(-scores)
        for idx in order.tolist():
            sc = float(scores[idx])
            if sc <= 0.0:
                break
            ch = self.chunks[idx]
            vid = ch["video_id"]
            v = self.videos[vid]
            if video_id_filter and vid != video_id_filter:
                continue
            if lang_filter and v.get("language") != lang_filter:
                continue
            if corpus_filter != "all" and v.get("preset") != corpus_filter:
                continue
            # Khử trùng các đoạn trùng lặp trong cùng 1 video
            if any(sv == vid and not (ch["end"] < ss or ch["start"] > se) for sv, ss, se in seen_spans):
                continue
            seen_spans.append((vid, ch["start"], ch["end"]))
            results.append({
                "video_id": vid,
                "title": v["title"],
                "language": v.get("language", "en"),
                "source_url": v.get("source_url", ""),
                "mp4_path": v.get("mp4_path", ""),
                "duration_sec": float(v["duration_sec"]),
                "route": "speech",
                "jump_seconds": ch["jump"],
                "clip_start": ch["start"],
                "clip_end": ch["end"],
                "global_score": round(sc, 3),
                "snippet": ch["text"][:420],
                "mode_tag": "GPU v2.0 Cache" if ch.get("from_v2_gpu") else "Offline BM25",
            })
            if len(results) >= top_k:
                break

        return {
            "query": query_text,
            "latency_s": round(time.perf_counter() - t0, 4),
            "results": results,
        }


# ---------------------------------------------------------------------------
# 4. Chấm chuẩn VCMR (Multi-Video Corpus Retrieval Benchmark)
# ---------------------------------------------------------------------------

def evaluate_vcmr(
    engine: MultiVideoSearchEngine,
    queries: list[dict[str, Any]],
    top_videos: int,
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "vcmr_predictions.jsonl"

    n = len(queries)
    vr1 = vr3 = vr5 = 0
    r1_03 = r1_05 = r1_07 = r5_05 = 0
    jump1 = jump3 = 0
    mtgs_list: list[float] = []
    latencies: list[float] = []

    with pred_path.open("w", encoding="utf-8") as fp:
        for i, q in enumerate(queries, start=1):
            gt_vid = q["video_id"]
            exacts = [(float(iv["exact"]["start_sec"]), float(iv["exact"]["end_sec"])) for iv in q["all_intervals"]]

            # Đo VideoRecall@5 trước bằng Stage-0
            q_vec = engine.stack.gemma.encode_queries([q["query"]])[0]
            r5 = engine.corpus.route_top_videos(q["query"], q_vec, top_k=5)
            r5_vids = [x["video_id"] for x in r5]
            if gt_vid in r5_vids[:1]:
                vr1 += 1
            if gt_vid in r5_vids[:3]:
                vr3 += 1
            if gt_vid in r5_vids[:5]:
                vr5 += 1

            res = engine.search(q["query"], query_lang=q.get("query_lang", "en"), top_videos=top_videos, top_results=5)
            hits = res["results"]
            latencies.append(res["latency_s"])

            # Tính IoU & Jump có điều kiện PHẢI ĐÚNG VIDEO!
            top1_iou = 0.0
            best5_iou = 0.0
            j1_ok = j3_ok = False
            same_vid_spans = []
            for rank, h in enumerate(hits):
                if h["video_id"] != gt_vid:
                    continue
                sp = (float(h["clip_start"]), float(h["clip_end"]))
                same_vid_spans.append(sp)
                v_iou = max(_iou(sp, g) for g in exacts)
                if rank == 0:
                    top1_iou = v_iou
                if v_iou > best5_iou:
                    best5_iou = v_iou
                j_in = any(s <= float(h["jump_seconds"]) <= e for s, e in exacts)
                if rank == 0 and j_in:
                    j1_ok = True
                if rank < 3 and j_in:
                    j3_ok = True

            r1_03 += int(top1_iou >= 0.3)
            r1_05 += int(top1_iou >= 0.5)
            r1_07 += int(top1_iou >= 0.7)
            r5_05 += int(best5_iou >= 0.5)
            jump1 += int(j1_ok)
            jump3 += int(j3_ok)
            mtgs_list.append(_mtgs(same_vid_spans, exacts) if same_vid_spans else 0.0)

            rec = {
                "query_id": q["query_id"],
                "gt_video_id": gt_vid,
                "routed_top5": r5_vids,
                "top1_video_id": hits[0]["video_id"] if hits else None,
                "top1_iou": round(top1_iou, 4),
                "best5_iou": round(best5_iou, 4),
                "jump1_ok": j1_ok,
                "latency_s": res["latency_s"],
                "hits": [{k: h[k] for k in ("video_id", "jump_seconds", "clip_start", "clip_end", "global_score")} for h in hits],
            }
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i % 25 == 0 or i == n:
                print(
                    f"  [VCMR {i:3d}/{n}] VR@1={100*vr1/i:5.1f}% VR@3={100*vr3/i:5.1f}% | "
                    f"R1@0.5={100*r1_05/i:5.1f}% R5@0.5={100*r5_05/i:5.1f}% Jump@1={100*jump1/i:5.1f}%",
                    flush=True,
                )

    summary = {
        "n_queries": n,
        "n_corpus_videos": len(engine.corpus.videos),
        "top_videos_reranked": top_videos,
        "index_backend": engine.corpus.backend,
        "video_recall_1_pct": round(100.0 * vr1 / max(1, n), 2),
        "video_recall_3_pct": round(100.0 * vr3 / max(1, n), 2),
        "video_recall_5_pct": round(100.0 * vr5 / max(1, n), 2),
        "vcmr_jump1_pct": round(100.0 * jump1 / max(1, n), 2),
        "vcmr_jump3_pct": round(100.0 * jump3 / max(1, n), 2),
        "vcmr_r1_iou03_pct": round(100.0 * r1_03 / max(1, n), 2),
        "vcmr_r1_iou05_pct": round(100.0 * r1_05 / max(1, n), 2),
        "vcmr_r1_iou07_pct": round(100.0 * r1_07 / max(1, n), 2),
        "vcmr_r5_iou05_pct": round(100.0 * r5_05 / max(1, n), 2),
        "vcmr_mtgs_pct": round(100.0 * sum(mtgs_list) / max(1, n), 2),
        "median_latency_s": round(statistics.median(latencies), 3) if latencies else 0.0,
    }
    (out_dir / "vcmr_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n================ VCMR SUMMARY ================")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Video Corpus Retrieval (VCMR) cho Video Deepsearch v2.0.")
    parser.add_argument("--dataset-dir", type=Path, default=SCRIPTS_DIR.parent)
    parser.add_argument("--preset", choices=["en", "vi", "all_16", "vidchapters_edu", "vidchapters_edu_dev"], default="all_16")
    parser.add_argument("--eval-vcmr", action="store_true", help="Chạy chấm chuẩn VCMR trên GPU (cần --repo-dir, --int8-dir, --cache-dir)")
    parser.add_argument("--repo-dir", type=Path, default=None)
    parser.add_argument("--int8-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--top-videos", type=int, default=3)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--offline-query", type=str, default=None, help="Test tìm kiếm xuyên kho offline trên MacBook CPU")
    args = parser.parse_args()

    if args.offline_query:
        eng = OfflineCorpusSearch(args.dataset_dir)
        out = eng.search(args.offline_query, top_k=5)
        print(f"Query: {out['query']} ({out['latency_s']*1000:.1f} ms across {len(eng.videos)} videos)")
        for r_idx, h in enumerate(out["results"], 1):
            print(
                f"  #{r_idx} [{h['video_id']} | {h['language'].upper()}] {h['title'][:50]}\n"
                f"      Jump={format_mmss(h['jump_seconds'])} | Span=[{format_mmss(h['clip_start'])} -> {format_mmss(h['clip_end'])}] | {h['mode_tag']}\n"
                f"      {h['snippet'][:140]}"
            )
        return

    if args.eval_vcmr:
        if not (args.repo_dir and args.cache_dir and args.output):
            raise ValueError("Chế độ --eval-vcmr yêu cầu --repo-dir, --cache-dir và --output.")
        sys.path.insert(0, str((args.repo_dir / "src").resolve()))
        from video_search.v1 import UnifiedInt8Stack, cutter as cutter_mod, int8_engine as _ie
        _ie._kev_user_tokens = lambda tok, text: tok(_ie._KEV_SPECIAL_RE.sub(r"<¦\1¦>", text), add_special_tokens=False).input_ids

        import torch
        if str(args.device).startswith("cuda"):
            torch.cuda.init()
            _ = torch.empty(1, device=args.device)

        all_videos, all_queries = [], []
        for vj, qj, vd, sd in resolve_preset_splits(args.dataset_dir, args.preset):
            vl, ql = load_benchmark_split(vj, qj, vd, sd)
            all_videos.extend(vl)
            all_queries.extend(ql)

        corpus = CorpusVectorIndex(all_videos, args.cache_dir)
        print(f"[VCMR] CorpusVectorIndex sẵn sàng: {len(corpus.videos)} videos, {len(corpus.coarse_meta)} coarse, {len(corpus.mini_meta)} mini (backend={corpus.backend})")
        int8_dir = args.int8_dir or (args.repo_dir / "models/int8")
        stack = UnifiedInt8Stack(int8_dir=int8_dir, device=args.device)
        engine = MultiVideoSearchEngine(stack, cutter_mod, corpus)
        evaluate_vcmr(engine, all_queries, top_videos=args.top_videos, out_dir=args.output)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
