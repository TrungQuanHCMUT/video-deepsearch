#!/usr/bin/env python3
"""
Trích xuất tập benchmark bài giảng học thuật (STEM / CS / Math / Science / University)
từ VidChapters-7M (HuggingFace: lucas-ventura/chapter-llama) sang ĐÚNG định dạng JSON
của Video Deepsearch Benchmark (tương thích 100% với en/videos_en.json & en/queries_en.json).

Hỗ trợ:
  - Lọc video bài giảng/học thuật sạch (loại bỏ vlog, game, nhạc, DIY, reaction, tin tức...).
  - Lọc bỏ các chapter rác ("Intro", "Outro", "Sponsor", "Subscribe", quá ngắn <15s...).
  - Kiểm tra sẵn file MP4 gốc lưu trên HuggingFace (tải trực tiếp HTTPS không lo YouTube chặn).
  - Tùy chọn tải video MP4 (--download-videos) và xuất phụ đề .vtt từ ASR có sẵn (--download-asrs).

Ví dụ chạy:
  # 1) Tạo gói Pilot 30 video bài giảng từ official test split (chỉ tải metadata JSON, không tải MP4 nặng):
  python3 scripts/build_vidchapters_edu.py --split test --max-videos 30 --verify-hf-mp4

  # 2) Tạo gói Full (100-150 video) từ test hoặc eval split trên HPC lab + tải luôn MP4 & phụ đề:
  python3 scripts/build_vidchapters_edu.py --split eval --max-videos 150 --verify-hf-mp4 --download-videos --download-asrs

  # 3) Tải video MP4 sau khi đã tạo JSON (chạy trên HPC lab):
  python3 scripts/build_vidchapters_edu.py --download-only
"""

import argparse
import concurrent.futures
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

try:
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill
except ImportError:
    openpyxl = None

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "vidchapters_edu"
CACHE_DIR = OUT_DIR / ".cache"

HF_BASE = "https://huggingface.co/datasets/lucas-ventura/chapter-llama/resolve/main"
SPLIT_TO_CHAPTER_FILE = {
    "val": "docs/subset_data/chapters/chapters_sml300_val.json",
    "test": "docs/subset_data/chapters/chapters_test.json",
    "s_test": "docs/subset_data/chapters/chapters_s_test.json",
    "m_test": "docs/subset_data/chapters/chapters_m_test.json",
    "l_test": "docs/subset_data/chapters/chapters_l_test.json",
    "eval": "docs/subset_data/chapters/chapters_eval.json",
    "train_1k": "docs/subset_data/chapters/chapters_sml1k_train.json",
    "train_10k": "docs/subset_data/chapters/chapters_sml10k_train.json",
}
SPLIT_TO_ASR_FILE = {
    "val": "docs/subset_data/asrs/asrs_sml300_val.json",
    "test": "docs/subset_data/asrs/asrs_test.json",
    "s_test": "docs/subset_data/asrs/asrs_s_test.json",
    "m_test": "docs/subset_data/asrs/asrs_m_test.json",
    "l_test": "docs/subset_data/asrs/asrs_l_test.json",
    "eval": "docs/subset_data/asrs/asrs_eval.json",
    "train_1k": "docs/subset_data/asrs/asrs_sml1k_train.json",
    "train_10k": "docs/subset_data/asrs/asrs_sml10k_train.json",
}

DEFAULT_PAD_SEC = 15

# Bộ lọc chặt cho video bài giảng STEM / CS / Data / Toán / Lý / Hóa / Sinh / Đại học
STEM_POSITIVE_RE = re.compile(
    r"\b("
    r"algorithm|algorithms|data structure|data structures|leetcode|"
    r"machine learning|deep learning|neural network|artificial intelligence|data science|data analysis|"
    r"python|java\b|javascript|typescript|c\+\+|golang|rust programming|sql\b|mysql|postgresql|mongodb|database|"
    r"docker|kubernetes|linux|git hooks|git tutorial|github|django|fastapi|flask|pytorch|tensorflow|scikit|"
    r"matplotlib|pandas|numpy|nginx|operating system|computer science|computer network|cybersecurity|cryptography|"
    r"calculus|linear algebra|differential equation|probability|statistical analysis|statistics|discrete math|"
    r"geometry|trigonometry|matrix|determinant|eigenvalue|derivative|integral|fourier|laplace|bayes|regression|"
    r"gradient descent|backpropagation|big o|recursion|dynamic programming|binary tree|linked list|hash table|"
    r"graph theory|sorting|natural numbers|math foundations|"
    r"physics|ap physics|quantum|thermodynamics|electromagnetism|kinematics|snell.?s law|refraction|"
    r"chemistry|organic chemistry|biochemistry|boyle.?s law|stoichiometry|thermochemistry|"
    r"biology|genetics|neuroscience|anatomy|physiology|cell division|mitosis|photosynthesis|"
    r"macroeconomics|microeconomics|economics|econometrics|"
    r"crash course|khan academy|mit opencourseware|cs50|stanford|harvard|edureka|freecodecamp|homework tutor|"
    r"coding challenge|coding interview|lecture\s*\d+|chapter\s*\d+\s*[-:|]|exam solution|jee\b"
    r")\b",
    re.I,
)

# Loại trừ các từ khóa dễ lẫn tạp (DIY, game, nhạc, reaction, tin tức, xe cộ, tài chính cá nhân, đồ họa giải trí)
NOISE_TITLE_RE = re.compile(
    r"\b("
    r"tarot|oracle|zodiac|horoscope|gameplay|walkthrough|let.?s play|minecraft|fortnite|roblox|valorant|fifa|"
    r"pokemon|gta\b|watchmojo|unboxing|makeup|skincare|mukbang|asmr|vlog|haul|workout|yoga|meditation|"
    r"guitar|piano|drum|chords|song|album|remix|concert|karaoke|podcast|reaction|react to|we react|musicians|"
    r"tier list|ranking|top 10|movie|trailer|netflix|anime|manga|cooking|recipe|bake|fashion|hair|nails|"
    r"diy|cardboard|car |audi |bmw |toyota |ford |honda |jeep |chevy|wheel|engine oil|brake|rust removal|"
    r"enema|diving|juggle|tricking|kick|fishing|hunting|camping|bushcraft|gardening|crochet|knitting|origami|"
    r"watercolor|sketch|drawing|photoshop|premiere|after effects|blender|unity|unreal|davinci|canva|thumbnail|"
    r"crypto trading|forex|stock pick|bitcoin price|day trading|real estate|property investment|raise private finance|"
    r"trump|defamation|this week in|twc9|chromeos|crostini|internship|jobs\s*&\s*salary|what to expect|youtube analytics|"
    r"beat the algorithm|blow up your channel|blow up|daily quiz|test series|launched|"
    r"geek crash course|synthesizer|oberheim|wolverine|prometheus|power supply"
    r")\b",
    re.I,
)

# Loại bỏ chapter mở đầu / kết thúc / quảng cáo / không mang nội dung kiến thức cụ thể
JUNK_CHAPTER_RE = re.compile(
    r"^("
    r"intro(duction)?|outro|ending|end|conclusion|summary|recap|wrap[\s-]*up|closing|"
    r"welcome|start|beginning|opening|overview|agenda|topics?( covered)?|table of contents|"
    r"sponsor(ed|ship)?|ad|advertisement|promo(tion)?|patreon|merch|giveaway|channel|"
    r"subscribe|like\s*(&|and)\s*subscribe|thanks?( you)?( for watching)?|credits?|bloopers?|"
    r"q\s*&\s*a|questions?|homework|announcement|preview|teaser|next video|final thoughts?|links?|"
    r"re-?watch|review|code|demo|(example|problem|question|part|step|section|chapter|tip)\s*#?\d+"
    r")[\s!.:,-]*$",
    re.I,
)
JUNK_CHAPTER_CONTAINS_RE = re.compile(
    r"\b(sponsor|patreon|subscribe|merch|giveaway|bloopers|outro|credits|like and share|promo code|discount)\b",
    re.I,
)


def sec_to_mmss(sec: int) -> str:
    sec = max(0, int(round(sec)))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def sec_to_vtt_ts(sec: float) -> str:
    ms = max(0, int(round(sec * 1000)))
    s, ms = divmod(ms, 1000)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def download_cached_file(rel_path: str, local_name: Optional[str] = None) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dst = CACHE_DIR / (local_name or Path(rel_path).name)
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[CACHE] Dùng lại file đã tải: {dst}")
        return dst
    url = f"{HF_BASE}/{rel_path}"
    print(f"[FETCH] Đang tải {url} ...")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp = dst.with_suffix(dst.suffix + ".part")
        total = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
                    total += len(chunk)
        tmp.rename(dst)
    print(f"[FETCH] Xong ({total / 1e6:.2f} MB) -> {dst}")
    return dst


def clean_chapter_title(raw: str) -> str:
    t = re.sub(r"\s+", " ", (raw or "").strip())
    # Bỏ tiền tố đánh số kiểu "1. ", "02 - ", "Part 1: " nếu chỉ là số thứ tự thuần
    t = re.sub(r"^\d{1,2}\s*[.):\-–—]\s*", "", t).strip()
    return t


def is_valid_chapter(title: str, start_sec: int, end_sec: int, min_ch_dur: int, max_ch_dur: int) -> bool:
    dur = end_sec - start_sec
    if dur < min_ch_dur or dur > max_ch_dur:
        return False
    if len(title) < 3 or len(title) > 140:
        return False
    if not re.search(r"[A-Za-z]{2,}", title):
        return False
    if JUNK_CHAPTER_RE.match(title) or JUNK_CHAPTER_CONTAINS_RE.search(title):
        return False
    # Tránh chapter toàn chữ không phải Latin (ví dụ tiếng Nga/Ả Rập/Nhật/Hàn lẫn trong test set)
    non_ascii = sum(1 for c in title if ord(c) > 127)
    if non_ascii > max(3, len(title) * 0.25):
        return False
    return True


def parse_clean_chapters(
    raw_chapters: Dict[str, str],
    duration_sec: int,
    min_ch_dur: int = 15,
    max_ch_dur: int = 420,
) -> List[Tuple[int, int, str]]:
    if not isinstance(raw_chapters, dict) or not raw_chapters:
        return []
    pairs = []
    for k, v in raw_chapters.items():
        try:
            t = int(round(float(k)))
        except Exception:
            continue
        if 0 <= t < duration_sec:
            pairs.append((t, str(v or "")))
    pairs.sort(key=lambda x: x[0])

    # Khử trùng mốc thời gian
    dedup = []
    for t, title in pairs:
        if not dedup or t > dedup[-1][0]:
            dedup.append((t, title))

    cleaned = []
    for idx, (s, raw_title) in enumerate(dedup):
        e = dedup[idx + 1][0] if idx + 1 < len(dedup) else duration_sec
        e = min(e, duration_sec)
        title = clean_chapter_title(raw_title)
        if is_valid_chapter(title, s, e, min_ch_dur, max_ch_dur):
            cleaned.append((s, e, title))
    return cleaned


def infer_domain_tag(title: str) -> str:
    t = title.lower()
    if any(k in t for k in ["python", "java", "c++", "linux", "git", "nginx", "sql", "leetcode", "algorithm", "hash table", "linked list", "coding", "docker", "database", "data analysis", "machine learning", "deep learning", "neural"]):
        return "cs_programming_lecture"
    if any(k in t for k in ["calculus", "matrix", "determinant", "algebra", "derivative", "integral", "probability", "statistical", "math", "geometry", "trigonometry"]):
        return "math_lecture"
    if any(k in t for k in ["physics", "chemistry", "biology", "biochemistry", "anatomy", "physiology", "snell", "refraction", "boyle", "quantum", "thermodynamics"]):
        return "science_lecture"
    return "academic_lecture"


def check_hf_mp4(yt_id: str) -> Tuple[str, bool, int]:
    url = f"{HF_BASE}/videos/{yt_id[:2]}/{yt_id}.mp4"
    try:
        r = requests.head(url, allow_redirects=True, timeout=15)
        if r.status_code == 200:
            sz = int(r.headers.get("Content-Length", 0))
            return yt_id, True, sz
    except Exception:
        pass
    return yt_id, False, 0


def build_dataset(
    split: str,
    max_videos: int,
    min_dur: int,
    max_dur: int,
    min_chapters: int,
    min_ch_dur: int,
    max_ch_dur: int,
    verify_hf_mp4: bool,
    out_prefix: str,
    id_prefix: str = "vc",
    exclude_yt_ids: Optional[set] = None,
) -> Tuple[Path, Path]:
    if split not in SPLIT_TO_CHAPTER_FILE:
        raise ValueError(f"Split không hợp lệ: {split}. Chọn trong {list(SPLIT_TO_CHAPTER_FILE)}")

    ch_path = download_cached_file(SPLIT_TO_CHAPTER_FILE[split])
    with open(ch_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    exclude_set = exclude_yt_ids or set()
    print(f"[FILTER] Đang quét {len(raw_data):,} video trong split '{split}' (loại trừ {len(exclude_set)} video) ...")
    candidates = []
    for yt_id, info in raw_data.items():
        if yt_id in exclude_set:
            continue
        title = re.sub(r"\s+", " ", (info.get("title") or "").strip())
        if not title:
            continue
        # Bỏ tiêu đề không phải tiếng Anh/Latin
        if sum(1 for c in title if ord(c) > 127) > max(4, len(title) * 0.20):
            continue
        dur = int(round(float(info.get("duration") or 0)))
        if not (min_dur <= dur <= max_dur):
            continue
        if NOISE_TITLE_RE.search(title):
            continue
        if not STEM_POSITIVE_RE.search(title):
            continue

        clean_chaps = parse_clean_chapters(
            info.get("chapters") or {},
            duration_sec=dur,
            min_ch_dur=min_ch_dur,
            max_ch_dur=max_ch_dur,
        )
        if len(clean_chaps) < min_chapters:
            continue

        # Loại video có nhiều chapter tên trùng hệt nhau (kiểu spam "Example", "Step")
        unique_titles = {c[2].lower() for c in clean_chaps}
        if len(unique_titles) < min_chapters:
            continue

        candidates.append({
            "youtube_id": yt_id,
            "title": title,
            "channel_id": str(info.get("channel_id") or "").strip(),
            "duration_sec": dur,
            "view_count": int(info.get("view_count") or 0),
            "chapters": clean_chaps,
        })

    # Ưu tiên video chất lượng cao (view_count cao, đa dạng kênh - tối đa 3 video/kênh để không lệch 1 kênh)
    candidates.sort(key=lambda x: (-x["view_count"], -len(x["chapters"])))
    diverse = []
    ch_counts = Counter()
    for c in candidates:
        cid = c["channel_id"] or c["youtube_id"]
        if ch_counts[cid] >= 3:
            continue
        ch_counts[cid] += 1
        diverse.append(c)

    print(f"[FILTER] Tìm thấy {len(candidates)} ứng viên STEM sạch ({len(diverse)} sau khi giới hạn <=3 video/kênh).")

    selected = []
    if verify_hf_mp4:
        check_pool = diverse[: max(max_videos * 2, max_videos + 20)]
        print(f"[VERIFY] Đang kiểm tra file MP4 trực tiếp trên HuggingFace cho {len(check_pool)} ứng viên ...")
        avail_map = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            for yt_id, ok, sz in ex.map(check_hf_mp4, [c["youtube_id"] for c in check_pool]):
                avail_map[yt_id] = (ok, sz)
        for c in check_pool:
            ok, sz = avail_map.get(c["youtube_id"], (False, 0))
            if ok:
                c["hf_mp4_bytes"] = sz
                selected.append(c)
                if len(selected) >= max_videos:
                    break
        print(f"[VERIFY] Đã chọn {len(selected)}/{max_videos} video có sẵn MP4 trên HuggingFace.")
    else:
        selected = diverse[:max_videos]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    videos_out = []
    queries_out = []
    q_counter = 1

    for v_idx, c in enumerate(selected, start=1):
        vid = f"{id_prefix}_{v_idx:03d}"
        yt_id = c["youtube_id"]
        dur = c["duration_sec"]
        vtype = infer_domain_tag(c["title"])
        hf_url = f"{HF_BASE}/videos/{yt_id[:2]}/{yt_id}.mp4"

        videos_out.append({
            "video_id": vid,
            "youtube_id": yt_id,
            "title": c["title"],
            "channel": c["channel_id"],
            "source_url": f"https://www.youtube.com/watch?v={yt_id}",
            "hf_mp4_url": hf_url,
            "hf_mp4_mb": round(c.get("hf_mp4_bytes", 0) / 1e6, 2) if c.get("hf_mp4_bytes") else None,
            "hf_split": split,
            "duration_sec": dur,
            "duration_str": sec_to_mmss(dur),
            "language": "en",
            "video_type": vtype,
            "difficulty": "medium" if dur <= 1200 else "hard",
            "has_manual_sub": False,
            "has_auto_sub": True,
            "view_count": c["view_count"],
            "notes": f"VidChapters-7M ({split}) | {len(c['chapters'])} clean chapters",
        })

        # Gom các chapter trùng tiêu đề (nếu có) thành multi-occurrence, ngược lại mỗi chapter = 1 query
        title_groups: Dict[str, List[Tuple[int, int, str]]] = {}
        order_keys: List[str] = []
        for s, e, ch_title in c["chapters"]:
            key = ch_title.lower()
            if key not in title_groups:
                title_groups[key] = []
                order_keys.append(key)
            title_groups[key].append((s, e, ch_title))

        for key in order_keys:
            occs = title_groups[key]
            qtext = occs[0][2]
            all_intervals = []
            for es, ee, _ in occs:
                als = max(0, es - DEFAULT_PAD_SEC)
                ale = min(dur, ee + DEFAULT_PAD_SEC)
                all_intervals.append({
                    "exact": {
                        "start_sec": es,
                        "end_sec": ee,
                        "start_str": sec_to_mmss(es),
                        "end_str": sec_to_mmss(ee),
                    },
                    "allowed": {
                        "start_sec": als,
                        "end_sec": ale,
                        "start_str": sec_to_mmss(als),
                        "end_str": sec_to_mmss(ale),
                    },
                })

            word_cnt = len(qtext.split())
            qstyle = "short_keyword" if word_cnt <= 3 else "keyword"
            span0 = occs[0][1] - occs[0][0]
            diff = "easy" if span0 >= 60 else ("medium" if span0 >= 30 else "hard")

            queries_out.append({
                "query_id": f"{id_prefix}_q{q_counter:04d}",
                "video_id": vid,
                "query": qtext,
                "query_lang": "en",
                "query_style": qstyle,
                "target_modality": ["speech", "visual"],
                "difficulty": diff,
                "variant_group": None,
                "exact_interval": all_intervals[0]["exact"],
                "allowed_interval": all_intervals[0]["allowed"],
                "all_intervals": all_intervals,
                "num_occurrences": len(all_intervals),
                "evidence": f"Creator-annotated YouTube chapter in VidChapters-7M ({yt_id}): '{qtext}'",
                "status": "creator_chapter",
            })
            q_counter += 1

    videos_path = OUT_DIR / f"videos_{out_prefix}.json"
    queries_path = OUT_DIR / f"queries_{out_prefix}.json"
    summary_path = OUT_DIR / f"manifest_{out_prefix}.txt"

    with open(videos_path, "w", encoding="utf-8") as f:
        json.dump(videos_out, f, ensure_ascii=False, indent=2)
    with open(queries_path, "w", encoding="utf-8") as f:
        json.dump(queries_out, f, ensure_ascii=False, indent=2)

    total_sec = sum(v["duration_sec"] for v in videos_out)
    total_mb = sum((v["hf_mp4_mb"] or 0) for v in videos_out)
    durs = [q["exact_interval"]["end_sec"] - q["exact_interval"]["start_sec"] for q in queries_out]
    med_dur = sorted(durs)[len(durs) // 2] if durs else 0
    mean_dur = (sum(durs) / len(durs)) if durs else 0.0

    lines = [
        f"=== VidChapters-7M STEM Lecture Benchmark ({out_prefix}) ===",
        f"Source split       : {split} (lucas-ventura/chapter-llama)",
        f"Videos             : {len(videos_out)} ({sec_to_mmss(total_sec)} | ~{total_sec/3600:.2f} hours)",
        f"Total HF MP4 size  : ~{total_mb:.1f} MB ({total_mb/1024:.2f} GB)" if total_mb else "Total HF MP4 size  : (not checked)",
        f"Queries (chapters) : {len(queries_out)}",
        f"Domain breakdown   : {dict(Counter(v['video_type'] for v in videos_out))}",
        f"Query styles       : {dict(Counter(q['query_style'] for q in queries_out))}",
        f"Chapter duration   : min={min(durs) if durs else 0}s, median={med_dur}s, mean={mean_dur:.1f}s, max={max(durs) if durs else 0}s",
        "",
        "--- Selected Videos ---",
    ]
    q_per_vid = Counter(q["video_id"] for q in queries_out)
    for v in videos_out:
        mb_str = f"{v['hf_mp4_mb']:5.1f}MB" if v["hf_mp4_mb"] is not None else "  N/A  "
        lines.append(
            f"{v['video_id']} | {v['youtube_id']} | {v['duration_str']:>5s} | "
            f"{q_per_vid[v['video_id']]:2d}q | {mb_str} | [{v['video_type']:22s}] {v['title']}"
        )

    summary_text = "\n".join(lines) + "\n"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_text)

    print("\n" + summary_text)
    xlsx_path = export_excel(videos_out, queries_out, out_prefix=out_prefix)
    print(f"Đã lưu:\n  - {videos_path}\n  - {queries_path}\n  - {summary_path}")
    if xlsx_path:
        print(f"  - {xlsx_path}")
    return videos_path, queries_path


def export_excel(videos_out: List[dict], queries_out: List[dict], out_prefix: str) -> Optional[Path]:
    """Xuất file Excel cùng cấu trúc benchmark_input.xlsx kèm link YouTube jump_url để check nhanh."""
    if openpyxl is None:
        print("[WARN] Thiếu openpyxl nên bỏ qua bước xuất Excel (cài bằng: pip install openpyxl).")
        return None

    wb = openpyxl.Workbook()
    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
    link_font = Font(color="0563C1", underline="single")

    # Sheet 1: videos_<prefix>
    ws_v = wb.active
    ws_v.title = f"videos_{out_prefix}"[:31]
    v_headers = [
        "video_id", "youtube_id", "title", "channel", "source_url",
        "duration_sec", "language", "video_type", "difficulty",
        "has_manual_sub", "has_auto_sub", "notes", "hf_mp4_url", "hf_mp4_mb",
    ]
    ws_v.append(v_headers)
    for col_idx in range(1, len(v_headers) + 1):
        cell = ws_v.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")

    yt_map = {}
    for row_idx, v in enumerate(videos_out, start=2):
        yt_map[v["video_id"]] = v["youtube_id"]
        ws_v.append([
            v["video_id"], v["youtube_id"], v["title"], v["channel"], v["source_url"],
            v["duration_sec"], v["language"], v["video_type"], v["difficulty"],
            v["has_manual_sub"], v["has_auto_sub"], v["notes"],
            v.get("hf_mp4_url") or "", v.get("hf_mp4_mb"),
        ])
        for link_col in (5, 13):
            c = ws_v.cell(row=row_idx, column=link_col)
            if c.value:
                c.hyperlink = str(c.value)
                c.font = link_font

    ws_v.freeze_panes = "A2"
    v_widths = [10, 14, 52, 26, 44, 13, 10, 24, 11, 15, 13, 40, 62, 11]
    for idx, w in enumerate(v_widths, start=1):
        ws_v.column_dimensions[openpyxl.utils.get_column_letter(idx)].width = w

    # Sheet 2: queries_<prefix>
    ws_q = wb.create_sheet(title=f"queries_{out_prefix}"[:31])
    q_headers = [
        "query_id", "video_id", "query", "query_style", "modality",
        "difficulty", "variant_group", "exact_start", "exact_end",
        "allowed_start", "allowed_end", "evidence", "status", "jump_url",
    ]
    ws_q.append(q_headers)
    for col_idx in range(1, len(q_headers) + 1):
        cell = ws_q.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for row_idx, q in enumerate(queries_out, start=2):
        ex_starts = "; ".join(iv["exact"]["start_str"] for iv in q["all_intervals"])
        ex_ends = "; ".join(iv["exact"]["end_str"] for iv in q["all_intervals"])
        al_starts = "; ".join(iv["allowed"]["start_str"] for iv in q["all_intervals"])
        al_ends = "; ".join(iv["allowed"]["end_str"] for iv in q["all_intervals"])
        yt_id = yt_map.get(q["video_id"], "")
        t0 = q["exact_interval"]["start_sec"]
        jump_url = f"https://www.youtube.com/watch?v={yt_id}&t={t0}s" if yt_id else ""

        ws_q.append([
            q["query_id"],
            q["video_id"],
            q["query"],
            q["query_style"],
            ", ".join(q["target_modality"]),
            q["difficulty"],
            q["variant_group"] or "",
            ex_starts,
            ex_ends,
            al_starts,
            al_ends,
            q["evidence"],
            q["status"],
            jump_url,
        ])
        # Ép cột timestamp là Text (@) để Excel không tự biến '01:42' thành kiểu giờ
        for ts_col in (8, 9, 10, 11):
            ws_q.cell(row=row_idx, column=ts_col).number_format = "@"
        if jump_url:
            c = ws_q.cell(row=row_idx, column=14)
            c.hyperlink = jump_url
            c.font = link_font

    ws_q.freeze_panes = "A2"
    q_widths = [11, 10, 44, 15, 16, 11, 14, 13, 13, 14, 14, 52, 16, 48]
    for idx, w in enumerate(q_widths, start=1):
        ws_q.column_dimensions[openpyxl.utils.get_column_letter(idx)].width = w

    xlsx_path = OUT_DIR / f"{out_prefix}_input.xlsx"
    wb.save(xlsx_path)
    return xlsx_path


def parse_ts_cell(val) -> List[int]:
    if val is None or str(val).strip() == "":
        return []
    out = []
    for part in str(val).split(";"):
        s = part.strip()
        if not s:
            continue
        if s.isdigit():
            out.append(int(s))
        else:
            ps = s.split(":")
            if len(ps) == 2:
                out.append(int(ps[0]) * 60 + int(ps[1]))
            elif len(ps) == 3:
                out.append(int(ps[0]) * 3600 + int(ps[1]) * 60 + int(ps[2]))
            else:
                raise ValueError(f"Không đọc được timestamp '{s}'")
    return out


def sync_from_excel(out_prefix: str) -> Tuple[Path, Path]:
    """Đọc lại file Excel sau khi bạn đã kiểm tra/xóa/sửa dòng rồi cập nhật ngược ra 2 file JSON."""
    if openpyxl is None:
        raise RuntimeError("Cần openpyxl để đọc file Excel.")
    xlsx_path = OUT_DIR / f"{out_prefix}_input.xlsx"
    if not xlsx_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {xlsx_path}")

    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws_v = wb[wb.sheetnames[0]]
    ws_q = wb[wb.sheetnames[1]]

    def sheet_to_dicts(ws):
        rows = list(ws.iter_rows(values_only=True))
        headers = [str(h).strip() if h is not None else "" for h in rows[0]]
        res = []
        for r in rows[1:]:
            if all(c is None or str(c).strip() == "" for c in r):
                continue
            res.append({headers[i]: (r[i] if i < len(r) else None) for i in range(len(headers)) if headers[i]})
        return res

    v_rows = sheet_to_dicts(ws_v)
    q_rows = sheet_to_dicts(ws_q)

    videos_out = []
    dur_map = {}
    for r in v_rows:
        vid = str(r.get("video_id") or "").strip()
        if not vid:
            continue
        dur = int(round(float(r.get("duration_sec") or 0)))
        dur_map[vid] = dur
        videos_out.append({
            "video_id": vid,
            "youtube_id": str(r.get("youtube_id") or "").strip(),
            "title": str(r.get("title") or "").strip(),
            "channel": str(r.get("channel") or "").strip(),
            "source_url": str(r.get("source_url") or "").strip(),
            "hf_mp4_url": str(r.get("hf_mp4_url") or "").strip() or None,
            "hf_mp4_mb": float(r["hf_mp4_mb"]) if r.get("hf_mp4_mb") not in (None, "") else None,
            "duration_sec": dur,
            "duration_str": sec_to_mmss(dur),
            "language": str(r.get("language") or "en").strip(),
            "video_type": str(r.get("video_type") or "academic_lecture").strip(),
            "difficulty": str(r.get("difficulty") or "medium").strip().lower(),
            "has_manual_sub": str(r.get("has_manual_sub")).strip().lower() in {"true", "1", "yes"},
            "has_auto_sub": str(r.get("has_auto_sub")).strip().lower() in {"true", "1", "yes"},
            "notes": str(r.get("notes") or "").strip(),
        })

    queries_out = []
    for r in q_rows:
        qid = str(r.get("query_id") or "").strip()
        vid = str(r.get("video_id") or "").strip()
        qtext = str(r.get("query") or "").strip()
        if not qid or not qtext or vid not in dur_map:
            continue
        dur = dur_map[vid]
        es_list = parse_ts_cell(r.get("exact_start"))
        ee_list = parse_ts_cell(r.get("exact_end"))
        as_list = parse_ts_cell(r.get("allowed_start"))
        ae_list = parse_ts_cell(r.get("allowed_end"))
        if not es_list or len(es_list) != len(ee_list):
            continue
        all_intervals = []
        for i in range(len(es_list)):
            es, ee = es_list[i], min(ee_list[i], dur)
            als = as_list[i] if i < len(as_list) else max(0, es - DEFAULT_PAD_SEC)
            ale = ae_list[i] if i < len(ae_list) else min(dur, ee + DEFAULT_PAD_SEC)
            all_intervals.append({
                "exact": {"start_sec": es, "end_sec": ee, "start_str": sec_to_mmss(es), "end_str": sec_to_mmss(ee)},
                "allowed": {"start_sec": als, "end_sec": ale, "start_str": sec_to_mmss(als), "end_str": sec_to_mmss(ale)},
            })
        mods = [m.strip().lower() for m in str(r.get("modality") or "speech, visual").split(",") if m.strip()]
        queries_out.append({
            "query_id": qid,
            "video_id": vid,
            "query": qtext,
            "query_lang": "en",
            "query_style": str(r.get("query_style") or "keyword").strip().lower(),
            "target_modality": mods,
            "difficulty": str(r.get("difficulty") or "medium").strip().lower(),
            "variant_group": str(r.get("variant_group") or "").strip() or None,
            "exact_interval": all_intervals[0]["exact"],
            "allowed_interval": all_intervals[0]["allowed"],
            "all_intervals": all_intervals,
            "num_occurrences": len(all_intervals),
            "evidence": str(r.get("evidence") or "").strip(),
            "status": str(r.get("status") or "creator_chapter").strip().lower(),
        })

    videos_path = OUT_DIR / f"videos_{out_prefix}.json"
    queries_path = OUT_DIR / f"queries_{out_prefix}.json"
    with open(videos_path, "w", encoding="utf-8") as f:
        json.dump(videos_out, f, ensure_ascii=False, indent=2)
    with open(queries_path, "w", encoding="utf-8") as f:
        json.dump(queries_out, f, ensure_ascii=False, indent=2)
    print(f"[SYNC] Đã đồng bộ từ {xlsx_path} -> {len(videos_out)} videos, {len(queries_out)} queries.")
    return videos_path, queries_path


def download_videos_from_json(videos_path: Path, video_ids: Optional[List[str]] = None, prefer_hf: bool = True):
    with open(videos_path, "r", encoding="utf-8") as f:
        videos = json.load(f)
    if video_ids:
        id_set = set(video_ids)
        videos = [v for v in videos if v["video_id"] in id_set]

    vid_dir = OUT_DIR / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    yt_dlp = shutil.which("yt-dlp")

    ok_cnt = 0
    for v in videos:
        vid = v["video_id"]
        dst = vid_dir / f"{vid}.mp4"
        if dst.exists() and dst.stat().st_size > 100_000:
            print(f"[SKIP] {dst.name} đã tồn tại ({dst.stat().st_size / 1e6:.1f} MB)")
            ok_cnt += 1
            continue

        downloaded = False
        if prefer_hf and v.get("hf_mp4_url"):
            try:
                print(f"[HF-DL] {vid} ({v['youtube_id']}) <- {v['hf_mp4_url']}")
                with requests.get(v["hf_mp4_url"], stream=True, timeout=180) as r:
                    if r.status_code == 200:
                        tmp = dst.with_suffix(".mp4.part")
                        with open(tmp, "wb") as f:
                            for chunk in r.iter_content(chunk_size=1024 * 512):
                                if chunk:
                                    f.write(chunk)
                        tmp.rename(dst)
                        downloaded = True
                        ok_cnt += 1
                        print(f"        OK ({dst.stat().st_size / 1e6:.1f} MB)")
            except Exception as e:
                print(f"        [WARN] Lỗi tải HF: {e}")

        if not downloaded and yt_dlp:
            print(f"[YT-DLP] Fallback tải từ YouTube cho {vid} ({v['source_url']}) ...")
            cmd = [
                yt_dlp,
                "-f",
                "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best",
                "--merge-output-format",
                "mp4",
                "-o",
                str(vid_dir / f"{vid}.%(ext)s"),
                v["source_url"],
            ]
            res = subprocess.run(cmd, check=False)
            if res.returncode == 0 and dst.exists():
                ok_cnt += 1

    print(f"\n[DONE] Đã có {ok_cnt}/{len(videos)} file MP4 trong {vid_dir}")


def export_asrs_to_vtt(videos_path: Path, split: str):
    if split not in SPLIT_TO_ASR_FILE:
        print(f"[WARN] Không có file ASR tương ứng cho split '{split}'.")
        return
    with open(videos_path, "r", encoding="utf-8") as f:
        videos = json.load(f)

    asr_path = download_cached_file(SPLIT_TO_ASR_FILE[split])
    print(f"[ASR] Đang đọc {asr_path} ...")
    with open(asr_path, "r", encoding="utf-8") as f:
        asrs = json.load(f)

    sub_dir = OUT_DIR / "subtitles"
    sub_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for v in videos:
        yt_id = v["youtube_id"]
        vid = v["video_id"]
        entry = asrs.get(yt_id)
        if not entry:
            continue
        texts = entry.get("text") or []
        starts = entry.get("start") or []
        ends = entry.get("end") or []
        n = min(len(texts), len(starts), len(ends))
        if n == 0:
            continue

        # Xuất cả .vtt lẫn .json (giống chuẩn (start, end, text) cho pipeline)
        vtt_lines = ["WEBVTT", ""]
        segs = []
        for i in range(n):
            t = str(texts[i]).strip()
            s, e = float(starts[i]), float(ends[i])
            if not t:
                continue
            vtt_lines.append(f"{sec_to_vtt_ts(s)} --> {sec_to_vtt_ts(e)}")
            vtt_lines.append(t)
            vtt_lines.append("")
            segs.append({"start": round(s, 3), "end": round(e, 3), "text": t})

        with open(sub_dir / f"{vid}.en.vtt", "w", encoding="utf-8") as f:
            f.write("\n".join(vtt_lines))
        with open(sub_dir / f"{vid}.asr.json", "w", encoding="utf-8") as f:
            json.dump(segs, f, ensure_ascii=False, indent=2)
        saved += 1

    print(f"[ASR] Đã xuất {saved}/{len(videos)} file phụ đề (.en.vtt & .asr.json) vào {sub_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Tạo tập benchmark bài giảng STEM từ VidChapters-7M theo đúng schema Video Deepsearch."
    )
    parser.add_argument("--split", choices=list(SPLIT_TO_CHAPTER_FILE.keys()), default="test")
    parser.add_argument("--max-videos", type=int, default=30, help="Số video tối đa cần chọn (mặc định 30 cho Pilot)")
    parser.add_argument("--min-dur", type=int, default=300, help="Thời lượng video tối thiểu (giây, mặc định 300 = 5p)")
    parser.add_argument("--max-dur", type=int, default=2400, help="Thời lượng video tối đa (giây, mặc định 2400 = 40p)")
    parser.add_argument("--min-chapters", type=int, default=4, help="Số chapter sạch tối thiểu mỗi video")
    parser.add_argument("--min-ch-dur", type=int, default=15, help="Độ dài chapter tối thiểu (giây)")
    parser.add_argument("--max-ch-dur", type=int, default=420, help="Độ dài chapter tối đa (giây)")
    parser.add_argument("--verify-hf-mp4", action="store_true", help="Kiểm tra sẵn MP4 có tồn tại trên HuggingFace")
    parser.add_argument("--out-dir", default="vidchapters_edu", help="Thư mục đầu ra (mặc định vidchapters_edu, vd: vidchapters_edu_dev)")
    parser.add_argument("--out-prefix", default="vidchapters_edu", help="Tiền tố tên file đầu ra")
    parser.add_argument("--id-prefix", default="vc", help="Tiền tố video_id & query_id (mặc định vc; dùng vcd cho tập dev)")
    parser.add_argument("--exclude-videos-json", type=Path, default=None, help="File videos_*.json cần loại trừ youtube_id để không trùng tập test")
    parser.add_argument("--download-videos", action="store_true", help="Tải luôn các file MP4 (khuyên chạy trên HPC)")
    parser.add_argument("--download-asrs", action="store_true", help="Xuất luôn phụ đề .vtt/.asr.json từ ASR có sẵn trên HF")
    parser.add_argument("--download-only", action="store_true", help="Chỉ tải MP4 từ file videos_<prefix>.json đã tạo")
    parser.add_argument("--from-excel", action="store_true", help="Đọc lại file <prefix>_input.xlsx sau khi bạn đã sửa/xóa dòng để cập nhật JSON")
    parser.add_argument("--video-id", nargs="*", help="Chỉ tải một vài video_id cụ thể, vd: vc_001 vc_002")
    args = parser.parse_args()

    global OUT_DIR
    out_p = Path(args.out_dir)
    OUT_DIR = out_p if out_p.is_absolute() else (BASE_DIR / out_p)

    exclude_yt_ids = set()
    if args.exclude_videos_json and args.exclude_videos_json.is_file():
        excl = json.loads(args.exclude_videos_json.read_text(encoding="utf-8"))
        if isinstance(excl, dict):
            exclude_yt_ids = set(excl.keys())
        else:
            exclude_yt_ids = {v["youtube_id"] for v in excl if v.get("youtube_id")}

    videos_path = OUT_DIR / f"videos_{args.out_prefix}.json"
    if args.from_excel:
        videos_path, _ = sync_from_excel(out_prefix=args.out_prefix)
    elif not args.download_only:
        videos_path, _ = build_dataset(
            split=args.split,
            max_videos=args.max_videos,
            min_dur=args.min_dur,
            max_dur=args.max_dur,
            min_chapters=args.min_chapters,
            min_ch_dur=args.min_ch_dur,
            max_ch_dur=args.max_ch_dur,
            verify_hf_mp4=args.verify_hf_mp4,
            out_prefix=args.out_prefix,
            id_prefix=args.id_prefix,
            exclude_yt_ids=exclude_yt_ids,
        )

    if args.download_videos or args.download_only:
        download_videos_from_json(videos_path, video_ids=args.video_id)
    if args.download_asrs:
        export_asrs_to_vtt(videos_path, split=args.split)


if __name__ == "__main__":
    main()
