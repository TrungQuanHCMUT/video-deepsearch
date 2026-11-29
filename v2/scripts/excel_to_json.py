#!/usr/bin/env python3
"""
Chuyển file benchmark_input.xlsx thành các file JSON chuẩn cho 2 tập EN và VI:
  - en/videos_en.json, en/queries_en.json
  - vi/videos_vi.json, vi/queries_vi.json

Hỗ trợ:
  - Nhập mốc thời gian theo số giây (VD: 334) hoặc dạng mm:ss / hh:mm:ss (VD: "05:34").
  - Nhiều khoảng thời gian cho cùng 1 câu (khi 1 từ khóa ngắn xuất hiện ở nhiều đoạn),
    phân tách bằng dấu chấm phẩy ";" (VD: exact_start="04:45; 09:43; 12:41").
  - Nếu để trống allowed_start / allowed_end, script tự động đệm ±15 giây (khớp chunk 15s).
"""

import datetime
import json
from collections import Counter
from pathlib import Path

import openpyxl

BASE_DIR = Path(__file__).resolve().parent.parent
EXCEL_PATH = BASE_DIR / "benchmark_input.xlsx"
DEFAULT_PAD_SEC = 15

VALID_STYLES = {"short_keyword", "keyword", "question", "paraphrase", "visual_desc"}
VALID_MODALITIES = {"speech", "ocr", "visual"}
VALID_DIFFICULTIES = {"easy", "medium", "hard"}


def parse_single_timestamp(val, field_name: str, row_idx: int):
    if val is None or str(val).strip() == "":
        return None
    if isinstance(val, (int, float)):
        return int(round(val))
    if isinstance(val, datetime.time):
        raise ValueError(
            f"Dòng {row_idx} cột '{field_name}': Excel đã tự đổi thành kiểu giờ ({val}). "
            f"Hãy định dạng cột là Text (@) rồi gõ lại dạng '05:34' hoặc nhập số giây."
        )
    s = str(val).strip()
    if s.isdigit():
        return int(s)
    parts = s.split(":")
    if len(parts) == 2 and all(p.isdigit() for p in parts):
        return int(parts[0]) * 60 + int(parts[1])
    if len(parts) == 3 and all(p.isdigit() for p in parts):
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    raise ValueError(
        f"Dòng {row_idx} cột '{field_name}': Không đọc được mốc thời gian '{val}'. "
        f"Dùng số giây (vd: 334) hoặc dạng 'mm:ss' (vd: '05:34')."
    )


def parse_timestamp_list(val, field_name: str, row_idx: int):
    if val is None or str(val).strip() == "":
        return []
    if isinstance(val, (int, float, datetime.time)):
        return [parse_single_timestamp(val, field_name, row_idx)]
    parts = [p.strip() for p in str(val).split(";") if p.strip()]
    return [parse_single_timestamp(p, field_name, row_idx) for p in parts]


def sec_to_mmss(sec: int) -> str:
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def parse_bool(val) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"true", "1", "yes", "có", "co"}


def read_sheet_dicts(wb, sheet_name: str):
    ws = wb[sheet_name]
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return []
    headers = [str(h).strip() if h is not None else "" for h in rows[0]]
    result = []
    for idx, row in enumerate(rows[1:], start=2):
        if all(c is None or str(c).strip() == "" for c in row):
            continue
        item = {headers[i]: row[i] if i < len(row) else None for i in range(len(headers)) if headers[i]}
        item["_row"] = idx
        result.append(item)
    return result


def process_language(wb, lang: str):
    video_rows = read_sheet_dicts(wb, f"videos_{lang}")
    query_rows = read_sheet_dicts(wb, f"queries_{lang}")

    videos = []
    video_map = {}
    for r in video_rows:
        vid = str(r.get("video_id", "")).strip()
        if not vid:
            continue
        dur = parse_single_timestamp(r.get("duration_sec"), "duration_sec", r["_row"])
        v_obj = {
            "video_id": vid,
            "youtube_id": str(r.get("youtube_id", "")).strip(),
            "title": str(r.get("title", "")).strip(),
            "channel": str(r.get("channel", "")).strip(),
            "source_url": str(r.get("source_url", "")).strip(),
            "duration_sec": dur,
            "duration_str": sec_to_mmss(dur) if dur is not None else "",
            "language": str(r.get("language", lang)).strip(),
            "video_type": str(r.get("video_type", "")).strip(),
            "difficulty": str(r.get("difficulty", "")).strip().lower(),
            "has_manual_sub": parse_bool(r.get("has_manual_sub", False)),
            "has_auto_sub": parse_bool(r.get("has_auto_sub", False)),
            "notes": str(r.get("notes") or "").strip(),
        }
        videos.append(v_obj)
        video_map[vid] = v_obj

    queries = []
    skipped_drafts = 0
    errors = []

    for r in query_rows:
        row_idx = r["_row"]
        qid = str(r.get("query_id") or "").strip()
        vid = str(r.get("video_id") or "").strip()
        qtext = str(r.get("query") or "").strip()
        if not qid or not qtext:
            continue

        if vid not in video_map:
            errors.append(f"[queries_{lang} dòng {row_idx}] video_id '{vid}' không tồn tại trong videos_{lang}.")
            continue

        try:
            ex_starts = parse_timestamp_list(r.get("exact_start"), "exact_start", row_idx)
            ex_ends = parse_timestamp_list(r.get("exact_end"), "exact_end", row_idx)
            al_starts = parse_timestamp_list(r.get("allowed_start"), "allowed_start", row_idx)
            al_ends = parse_timestamp_list(r.get("allowed_end"), "allowed_end", row_idx)
        except ValueError as e:
            errors.append(f"[queries_{lang}] {e}")
            continue

        if not ex_starts or not ex_ends:
            skipped_drafts += 1
            continue

        if len(ex_starts) != len(ex_ends):
            errors.append(
                f"[queries_{lang} dòng {row_idx}] số lượng exact_start ({len(ex_starts)}) "
                f"khác exact_end ({len(ex_ends)})."
            )
            continue

        n = len(ex_starts)
        dur = video_map[vid]["duration_sec"]
        if al_starts and len(al_starts) != n:
            errors.append(f"[queries_{lang} dòng {row_idx}] số lượng allowed_start ({len(al_starts)}) != {n}.")
            continue
        if al_ends and len(al_ends) != n:
            errors.append(f"[queries_{lang} dòng {row_idx}] số lượng allowed_end ({len(al_ends)}) != {n}.")
            continue

        all_intervals = []
        row_bad = False
        for i in range(n):
            es, ee = ex_starts[i], ex_ends[i]
            if es < 0 or es > ee:
                errors.append(f"[queries_{lang} dòng {row_idx}] khoảng #{i+1}: exact_start ({es}) > exact_end ({ee}).")
                row_bad = True
                break
            if dur is not None and ee > dur:
                errors.append(f"[queries_{lang} dòng {row_idx}] khoảng #{i+1}: exact_end ({ee}) > duration ({dur}s).")
                row_bad = True
                break

            als = al_starts[i] if al_starts else max(0, es - DEFAULT_PAD_SEC)
            ale = al_ends[i] if al_ends else (min(dur, ee + DEFAULT_PAD_SEC) if dur is not None else ee + DEFAULT_PAD_SEC)
            if dur is not None and ale > dur:
                ale = dur

            if als < 0 or als > es or ale < ee:
                errors.append(
                    f"[queries_{lang} dòng {row_idx}] khoảng #{i+1}: allowed [{als}, {ale}] "
                    f"phải bao trùm exact [{es}, {ee}]."
                )
                row_bad = True
                break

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

        if row_bad:
            continue

        raw_mod = str(r.get("modality") or "").strip()
        modalities = [m.strip().lower() for m in raw_mod.split(",") if m.strip()]
        invalid_mods = [m for m in modalities if m not in VALID_MODALITIES]
        if invalid_mods or not modalities:
            errors.append(f"[queries_{lang} dòng {row_idx}] modality không hợp lệ: '{raw_mod}'.")
            continue

        qstyle = str(r.get("query_style") or "question").strip().lower()
        if qstyle not in VALID_STYLES:
            errors.append(f"[queries_{lang} dòng {row_idx}] query_style không hợp lệ: '{qstyle}'.")
            continue

        diff = str(r.get("difficulty") or "medium").strip().lower()
        if diff not in VALID_DIFFICULTIES:
            errors.append(f"[queries_{lang} dòng {row_idx}] difficulty không hợp lệ: '{diff}'.")
            continue

        vgroup = str(r.get("variant_group") or "").strip() or None

        q_obj = {
            "query_id": qid,
            "video_id": vid,
            "query": qtext,
            "query_lang": lang,
            "query_style": qstyle,
            "target_modality": modalities,
            "difficulty": diff,
            "variant_group": vgroup,
            "exact_interval": all_intervals[0]["exact"],
            "allowed_interval": all_intervals[0]["allowed"],
            "all_intervals": all_intervals,
            "num_occurrences": len(all_intervals),
            "evidence": str(r.get("evidence") or "").strip(),
            "status": str(r.get("status") or "verified").strip().lower(),
        }
        queries.append(q_obj)

    out_dir = BASE_DIR / lang
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"videos_{lang}.json", "w", encoding="utf-8") as f:
        json.dump(videos, f, ensure_ascii=False, indent=2)
    with open(out_dir / f"queries_{lang}.json", "w", encoding="utf-8") as f:
        json.dump(queries, f, ensure_ascii=False, indent=2)

    print(f"=== Tập [{lang.upper()}] ===")
    print(f"  - Videos               : {len(videos)} (tổng thời lượng: {sec_to_mmss(sum(v['duration_sec'] or 0 for v in videos))})")
    print(f"  - Queries đã xuất JSON : {len(queries)} (bỏ qua {skipped_drafts} dòng nháp)")
    if queries:
        all_mods = [m for q in queries for m in q["target_modality"]]
        per_vid = Counter(q["video_id"] for q in queries)
        vgroups = Counter(q["variant_group"] for q in queries if q["variant_group"])
        multi = [q for q in queries if q["num_occurrences"] > 1]
        total_occ = sum(q["num_occurrences"] for q in queries)
        print(f"  - Tổng mốc xuất hiện   : {total_occ} ({len(multi)} câu xuất hiện ở >=2 đoạn)")
        print(f"  - Phân bố query_style  : {dict(Counter(q['query_style'] for q in queries))}")
        print(f"  - Phân bố nhánh query  : {dict(Counter(all_mods))}")
        print(f"  - Phân bố độ khó query : {dict(Counter(q['difficulty'] for q in queries))}")
        print(f"  - Nhóm variant_group   : {len(vgroups)} nhóm ({sum(vgroups.values())} câu)")
        print(f"  - Số câu mỗi video     : {dict(sorted(per_vid.items()))}")
    if errors:
        print(f"  ! CÓ {len(errors)} LỖI CẦN SỬA:")
        for err in errors:
            print("   ", err)
    print()


def main():
    if not EXCEL_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy file {EXCEL_PATH}")
    wb = openpyxl.load_workbook(EXCEL_PATH, data_only=True)
    for lang in ("vi", "en"):
        process_language(wb, lang)
    print("Hoàn tất xuất JSON!")


if __name__ == "__main__":
    main()
