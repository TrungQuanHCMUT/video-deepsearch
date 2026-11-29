#!/usr/bin/env python3
"""
Tự động tải video từ en/videos_en.json và vi/videos_vi.json bằng yt-dlp ở chất lượng 720p (.mp4).
Cách dùng:
  python3 scripts/download_videos.py --lang all
  python3 scripts/download_videos.py --lang vi --video-id vi_01
  python3 scripts/download_videos.py --lang en --video-id en_07
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def resolve_tools():
    yt_dlp = shutil.which("yt-dlp")
    if not yt_dlp:
        cand = Path(sys.executable).parent / "yt-dlp"
        if cand.exists():
            yt_dlp = str(cand)
    if not yt_dlp:
        print("Thiếu yt-dlp. Cài nhanh bằng: pip install yt-dlp imageio-ffmpeg")
        sys.exit(1)

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        try:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            print("Thiếu ffmpeg. Cài nhanh bằng: pip install imageio-ffmpeg")
            sys.exit(1)
    return yt_dlp, ffmpeg


def download_split(lang: str, video_ids=None, download_subs=False):
    yt_dlp, ffmpeg = resolve_tools()
    json_path = BASE_DIR / lang / f"videos_{lang}.json"
    if not json_path.exists():
        print(f"Không tìm thấy {json_path}, hãy chạy scripts/excel_to_json.py trước.")
        return

    with open(json_path, "r", encoding="utf-8") as f:
        videos = json.load(f)

    if video_ids:
        id_set = set(video_ids)
        videos = [v for v in videos if v["video_id"] in id_set]

    out_dir = BASE_DIR / lang / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)

    for v in videos:
        vid = v["video_id"]
        url = v["source_url"]
        target_mp4 = out_dir / f"{vid}.mp4"
        if target_mp4.exists() and not download_subs:
            print(f"[SKIP] {target_mp4.name} đã tồn tại.")
            continue

        print(f"[DOWNLOAD] {vid} ({v['title']}) ...")
        cmd = [
            yt_dlp,
            "--ffmpeg-location", ffmpeg,
            "-f",
            "bestvideo[height<=720][vcodec^=avc1][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][vcodec^=avc1][ext=mp4]/bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]",
            "--merge-output-format", "mp4",
            "-o", str(out_dir / f"{vid}.%(ext)s"),
        ]
        if download_subs:
            sub_lang = "vi" if lang == "vi" else "en"
            cmd += ["--write-subs", "--write-auto-subs", "--sub-langs", sub_lang, "--sub-format", "vtt/srv3/best"]
        cmd.append(url)
        subprocess.run(cmd, check=False)


def main():
    parser = argparse.ArgumentParser(description="Tải video benchmark bằng yt-dlp (720p mp4)")
    parser.add_argument("--lang", choices=["en", "vi", "all"], default="all")
    parser.add_argument("--video-id", nargs="*", help="Chỉ tải các video_id cụ thể, vd: vi_01 en_07")
    parser.add_argument("--subs", action="store_true", help="Tải kèm phụ đề gốc/tự động")
    args = parser.parse_args()

    langs = ["vi", "en"] if args.lang == "all" else [args.lang]
    for lang in langs:
        download_split(lang, video_ids=args.video_id, download_subs=args.subs)


if __name__ == "__main__":
    main()
