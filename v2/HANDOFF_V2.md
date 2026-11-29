# Video Deepsearch v2.0 — Handoff Context cho Đoạn Chat Mới

> Tài liệu này tổng hợp đầy đủ trạng thái, nguyên tắc bắt buộc, phát hiện kỹ thuật, kết quả đã kiểm chứng và các bước tiếp theo để bắt đầu đoạn chat mới mà **không mất bất kỳ ngữ cảnh nào**.

---

## 1. Mục tiêu dự án & Nguyên tắc BẮT BUỘC

- **Mục tiêu kép:**
  1. Phát triển **Video Deepsearch `v2.0`** trên nền `v1.0.0` của anh khóa trên (`Big-Data-Club/video-deepsearch`, nhánh `improve`, tag `v1.0.0`, commit `6b49ac7`, Always-INT8 `7.90 GB` VRAM) cho CLB **Big Data Club (BDC)**.
  2. Chuẩn bị công bố khoa học **AIED 2027** (CORE Rank A — Abstract: `22/01/2027`, Full Paper: `01/02/2027`).
- **Không fine-tune weights:** Giữ nguyên 100% 3 checkpoint Always-INT8 (`EmbeddingGemma-2`, `Qwen3-VL-Reranker-2B`, `Kev-4B`, tổng `7.90 GB` VRAM). Toàn bộ `v2.0` là **cải tiến thuật toán + tối ưu hệ thống (post-training)**, chạy **100% offline (0 API key)**.
- **Ranh giới cứng (HARD BOUNDARY):**
  - **TUYỆT ĐỐI KHÔNG tự chạy `git clone`, `git checkout`, `git add`, `git commit`, `git push` — không đụng vào Git/GitHub.** Mọi chỉnh sửa chỉ làm cục bộ trong `/Users/macbookair/Desktop/Topic BDC/video_deepsearch_benchmark/`.
  - Tài khoản GitHub của user: `TrungQuanHCMUT` (hiện mới có quyền Read trên `Big-Data-Club/video-deepsearch`, chưa tạo branch).
- **Trung thực khoa học tuyệt đối:** Tách bạch dev/test (0% data leakage), báo cáo cả OOF CV, McNemar p-value và minh bạch mọi trade-off (kể cả `SeekHit@1`).
- **Môi trường Colab:** Luôn dùng **GPU L4** (hoặc A100), **KHÔNG dùng T4** (`sm_75` thiếu bfloat16/INT8 Tensor Core nên chậm gấp `100×`).

---

## 2. Đường dẫn Cục bộ & Google Drive (Đều đã lưu cache bền vững)

- **Workspace trên MacBook:** `/Users/macbookair/Desktop/Topic BDC/video_deepsearch_benchmark/`
  - Datasets:
    - `en/` (8 video, 127q + MP4 + VTT) & `vi/` (8 video, 167q + MP4 + VTT) → bộ chuẩn 16 video / 294q (Holdout 14 video / 252q loại `en_02`, `vi_02`).
    - `vidchapters_edu_dev/` (20 bài giảng STEM, 155q — **0 trùng video & 0 trùng kênh** với test).
    - `vidchapters_edu/` (30 bài giảng STEM, 241q — tập Blind Test).
  - Code chính (`scripts/`):
    - `scripts/cutter_v2.py`: `arch_pb_dp` (`DEFAULT_W8A16_PB_SPEC` — Peak–Background Contrast 1D DP + Overlap Deconvolution + Stage-2 Top-4 Rerank), `arch_a_stage2_only`, `arch_b_full_video`, `arch_c_logistic`, `cut_span_v2_live`.
    - `scripts/run_v1_benchmark.py`: Runner end-to-end với `--linear-mode w8a16`, `--asr-mode local_whisper` (`openai-whisper large-v3` nạp 1 lần, `--line-style natural`), `--shared-frames-dir`, `--route-screen-thr 0.80`, `--cutter v2`, vá Python 3.13 `_kev_user_tokens`, vá CUDA lazy-init, tự in đối chứng `v1_cut` vs `v2_cut`.
    - `scripts/eval_cutter_offline.py`: Đánh giá ablation CPU `< 1s`.
    - `scripts/multi_video_search.py`: Tìm kiếm Đa Video VCMR (`FAISS` + BM25 song ngữ Anh–Việt, `OfflineCorpusSearch` chạy `0.7–2.3 ms` trên 66 video, có `--eval-vcmr`).
    - `scripts/app_v2.py`: Web MVP Streamlit (`streamlit run scripts/app_v2.py`) — Tab 1: tìm đa video + Dual-Output Jump/Span; Tab 2: soi trực tiếp `internal_16_v3_w8a16` (`60.2%`) & `vc_test30_w8a16` (`38.2%`) vs `v1_cut`.
    - `scripts/diagnose_stage1.py`: Script chẩn đoán 6 giả thuyết trên Colab L4.
  - Kết quả đã tải về cục bộ:
    - `internal_16_v3_w8a16/` (`predictions.jsonl`, `predictions_v2_pb.jsonl`, `summary.json`, `summary_v2_pb.json`, `stage2_cache.jsonl`)
    - `vc_dev20_w8a16/` (`predictions.jsonl`, `summary.json`, `stage2_cache.jsonl`, `v2_locked_models_w8a16.json`)
    - `vc_test30_w8a16/` (`predictions.jsonl`, `predictions_v2_archc_w8a16.jsonl`, `summary.json`, `stage2_cache.jsonl`)
    - (Lưu trữ bản W8A8 cũ để đối chứng: `internal_16/`, `internal_16_v2/`, `vc_dev20/`, `vc_test30/`)
  - Báo cáo & Hình ảnh đã kiểm tra pixel-perfect:
    - `benchmark_v2_draft.md` (chuẩn form `improve/benchmark.md`, có đầy đủ cột `SeekHit@1` + bảng kiểm định chống overfit)
    - `v1_vs_v2_comparison_chart.png` & `v1_vs_v2_summary_table.png`
- **Google Drive (Colab Pro L4):**
  - `MyDrive/video_deepsearch_benchmark/` (scripts + datasets)
  - `MyDrive/video_deepsearch_work/models/int8/` (3 model INT8 `7.88 GB` + đã bổ sung đủ 3 file `.jinja` mà `download_models.py` làm thiếu)
  - `MyDrive/video_deepsearch_work/cache_internal16/frames/` (ảnh 16 video đã trích sẵn)
  - `MyDrive/video_deepsearch_work/cache_internal16_v3/` (ASR `openai-whisper large-v3` natural lines + index W8A16 cho 16 video)
  - `MyDrive/video_deepsearch_work/cache_vc_dev/` & `cache_vc/` (ASR + frames + index 50 video STEM)

---

## 3. Các Phát hiện Kỹ thuật & Kết quả Đã Kiểm chứng 100%

### A. Phát hiện lỗi hệ thống cốt lõi: W8A8 Activation-Outlier Collapse → Bản vá W8A16
- Trên Colab L4 (`torch 2.14.1+cu130`, `triton 3.8.0`), hook kiểm tra từng tầng `TritonINT8Linear` trong `Qwen3-VL-Reranker-2B` phát hiện **activation outliers khổng lồ (`x_max = 192.0–340.0`)** ở `layers.23.self_attn.v_proj`, `layers.24/25.mlp.down_proj` (`max_err = 6.0`).
- Lượng tử hóa activation theo hàng W8A8 nén sạch các kênh còn lại → làm **sập logit `yes - no` từ `-0.70` đến `-1.73` điểm** và gây nhiễu `±1.04` giữa `bs=1` và `bs=12` (lỗi này bị che lấp khi test bằng ma trận Gaussian ngẫu nhiên `cos = 0.999959`).
- **Cách vá (`--linear-mode w8a16`):** đặt `m._w8a8_ok = False` để dùng `F.linear(x, w_q.to(bf16) * w_scale)` → **giữ nguyên `7.90 GB` VRAM** (`0 MB` tăng thêm), nhanh `70 ms/cặp` trên L4, đẩy `Exact Jump` tăng **`+12.9%`** trên 16 video (`72.1% → 85.0%`) và **`+10.0%`** trên 30 bài giảng STEM (`60.2% → 70.1%`).

### B. Bộ chuẩn 16 video EN–VI (`294` câu hỏi — 100% Offline, 0 API key)
*(Hàm chấm đã đối chiếu trùng 100.0% tới từng chữ số thập phân với `baseline-predictions.jsonl` & `verify_baseline.py` của anh.)*
- **`v1.0.0` đối chứng (`cutter.py`, cùng Stage-1 W8A16):** `R@1@0.5 = 48.0%` (`141/294`), `mIoU = 47.33`, `Exact Jump = 85.0%`.
- **`v1.0.0` chính thức của anh (Groq `large-v3` API):** `R@1@0.5 = 56.1%` (`165/294`), Holdout `252`q = `53.2%`, `R@1@0.3 = 75.2%`, `R@1@0.7 = 29.6%`, `R@8@0.5 = 70.1%`, `SeekHit@1 = 81.0%`, `Accepted Jump = 89.8%`, `Exact Jump = 86.7%` (`255`), `mIoU = 51.34`, `VR = 38.7%`.
- **`v2.0` (`W8A16` + `Peak-Background DP` + `Overlap Deconv` + `Stage-2 Top-4 Rerank`, 0 trọng số học, 100% Offline):**
  - **All 294:** **`60.2%` (`177/294`)** (`+4.1%` vs `v1.0.0`, **`+12.2%` vs `v1_cut`, McNemar `p = 7.07 × 10⁻⁶`**), `R@1@0.3 = 80.3%`, `R@1@0.7 = 32.3%`, `R@8@0.5 = 75.5%`, **`Accepted Jump = 92.2%` (`271`)**, `Exact Jump = 86.4%` (`254`), `mIoU = 54.42`, **`VR = 48.4%`**.
  - **Holdout 252:** **`59.9%`** (`151/252`, `+6.7%` vs `53.2%`). EN `127`q: **`63.0%`** (vs `54.3%`); VI `167`q: **`58.1%`** (vs `57.5%`).
- **Kiểm định chống Overfit (4 bài test mù tuyệt đối):**
  - Nested 8-Fold Video-Grouped OOF CV (`48` cấu hình): **`58.8%` (`173/294`)**.
  - Đúng chuẩn Pilot→Holdout (chọn trên `en_02 + vi_02` `42`q → đánh mù `14`v `252`q): **`58.3%`** (vs `53.2%`).
  - Chéo ngôn ngữ: EN→VI mù = **`58.7%`** (vs `57.5%`); VI→EN mù = **`60.6%`** (vs `54.3%`).
  - Plateau flatness: **`43/48` (`89.6%`)** cấu hình vượt `56.1%`, trung vị **`58.3%`**; `48/48` vượt `48.0%`.
- **Trade-off duy nhất đã chẩn đoán rõ nguyên nhân:** `SeekHit@1 = 67.7%` vs `81.0%` của anh — 100% do `72` câu `clip_start` bị lùi sớm quá `allowed_start` trung bình chỉ **`5.1s`** (bởi Stage-2 của ta đang chấm theo mini-clip thô **3 dòng ~`15.3s`** thay vì **1 dòng mịn ~`5–6s`**; trong khi số câu nhảy trượt của ta ít hơn anh: `23` vs `27`).

### C. Blind Test 30 bài giảng STEM (`vc_test30_w8a16`, `n=241`, **0% data leakage**)
- Khóa nghiêm ngặt `Arch C+` (12-feature L2-Logistic) bằng **5-Fold Video-Grouped OOF CV trên `vc_dev20_w8a16` (`OOF = 40.0%`)**, đánh mù sang `vc_test30_w8a16`:
  - `v1.0.0` gốc (`W8A8`): `R@1@0.5 = 17.0%` (`41`), `Exact Jump = 60.2%`, `mIoU = 23.60`.
  - `v1.0.0` + `W8A16` (`v1_cut` đối chứng): `R@1@0.5 = 32.0%` (`77`), `Exact Jump = 69.7%`, `mIoU = 36.22`.
  - **`v2.0` (`W8A16` + `Arch C+` DP):** **`R@1@0.5 = 38.2%` (`92/241`, `2.25×` bản gốc, McNemar `p = 8.42 × 10⁻⁷`)**, `Exact Jump = 70.5%`, `Acc Jump = 83.0%`, `R@1@0.3 = 62.2%`, `R@1@0.7 = 22.8%` (`3.2×`), `R@8@0.5 = 56.8%`, `mIoU = 42.90` (`+6.68` vs W8A16 `v1_cut`, 95% CI `[+2.86, +10.65]`), xóa bỏ lệch độ dài câu (`keyword ≥4w = 38.6%` vs `short_kw ≤3w = 37.5%`).

---

## 4. Các Hướng Làm Tiếp Theo (Đang Chờ User Chọn)

1. **Vá nốt `SeekHit@1` (`67.7% → ~80–85%+`) để thắng sạch 100% mọi cột:** Sửa Stage-2 trong `run_v1_benchmark.py` từ chấm **3-line thô (`15.3s`)** xuống **1-line mịn (`~5–6s`)**, chạy lại ~12 phút trên Colab L4 bằng chính cache `cache_internal16_v3` đã có sẵn.
2. **Đo Benchmark Tìm kiếm Đa Video (Multi-Video VCMR):** Chạy `multi_video_search.py --eval-vcmr` (~10 phút trên Colab L4 bằng embedding đã cache) đo `VideoRecall@1/@3/@5`, `VCMR R@1@0.5`, `MTGS@8` trên 16 video EN–VI & 30 video STEM (so sánh với Capstone Thesis `76.43%` VideoRecall / `0.16` MTGS).
3. **Đưa lên GitHub:** Sau khi anh khóa trên cấp quyền Write cho `TrungQuanHCMUT` trên `Big-Data-Club/video-deepsearch`, hướng dẫn user tự tạo branch mới và đẩy code sạch + `benchmark_v2_draft.md` (agent KHÔNG tự chạy lệnh git).
4. **Chuẩn bị bài báo AIED 2027:** Review nhãn 127 câu tiếng Anh (`review_en.html`) với 2–3 thành viên BDC + khảo sát người học BDC 45 phút (20–25 sinh viên) so sánh Jump-only vs Dual-Output Pedagogical Span.
