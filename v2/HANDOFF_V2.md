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
  - Tài khoản GitHub của user: `TrungQuanHCMUT` (đã tạo fork `TrungQuanHCMUT/video-deepsearch`, nhánh `feat/v2-pedagogical-search`, tag checkpoint `v2.0-checkpoint-3line` khóa mốc `60.2% / 38.2%`; chưa mở PR về `Big-Data-Club/video-deepsearch`).
- **Trung thực khoa học tuyệt đối:** Tách bạch dev/test (0% data leakage), báo cáo cả OOF CV, McNemar p-value và minh bạch mọi trade-off (kể cả `SeekHit@1`).
- **Môi trường Colab:** Luôn dùng **GPU L4** (hoặc A100), **KHÔNG dùng T4** (`sm_75` thiếu bfloat16/INT8 Tensor Core nên chậm gấp `100×`).

---

## 2. Đường dẫn Cục bộ & Google Drive (Đều đã lưu cache bền vững)

- **Workspace trên MacBook:** `/Users/macbookair/Desktop/Topic BDC/video_deepsearch_benchmark/`
  - Datasets:
    - `en/` (8 video, 127q + MP4 + VTT) & `vi/` (8 video, 167q + MP4 + VTT) → bộ chuẩn 16 video / 294q (Holdout 14 video / 252q loại `en_02`, `vi_02`).
    - `vidchapters_edu_dev/` (20 bài giảng STEM, 155q — **0 trùng video & 0 trùng kênh** với test).
    - `vidchapters_edu/` (30 bài giảng STEM, 241q — tập Blind Test).
  - Code chính (`scripts/`, đã backup mốc `60.2%` tại `scripts_backup_v2_60p2/`):
    - `scripts/cutter_v2.py`: `arch_pb_dp` (`DEFAULT_W8A16_PB_SPEC` — Peak–Background Contrast 1D DP + Overlap Deconvolution + Stage-2 Top-4 Rerank), `DEFAULT_C2F_SPEC` + `select_c2f_left_line_idxs` + `refine_left_edge_c2f` (Coarse-to-Fine Left-Boundary Refinement), `arch_a_stage2_only`, `arch_b_full_video`, `arch_c_logistic`, `cut_span_v2_live`.
    - `scripts/run_v1_benchmark.py`: Runner end-to-end với `--linear-mode w8a16`, `--asr-mode local_whisper` (`openai-whisper large-v3` nạp 1 lần, `--line-style natural`), `--shared-frames-dir`, `--route-screen-thr 0.80`, `--cutter v2`, `--stage2-unit {mini,line,c2f}` (mặc định `mini` giữ nguyên mốc `60.2%`; `c2f` chấm thêm ~`4.5` dòng 1-line mép trái `+0.25s/câu`), vá Python 3.13 `_kev_user_tokens`, vá CUDA lazy-init, tự in đối chứng `v1_cut` vs `v2_cut`.
    - `scripts/eval_cutter_offline.py`: Đánh giá ablation CPU `< 1s`.
    - `scripts/multi_video_search.py`: Tìm kiếm Đa Video VCMR (`FAISS` + BM25 song ngữ Anh–Việt, `OfflineCorpusSearch` chạy `0.7–2.3 ms` trên 66 video, có `--eval-vcmr`).
    - `scripts/app_v2.py`: Web MVP Streamlit (`streamlit run scripts/app_v2.py`) — Tab 1: tìm đa video + Dual-Output Jump/Span; Tab 2: soi trực tiếp `internal_16_v3_w8a16` (`60.2%`) & `vc_test30_w8a16` (`38.2%`) vs `v1_cut`.
    - `scripts/diagnose_stage1.py`: Script chẩn đoán 6 giả thuyết trên Colab L4.
  - Kết quả đã tải về cục bộ:
    - `internal_16_v3_w8a16/` (`predictions.jsonl`, `predictions_v2_pb.jsonl`, `predictions_v2_c2f.jsonl`, `summary.json`, `summary_v2_pb.json`, `summary_v2_c2f.json`, `stage2_cache.jsonl`)
    - `internal_16_v4_1line_pilot2/` & `internal_16_v4_1line_w8a16/` (`predictions.jsonl`, `summary.json`, `stage2_cache.jsonl` — bản ablation `1-line` rời rạc cho đủ 16 video)
    - `vc_dev20_w8a16/` (`predictions.jsonl`, `summary.json`, `stage2_cache.jsonl`, `v2_locked_models_w8a16.json`)
    - `vc_test30_w8a16/` (`predictions.jsonl`, `predictions_v2_archc_w8a16.jsonl`, `summary.json`, `stage2_cache.jsonl`) & `vc_test30_w8a16_c2f/` (`predictions_v2_c2f.jsonl`, `summary_v2_c2f.json`, `c2f_left_cache.jsonl`)
    - `vcmr_16_w8a16_c2f/` & `vcmr_vc30_w8a16_c2f/` (`vcmr_summary.json`, `vcmr_predictions.jsonl` — Multi-Video VCMR)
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
- **Giải quyết dứt điểm `SeekHit@1` bằng Coarse-to-Fine Left-Boundary Refinement (`--stage2-unit c2f`):**
  - Chẩn đoán gốc rễ Context–Resolution Dilemma: `3-line` thuần giàu ngữ cảnh (`60.2%` `R@1@0.5`) nhưng `100%` cặp bước overlap (`2820/2820`) gây Overlap Score-Bleeding làm tụt `SeekHit@1` xuống `67.7%` (`v1_cut` tụt còn `62.6%`); ngược lại `1-line` thuần kéo `SeekHit@1 = 81.3%` (`v1_cut = 82.3%`) nhưng câu đơn `~4s` mất ngữ cảnh làm tụt `R@1@0.5` xuống `46.9%` (`thr=0.42`: `53.1%`) và tốn `7.60s/câu`.
  - **Giải pháp `C2F` (`3-line` PB-DP + chỉ chấm thêm `~4.5` dòng `1-line` ngay mép trái, `+0.25s/câu`):**
    - **All 294:** **`SeekHit@1 = 81.6%`** (`+13.9%` vs `3-line`, **`41` thắng / `0` thua**, McNemar $p = 9.09 \times 10^{-13}$), **`R@1@0.5 = 58.2%` (`171/294`)** (vượt `v1.0.0` `56.1%`, giảm `-2.0%` vs `3-line` không có ý nghĩa thống kê $p=0.238$), `R@1@0.3 = 78.9%`, `R@1@0.7 = 32.0%`, `R@8@0.5 = 74.5%`, `SeekHit@8 = 96.3%`, `Accepted Jump = 92.2%`, `mIoU = 53.66`, `VR = 45.2%` — **thắng sạch 100% mọi cột vs `v1.0.0` trên cả EN (`85.0%` Seek / `57.5%` R1@0.5), VI (`79.0%` / `58.7%`) và Holdout `252`q (`79.8%` / `57.1%`)!**
    - **Nested 8-Fold Video-Grouped OOF CV (`16`-config grid, 0% leakage):** **`82.0%` `SeekHit@1`** / **`57.8%` `R@1@0.5`** / **`53.52` `mIoU`** / **`45.2%` `VR`** (`6/8` fold hội tụ về cùng 1 cặp tham số; `16/16` cấu hình đều vượt `v1.0.0` ở `R@1@0.5`, `mIoU`, `VR`).

### C. Blind Test 30 bài giảng STEM (`vc_test30_w8a16`, `n=241`, **0% data leakage**)
- Khóa nghiêm ngặt `Arch C+` (12-feature L2-Logistic) bằng **5-Fold Video-Grouped OOF CV trên `vc_dev20_w8a16` (`OOF = 40.0%`)**, đánh mù sang `vc_test30_w8a16`, sau đó áp **Zero-Shot Blind `C2F` (`tau_abs=0.30, pause_boost=0.25`, 0 chỉnh tham số, chỉ chấm thêm `3.54` dòng/câu)**:
  - `v1.0.0` gốc (`W8A8`): `R@1@0.5 = 17.0%` (`41`), `Exact Jump = 60.2%`, `SeekHit@1 = 69.7%`, `mIoU = 23.60`.
  - `v1.0.0` + `W8A16` (`v1_cut` đối chứng): `R@1@0.5 = 32.0%` (`77`), `Exact Jump = 69.7%`, `SeekHit@1 = 66.0%`, `mIoU = 36.22`.
  - `v2.0` (`W8A16` + `Arch C+` DP, trước `C2F`): `R@1@0.5 = 38.2%` (`92/241`), `SeekHit@1 = 62.7%`, `mIoU = 42.90`.
  - **`v2.0` (`W8A16` + `Arch C+` DP + Zero-Shot `C2F`):** **`R@1@0.5 = 41.1%` (`99/241`, `2.42×` bản gốc, `+2.9%` vs trước C2F, `8–1`, $p = 0.039$)**, **`SeekHit@1 = 74.3%` (`+11.6%` vs trước C2F, `29–1`, $p = 5.77 \times 10^{-8}$, vượt `v1.0.0` gốc `69.7%`!)**, `SeekHit@8 = 95.9%`, `Exact Jump = 70.5%`, `Acc Jump = 83.0%`, `R@1@0.7 = 24.1%` (`3.40×`), `R@8@0.5 = 56.8%`, `mIoU = 42.93`, `MTGS@8 = 28.61`, `keyword ≥4w = 42.5%` (`3.10×`) vs `short_kw ≤3w = 38.6%`.

### D. Multi-Video Corpus Retrieval Benchmark (VCMR — Không cho biết video đích)
- Đo bằng `multi_video_search.py --eval-vcmr-fast` (Stage-0 `EmbeddingGemma-2` W8A16 + BM25 song ngữ `5–6 ms` → Cross-Video `Qwen3-VL-Reranker-2B` W8A16 trên Top-5 video × 3 clip/video, 0 siêu tham số ghép → ghép `v2.0 C2F`):
  - **Kho 16 video EN–VI (`n=294`):** **`VR@1 = 94.6%`** (`VR@3 = 99.3%`, `VR@5 = 99.3%`), **`VCMR R@1@0.5 = 55.1%`** (`R@5@0.5 = 57.5%`), **`VCMR Jump@1 = 82.7%`**, `AccJ@1 = 87.8%`, `SeekHit@1 = 77.2%`, `mIoU = 51.03`, **`MTGS@8 = 31.99%` (`0.320`, gấp `2.0×` Capstone Thesis `0.16`)**.
  - **Kho 30 bài giảng STEM lạ (`n=241`):** **`VR@1 = 93.8%`** (`VR@3 = 96.7%`, `VR@5 = 96.7%` — vượt Capstone Thesis `76.43%` **`+17.4%`**), **`VCMR R@1@0.5 = 39.8%`** (chỉ hụt `1.3%` so với SVMR `41.1%` và vẫn gấp `2.34×` `v1.0.0` SVMR `17.0%`!), `R@5@0.5 = 40.7%`, `VCMR Jump@1 = 67.2%`, `AccJ@1 = 78.4%`, `SeekHit@1 = 69.7%`, `mIoU = 41.56`, **`MTGS@8 = 28.32%` (`0.283`, gấp `1.77×` Capstone Thesis `0.16`)**.

---

## 4. Các Hướng Làm Tiếp Theo (Đang Chờ User Chọn)

1. **Cập nhật Fork GitHub (`TrungQuanHCMUT/video-deepsearch`):** Hướng dẫn user copy bản `v2.0 C2F` + kết quả `vc_test30_w8a16_c2f` + 2 bộ `VCMR` + báo cáo/biểu đồ mới vào nhánh `feat/v2-pedagogical-search` và push lên fork (agent KHÔNG tự chạy lệnh git).
2. **Chuẩn bị bài báo AIED 2027:** Review nhãn 127 câu tiếng Anh (`review_en.html`) với 2–3 thành viên BDC + khảo sát người học BDC 45 phút (20–25 sinh viên) so sánh Jump-only vs Dual-Output Pedagogical Span.
