# Video Deepsearch Benchmark (`v2.0`)

Extends [`benchmark.md`](https://github.com/Big-Data-Club/video-deepsearch/blob/improve/benchmark.md) (`v1.0.0`, commit `6b49ac7`) with four core algorithmic and systems upgrades keeping the exact same **Always-INT8 (`7.90 GB` total VRAM, `0` model swaps)** checkpoints:

1. **Outlier-Safe W8A16 Linear Execution (`--linear-mode w8a16`):** Diagnosed severe activation-outlier collapse (`x_max = 192–340` in `Qwen3-VL-Reranker-2B` `mlp.down_proj` & `self_attn.v_proj`, causing `-0.70` to `-1.73` logit compression under naive per-row W8A8). Switching layer matmuls to on-the-fly BF16 dequantization (`F.linear`) keeps identical `7.90 GB` INT8 VRAM (`0 MB` overhead, `70 ms/pair` on L4) while lifting Exact First Jump by **`+12.9` pts** on bilingual EN–VI (`72.1% → 85.0%`) and **`+10.0` pts** on 30 unseen STEM lectures (`60.2% → 70.1%`).
2. **Peak–Background Contrast 1D DP + Coarse-to-Fine Left-Boundary Refinement (`cutter_v2.py`):** Replaces `v1.0.0`'s greedy threshold / hardcoded `<= 3`-word heuristic with length-invariant peak–background contrast DP (`3-line` context), **Stage-2 Top-4 Span Reranking**, and **Coarse-to-Fine (`C2F`) Left-Edge Refinement** (scoring only `~4.5` extra `1-line` steps at the left boundary, `+0.25s/query`, eliminating overlap score-bleeding with `41` wins / `0` losses on `SeekHit@1`, McNemar $p = 9.09 \times 10^{-13}$).
3. **Lightweight 12-Feature Full-Video `Arch C+` for Long STEM Lectures:** Trained strictly via 5-Fold Video-Grouped OOF CV on disjoint `vc_dev20` (`20` lectures, `0` video/channel overlap with test), eliminating `v1.0.0`'s query-length bias (`keyword >= 4w` vs `short_keyword <= 3w`).
4. **100% Offline Reproducibility & Multi-Video Search (VCMR):** Zero paid/cloud API keys (offline Whisper `large-v3` word-level ASR), plus `multi_video_search.py` (FAISS + bilingual BM25) and interactive Streamlit MVP (`app_v2.py`).

---

## 1. Official 16-Video Bilingual Benchmark (`294` queries, `8` EN + `8` VI)

### 1A. Full-scene clip-cutting & first-jump accuracy (`v2.0` 100% Offline vs `v1.0.0` Official Groq API)

| Evaluation set | System / ASR | R@1 (`tIoU≥0.5`) | R@1 (`tIoU≥0.3`) | R@1 (`tIoU≥0.7`) | R@8 (`tIoU≥0.5`) | SeekHit@1 | Exact Jump | Accepted Jump | mIoU@1 | Variant Robustness |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Comparison holdout: 14 videos, 252 queries** | `v1.0.0` official (Groq `large-v3`) | 134 (53.2%) | 183 (72.6%) | 71 (28.2%) | 168 (66.7%) | **79.8%** | **216 (85.7%)** | 224 (88.9%) | 48.72 | — |
| **Comparison holdout: 14 videos, 252 queries** | `v2.0` (`W8A16` + PB-DP `3-line`, Offline) | **151 (59.9%)** | **199 (79.0%)** | **80 (31.8%)** | **191 (75.8%)** | 67.1% | 215 (85.3%) | **229 (90.9%)** | **53.66** | **48.1%** |
| **Comparison holdout: 14 videos, 252 queries** | **`v2.0` (`W8A16` + PB-DP + `C2F`, Offline)** | **144 (57.1%)** | **197 (78.2%)** | **77 (30.6%)** | **187 (74.2%)** | **79.8%** | 215 (85.3%) | **229 (90.9%)** | **52.72** | **44.4%** |
| **All: 16 videos, 294 queries** | `v1.0.0` controlled (`cutter.py`, `3-line` / `1-line`) | 48.0% / 43.9% | 73.1% / 66.0% | 23.1% / 21.4% | 66.7% / 63.3% | 62.6% / 82.3% | 85.0% | 90.8% | 47.33 / 45.13 | 22.6% |
| **All: 16 videos, 294 queries** | `v1.0.0` official (Groq `large-v3`) | 165 (56.1%) | 221 (75.2%) | 87 (29.6%) | 206 (70.1%) | 81.0% | **255 (86.7%)** | 264 (89.8%) | 51.34 | 38.7% |
| **All: 16 videos, 294 queries** | `v2.0` (`W8A16` + PB-DP `3-line`, Offline) | **177 (60.2%)**\* | **236 (80.3%)** | **95 (32.3%)** | **222 (75.5%)** | 67.7% | 254 (86.4%) | **271 (92.2%)** | **54.42** | **48.4%** |
| **All: 16 videos, 294 queries** | **`v2.0` (`W8A16` + PB-DP + `C2F`, Offline)** | **171 (58.2%)**† | **232 (78.9%)** | **94 (32.0%)** | **219 (74.5%)** | **81.6%**† | 254 (86.4%) | **271 (92.2%)** | **53.66** | **45.2%** |
| English (`en`, 127 queries) | `v1.0.0` official → **`v2.0` `C2F` Offline** | 54.3% → **57.5%** | 71.7% → **78.7%** | 25.2% → **29.9%** | 69.3% → **76.4%** | 84.3% → **85.0%** | 89.0% → 85.8% | — → **92.9%** | — → **52.59** | — → **56.2%** |
| Vietnamese (`vi`, 167 queries) | `v1.0.0` official → **`v2.0` `C2F` Offline** | 57.5% → **58.7%** | 77.8% → **79.0%** | 32.9% → **33.5%** | 70.7% → **73.0%** | 78.4% → **79.0%** | 85.0% → **86.8%** | — → **91.6%** | — → **54.48** | — → **33.3%** |

> \* **Strict Anti-Overfitting Verification for `v2.0` `3-line` PB-DP (`0%` video leakage, `0` trained weights):**
> - **Nested 8-Fold Video-Grouped OOF CV** (`48`-config grid): **`58.8%` (`173/294`)** `R@1@0.5`, `80.3%` `R@1@0.3`, `31.0%` `R@1@0.7`, `53.81` `mIoU@1`, `86.4%` Exact Jump.
> - **Pilot→Holdout** (`en_02 + vi_02` `42`q → blind `14`v `252`q): **`58.3%`** vs `v1.0.0` `53.2%` (**`+5.1` pts**). **Cross-Language:** EN→VI = `58.7%`; VI→EN = `60.6%`. **Flatness:** `43/48` (`89.6%`) beat `56.1%`; `48/48` beat `v1_cut` `48.0%` (McNemar exact $p = 7.07 \times 10^{-6}$).
>
> † **Strict Anti-Overfitting Verification for `v2.0` `C2F` (`3-line` PB-DP + `~4.5` `1-line` left-edge refinement, `0` trained weights):**
> - **Nested 8-Fold Video-Grouped OOF CV** (`16`-config grid): **`82.0%` `SeekHit@1`**, **`57.8%` `R@1@0.5`**, `78.6%` `R@1@0.3`, `31.3%` `R@1@0.7`, `74.2%` `R@8@0.5`, `53.52` `mIoU@1`, `45.2%` `VR` (`6/8` folds converge to the exact same `(tau, pause_boost)`).
> - **Cross-Language Zero-Shot:** EN→blind VI = `59.3%` `R@1@0.5` / `77.2%` `SeekHit@1`; VI→blind EN = `56.7%` `R@1@0.5` / `85.8%` `SeekHit@1`. **Flatness:** **`16/16` (`100%`)** grid configs beat `v1.0.0` on `R@1@0.5` (`57.8%–59.2%`), `mIoU` (`53.56–54.43`), and `VR` (`45.2%`).
> - **Statistical Significance & Transparent Trade-off:** Compared to `3-line` PB-DP, `C2F` achieves **`41` wins / `0` losses on `SeekHit@1`** (McNemar exact **$p = 9.09 \times 10^{-13}$**) with a statistically non-significant `-2.0` pts shift on `R@1@0.5` (`6` wins / `12` losses, $p = 0.238$), while beating controlled `v1_cut` on both `R@1@0.5` ($p = 6.43 \times 10^{-4}$ vs `3-line`; $p = 4.97 \times 10^{-6}$ vs `1-line`) and `SeekHit@1` ($p = 5.77 \times 10^{-12}$ vs `3-line`).

### 1A-2. Stage-2 Granularity Ablation: Resolving the Context–Resolution Dilemma (`All 294`)

| Stage-2 Granularity (`--stage2-unit`) | Extra Qwen Steps/q | Median Latency | `SeekHit@1` | `R@1@0.5` | `R@1@0.3` | `R@1@0.7` | `R@8@0.5` | `mIoU@1` | `VR` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mini` (`3-line` stride-2, `~15.3s`/step) | `0` | `4.59s` | 67.7% | **60.2%** | **80.3%** | **32.3%** | **75.5%** | **54.42** | **48.4%** |
| `line` (`1-line` pure, `~4.1s`/step, default `thr=0.48`) | `+36` | `7.60s` | 81.3% | 46.9% | 69.0% | 23.1% | 69.4% | 47.35 | 32.3% |
| `line` (`1-line` pure, Pilot-locked `thr=0.42`) | `+36` | `7.60s` | 76.9% | 53.1% | 75.8% | 27.9% | 74.2% | 50.98 | 41.9% |
| **`c2f` (`3-line` PB-DP + `~4.5`L left-edge trim)** | **`+4.5`** | **`~4.85s`** | **81.6%** *(OOF **82.0%**)* | **58.2%** *(OOF **57.8%**)* | **78.9%** | **32.0%** | **74.5%** | **53.66** | **45.2%** |

---

### 1B. External open-source baselines & release progression (all `294` queries)

| Version / System | R@1 (`tIoU≥0.5`) | R@1 (`tIoU≥0.3`) | R@8 (`tIoU≥0.5`) | SeekHit@1 (`clip_start`) | Accepted Jump (`jump_s`) | Exact Jump (`294`) | Artifact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v0.1.0-beta` — Legacy windowed OCR+ASR prototype | 7.5% | 20.7% | 27.6% | 40.8% | — | 100 (34.0%) | `20` |
| `0silly/Vision-DeepResearch` (Video-DR) | 17.0% | 39.1% | 35.4% | 65.3% | — | 185 (62.9%) | `20` |
| `Leon1207/Video-RAG-master` (NeurIPS'25) | 17.7% | 38.1% | 39.5% | 67.0% | — | 191 (65.0%) | `20` |
| `EvolvingLMMs-Lab/LongVT` (CVPR'26) | 19.7% | 44.6% | 32.3% | 77.9% | — | 223 (75.9%) | `20` |
| `ByteDance-Seed/m3-agent` (ICLR'26) | 20.4% | 44.9% | 34.4% | 75.5% | — | 222 (75.5%) | `20` |
| `microsoft/DeepVideoDiscovery` (NeurIPS'25) | 20.4% | 44.2% | 34.0% | 77.2% | — | 223 (75.9%) | `20` |
| `Stephen-gzk/VideoSearcher` (EMNLP'26) | 20.4% | 45.6% | 37.1% | 77.6% | — | 226 (76.9%) | `20` |
| `mlvlab/VideoSearch-R1` (ECCV'26) | 21.8% | 45.9% | 36.4% | 79.3% | — | 229 (77.9%) | `20` |
| `RUC-NLPIR/VideoDeepResearch` | 22.4% | 48.0% | 37.8% | 80.3% | — | 236 (80.3%) | `20` |
| `appletea233/OneSearch-VL` | 23.1% | 47.3% | 38.1% | 81.3% | — | 235 (79.9%) | `20` |
| `HKUDS/VideoRAG` (KDD'26) | 24.5% | 48.0% | 36.4% | 77.9% | — | 223 (75.9%) | `20` |
| `v0.3.0-beta` — 2-model `10×3` No-OCR (uncut 3-line clips) | 26.5% | 52.4% | 43.2% | 84.0% | — | 247 (84.0%) | `21` |
| `v0.4.0-beta` — `EmbeddingGemma-2` `15×3` (uncut 3-line clips) | 28.6% | 56.1% | 43.2% | 83.3% | — | 251 (85.4%) | `22` |
| `v0.4.0-beta` — `EmbeddingGemma-2` `15×3` + `SingVL_S1_4B` INT8 cutter | 41.2% | 69.0% | 52.0% | 87.8% | — | 251 (85.4%) | `21` |
| `v0.4.0-beta` — `EmbeddingGemma-2` `15×3` + `Qwen3-VL-Reranker-2B` cutter | 45.2% | 67.7% | 66.3% | 87.8% | — | 251 (85.4%) | `22` |
| `v0.5.0-beta` — `+ 2×2` Motion-Strip Blend + Visual Cutter (`14e`) | 46.6% | 68.4% | 66.7% | 88.1% | — | 255 (86.7%) | `24` |
| `v1.0.0` — `+` Paragraph/Visual Fixes `#1–#3` + Always-INT8 (Groq `large-v3`) | 56.1% | 75.2% | 70.1% | 81.0% | 89.8% | **255 (86.7%)** | `24` |
| `v2.0` (`3-line`) — `+` Outlier-Safe W8A16 + Peak–Background DP + S2 Rerank | **60.2%** *(OOF: **58.8%**)* | **80.3%** | **75.5%** | 67.7% | **92.2%** | 254 (86.4%) | `v2.0-3L` |
| **`v2.0` (`C2F`) — `+` Coarse-to-Fine Left-Edge 1-Line Refinement (`~4.5`L)** | **58.2%** *(OOF: **57.8%**)* | **78.9%** | **74.5%** | **81.6%** *(OOF: **82.0%**)* | **92.2%** | 254 (86.4%) | `v2.0-C2F` |

---

## 2. Zero-Leakage Blind Test: `VidChapters-7M` Unseen STEM Lectures (`30` videos, `241` queries)

All `v2.0` models are locked strictly via **5-Fold Video-Grouped OOF CV** on `vc_dev20` (`20` lectures, `155` queries — `0` video overlap and `0` YouTube channel overlap with `vc_test30`), then evaluated once blind on `vc_test30`. Finally, **`C2F` left-edge refinement (`tau_abs=0.30, pause_boost=0.25`) is applied 100% zero-shot (zero STEM tuning, only `3.54` extra 1-line steps/query)**:

| System (`vc_test30`, `30` unseen STEM lectures, `n=241`) | Exact Jump | Acc. Jump | `SeekHit@1` | R@1 (`tIoU≥0.5`) | R@1 (`tIoU≥0.3`) | R@1 (`tIoU≥0.7`) | R@8 (`tIoU≥0.5`) | mIoU@1 | `keyword` (`≥4w`) | `short_kw` (`≤3w`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1.0.0` original (`W8A8` + `cutter.py`) | 60.2% (145) | 74.3% | 69.7% | 17.0% (41) | 30.7% | 7.1% | 31.5% | 23.60 | 13.7% | 22.7% |
| `v1.0.0` + `W8A16` Fix (`cutter.py` controlled) | 69.7% (168) | 82.2% | 66.0% | 32.0% (77) | 56.9% | 12.9% | 48.6% | 36.22 | 29.4% | 36.4% |
| `v2.0` (`W8A16` + `Arch C+` 12-Feat DP, before `C2F`) | **70.5% (170)** | **83.0%** | 62.7% | 38.2% (92) | **62.2%** | 22.8% | **56.8%** | 42.90 | 38.6% | 37.5% |
| **`v2.0` (`W8A16` + `Arch C+` DP + Zero-Shot `C2F`)** | **70.5% (170)** | **83.0%** | **74.3%** | **41.1% (99)** | 60.6% | **24.1%** | **56.8%** | **42.93** | **42.5%** | **38.6%** |

- **Total gain over `v1.0.0` original (`W8A8`):** **`+24.1` pts (`2.42×`)** on `R@1@0.5` (`85` wins vs `27` losses, McNemar exact **$p = 3.58 \times 10^{-8}$**), **`+29.9` pts** on `R@1@0.3`, **`+17.0` pts (`3.40×`)** on strict `R@1@0.7`, **`+19.33` pts** on `mIoU@1`, **`+4.6` pts** on `SeekHit@1`, and **`+10.3` pts** on `Exact First Jump`!
- **Pure Zero-Shot `C2F` lift (before → after `C2F`, `0` STEM tuning, only `3.54` lines/query):** **`+11.6` pts `SeekHit@1`** (`29` wins / `1` loss, McNemar **$p = 5.77 \times 10^{-8}$**), **`+2.9` pts `R@1@0.5`** (`8` wins / `1` loss, **$p = 0.039$**), **`+2.5` pts `SeekHit@8`** (`93.4% → 95.9%`), and **`+1.3` pts `R@1@0.7`**.
- **Gain over W8A16-controlled `v1_cut`:** **`+9.1` pts `R@1@0.5`** (`54` wins / `32` losses, $p = 0.023$), **`+8.3` pts `SeekHit@1`** (`29` wins / `9` losses, $p = 1.66 \times 10^{-3}$), **`+11.2` pts `R@1@0.7`**, **`+6.71` mIoU@1** (95% bootstrap CI **`[+2.70, +10.87]`**), lifting `keyword >= 4w` to **`42.5%` (`3.10×` original `v1.0.0`)**!

---

## 3. Multi-Video Corpus Retrieval Benchmark (VCMR — Unknown Target Video)

Evaluated with `scripts/multi_video_search.py --eval-vcmr-fast` (zero ground-truth video hint): **Stage-0** (`EmbeddingGemma-2` W8A16 + bilingual BM25, `5–6 ms/query`) routes Top-5 candidate videos from the entire corpus, followed by **Cross-Video Stage-1 Reranking** (`Qwen3-VL-Reranker-2B` W8A16, `3` probe clips/video, `0` tuned fusion weights) and **`v2.0 C2F`** within-video span localization:

| Corpus / Stage (`top_videos=5`, `3` clips/video) | Stage-0 Lat. | `VR@1` | `VR@3` | `VR@5` | `VCMR Jump@1` | `AccJ@1` | `Seek@1` | **`VCMR R@1@0.5`** | `R@5@0.5` | `mIoU@1` | `MTGS@8` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **16 Videos EN–VI (`n=294`)** — Stage-0 Only (`Gemma-2 + BM25`) | `5.03 ms` | 91.5% | 97.6% | **99.3%** | 81.0% | 86.0% | 75.8% | 54.4% | **57.5%** | 50.12 | **32.42** |
| **16 Videos EN–VI (`n=294`)** — **`+` Qwen Cross-Video Rerank (`v2.0 C2F`)** | `+2.22s` | **94.6%** | **99.3%** | **99.3%** | **82.7%** | **87.8%** | **77.2%** | **55.1%** | **57.5%** | **51.03** | **31.99** |
| **30 Unseen STEM (`n=241`)** — Stage-0 Only (`Gemma-2 + BM25`) | `6.36 ms` | 88.8% | 94.6% | **96.7%** | 63.5% | 73.9% | 65.6% | 39.4% | **40.7%** | 40.15 | **29.49** |
| **30 Unseen STEM (`n=241`)** — **`+` Qwen Cross-Video Rerank (`v2.0 C2F`)** | `+2.79s` | **93.8%** | **96.7%** | **96.7%** | **67.2%** | **78.4%** | **69.7%** | **39.8%** | **40.7%** | **41.56** | **28.32** |

- **Near-SVMR accuracy without knowing the video:** On 30 unseen STEM lectures, blind multi-video `VCMR R@1@0.5` reaches **`39.8%`** (within `1.3` pts of single-video `41.1%` and **`2.34×`** `v1.0.0` single-video `17.0%`!), with **`93.8%` `VideoRecall@1`** (`+17.4` pts above prior Capstone Thesis `76.43%`) and **`0.283–0.320` `MTGS@8`** (`1.77×–2.00×` prior Capstone Thesis `0.16`).
- **Zero-hyperparameter cross-video reranking:** Pure `Qwen Cross-Video Rerank` outperforms or matches heuristic Stage-0+Qwen blending on both corpora (`94.6%` vs `94.2%` on 16v; `93.8%` vs `93.0%` on 30v STEM).

---

## 4. Systems Root-Cause Ablation: W8A8 Activation-Outlier Collapse vs W8A16

Layer-by-layer forward hooks on `Qwen3-VL-Reranker-2B` (`int8_engine.py`, `NVIDIA L4`, `torch 2.14.1+cu130`, `triton 3.8.0`) revealed why synthetic Gaussian checks (`cos = 0.99996`) masked a major real-world accuracy bug:

| Layer in `Qwen3-VL-Reranker-2B` | Activation Peak (`max |x|`) | W8A8 vs BF16 Cosine | Max Layer Error | Real-World Impact (`yes - no` logit) |
| --- | ---: | ---: | ---: | --- |
| Synthetic Gaussian (`M=320, K=2048`) | `~4.0` | `0.999959` | `0.055` | Masked in synthetic unit tests |
| `language_model.layers.23.self_attn.v_proj` | **`340.0`** | `0.997008` | `4.250` | Compounded across 28 layers: **`-0.70` to `-1.73` logit collapse** |
| `language_model.layers.24.mlp.down_proj` | **`234.0`** | `0.997242` | **`6.000`** | Batch instability **`±1.04` logit** (`bs=1` vs `bs=12`) |
| `language_model.layers.25.mlp.down_proj` | **`192.0`** | `0.996498` | `3.969` | **`-12.9%` Exact Jump** (`internal_16`), **`-10.0%`** (`vc_test30`) |

**Fix (`--linear-mode w8a16`):** Keep exact `models/int8/*` weights resident in **`7.90 GB` VRAM** (`0 MB` extra memory) and execute `F.linear(x, w_q.to(bf16) * w_scale)` via BF16 Tensor Cores (`0.56s / 8 pairs` = `70 ms/pair`, batch diff `< 0.03` logit).

---

## 5. Reproducible Artifacts & Engineering Deliverables

- **Core `v2.0` Cutter & Runner:** `scripts/cutter_v2.py`, `scripts/run_v1_benchmark.py`, `scripts/run_c2f_refine.py`, `scripts/eval_cutter_offline.py`
- **Multi-Video Corpus Retrieval (VCMR):** `scripts/multi_video_search.py` (`5.0–6.4 ms` Stage-0 vector+BM25 routing + `Qwen` W8A16 cross-video reranking; `vcmr_16_w8a16_c2f/` & `vcmr_vc30_w8a16_c2f/`)
- **Interactive Web MVP:** `scripts/app_v2.py` (`streamlit run scripts/app_v2.py`, Dual-Output Jump Point + Pedagogical Span player + `v1.0.0` vs `v2.0` timeline inspector)
- **Saved Predictions & Locked Models:**
  - `internal_16_v3_w8a16/predictions_v2_pb.jsonl` (`3-line`) & `predictions_v2_c2f.jsonl` / `summary_v2_c2f.json` (`C2F`)
  - `internal_16_v4_1line_w8a16/stage2_cache.jsonl` (`1-line` ablation)
  - `vc_dev20_w8a16/v2_locked_models_w8a16.json`
  - `vc_test30_w8a16/predictions_v2_archc_w8a16.jsonl` & `vc_test30_w8a16_c2f/{predictions_v2_c2f.jsonl,summary_v2_c2f.json,c2f_left_cache.jsonl}`
  - `vcmr_16_w8a16_c2f/{vcmr_summary.json,vcmr_predictions.jsonl}` & `vcmr_vc30_w8a16_c2f/{vcmr_summary.json,vcmr_predictions.jsonl}`
