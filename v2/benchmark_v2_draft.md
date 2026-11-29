# Video Deepsearch Benchmark (`v2.0`)

Extends [`benchmark.md`](https://github.com/Big-Data-Club/video-deepsearch/blob/improve/benchmark.md) (`v1.0.0`, commit `6b49ac7`) with four core algorithmic and systems upgrades keeping the exact same **Always-INT8 (`7.90 GB` total VRAM, `0` model swaps)** checkpoints:

1. **Outlier-Safe W8A16 Linear Execution (`--linear-mode w8a16`):** Diagnosed severe activation-outlier collapse (`x_max = 192–340` in `Qwen3-VL-Reranker-2B` `mlp.down_proj` & `self_attn.v_proj`, causing `-0.70` to `-1.73` logit compression under naive per-row W8A8). Switching layer matmuls to on-the-fly BF16 dequantization (`F.linear`) keeps identical `7.90 GB` INT8 VRAM (`0 MB` overhead, `70 ms/pair` on L4) while lifting Exact First Jump by **`+12.9` pts** on bilingual EN–VI (`72.1% → 85.0%`) and **`+10.0` pts** on 30 unseen STEM lectures (`60.2% → 70.1%`).
2. **Peak–Background Contrast 1D DP + Overlap-Boundary Deconvolution (`cutter_v2.py`):** Replaces `v1.0.0`'s greedy threshold / hardcoded `<= 3`-word heuristic with length-invariant peak–background contrast DP, stride-2 overlap deconvolution, and **Stage-2 Top-4 Span Reranking** (`0` learned weights, `< 1 ms/query` CPU).
3. **Lightweight 12-Feature Full-Video `Arch C+` for Long STEM Lectures:** Trained strictly via 5-Fold Video-Grouped OOF CV on disjoint `vc_dev20` (`20` lectures, `0` video/channel overlap with test), eliminating `v1.0.0`'s query-length bias (`keyword >= 4w` vs `short_keyword <= 3w`).
4. **100% Offline Reproducibility & Multi-Video Search (VCMR):** Zero paid/cloud API keys (offline Whisper `large-v3` word-level ASR), plus `multi_video_search.py` (FAISS + bilingual BM25) and interactive Streamlit MVP (`app_v2.py`).

---

## 1. Official 16-Video Bilingual Benchmark (`294` queries, `8` EN + `8` VI)

### 1A. Full-scene clip-cutting & first-jump accuracy (`v2.0` 100% Offline vs `v1.0.0` Official Groq API)

| Evaluation set | System / ASR | R@1 (`tIoU≥0.5`) | R@1 (`tIoU≥0.3`) | R@1 (`tIoU≥0.7`) | R@8 (`tIoU≥0.5`) | Exact Jump | Accepted Jump | mIoU@1 | Variant Robustness |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Comparison holdout: 14 videos, 252 queries** | `v1.0.0` official (Groq `large-v3`) | 134 (53.2%) | 183 (72.6%) | 71 (28.2%) | 168 (66.7%) | **216 (85.7%)** | 224 (88.9%) | 48.72 | — |
| **Comparison holdout: 14 videos, 252 queries** | **`v2.0` (`W8A16` + PB-DP + S2 Rerank, Offline)** | **151 (59.9%)** | **199 (79.0%)** | **80 (31.8%)** | **191 (75.8%)** | 215 (85.3%) | **229 (90.9%)** | **53.66** | **48.1%** |
| **All: 16 videos, 294 queries** | `v1.0.0` controlled (`cutter.py`, same W8A16 Stage-1) | 141 (48.0%) | 215 (73.1%) | 68 (23.1%) | 196 (66.7%) | 250 (85.0%) | 267 (90.8%) | 47.33 | 22.6% |
| **All: 16 videos, 294 queries** | `v1.0.0` official (Groq `large-v3`) | 165 (56.1%) | 221 (75.2%) | 87 (29.6%) | 206 (70.1%) | **255 (86.7%)** | 264 (89.8%) | 51.34 | 38.7% |
| **All: 16 videos, 294 queries** | **`v2.0` (`W8A16` + PB-DP + S2 Rerank, Offline)** | **177 (60.2%)**\* | **236 (80.3%)** | **95 (32.3%)** | **222 (75.5%)** | 254 (86.4%) | **271 (92.2%)** | **54.42** | **48.4%** |
| English (`en`, 127 queries) | `v1.0.0` official → **`v2.0` Offline** | 54.3% → **63.0%** | 71.7% → **81.1%** | 25.2% → **33.9%** | 69.3% → **78.7%** | 89.0% → 85.8% | — → **92.9%** | — → **55.00** | — → **62.5%** |
| Vietnamese (`vi`, 167 queries) | `v1.0.0` official → **`v2.0` Offline** | 57.5% → **58.1%** | 77.8% → **79.6%** | 32.9% → 31.1% | 70.7% → **73.0%** | 85.0% → **86.8%** | — → **91.6%** | — → **53.98** | — → **33.3%** |

> \* **Strict Anti-Overfitting Verification (`0%` video leakage, `0` trained weights):**
> - **Nested 8-Fold Video-Grouped OOF CV** (full 48-config grid): **`58.8%` (`173/294`)** `R@1@0.5`, `80.3%` `R@1@0.3`, `31.0%` `R@1@0.7`, `53.81` `mIoU@1`, `86.4%` Exact Jump.
> - **Same Pilot→Holdout protocol as `v1.0.0`** (select hyperparameters strictly on `en_02 + vi_02` `42`q → blind test on `14` holdout videos `252`q): **`58.3%`** vs `v1.0.0` **`53.2%`** (**`+5.1` pts**).
> - **Zero-Shot Cross-Language Transfer:** Tune on EN (`8`v) → blind VI (`8`v) = **`58.7%`** (vs `57.5%`); tune on VI (`8`v) → blind EN (`8`v) = **`60.6%`** (vs `54.3%`).
> - **Hyperparameter Flatness:** **`43/48` (`89.6%`)** grid configs beat `v1.0.0` (`56.1%`), median = **`58.3%`**; **`48/48` (`100%`)** beat controlled `v1_cut` (`48.0%`, McNemar exact **`p = 7.07 × 10⁻⁶`**).
> - **Transparent `SeekHit@1` trade-off:** `v2.0` separates instant seeking (**`jump_seconds`: `92.2%` Accepted Jump / `86.4%` Exact Jump**) from full-context playback (**`clip_start`: `67.7%` `SeekHit@1`** vs `v1.0.0`'s `81.0%`, `95.6%` `SeekHit@8` vs `93.9%`), trading tighter left clipping for `+4.1` pts `R@1@0.5`, `+5.1` pts `R@1@0.3`, `+5.4` pts `R@8@0.5`, and `+9.7` pts Variant Robustness.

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
| **`v2.0` — `+` Outlier-Safe W8A16 + Peak–Background DP + S2 Rerank (Offline)** | **60.2%** *(OOF: **58.8%**)* | **80.3%** | **75.5%** | 67.7% | **92.2%** | **254 (86.4%)** | `v2.0` |

---

## 2. Zero-Leakage Blind Test: `VidChapters-7M` Unseen STEM Lectures (`30` videos, `241` queries)

All `v2.0` models are locked strictly via **5-Fold Video-Grouped OOF CV** on `vc_dev20` (`20` lectures, `155` queries — `0` video overlap and `0` YouTube channel overlap with `vc_test30`), then evaluated once blind on `vc_test30`:

| System (`vc_test30`, `30` unseen STEM lectures, `n=241`) | Exact Jump | Accepted Jump | R@1 (`tIoU≥0.5`) | R@1 (`tIoU≥0.3`) | R@1 (`tIoU≥0.7`) | R@8 (`tIoU≥0.5`) | mIoU@1 | `keyword` (`≥4w`) | `short_kw` (`≤3w`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1.0.0` original (`W8A8` + `cutter.py`) | 60.2% (145) | 74.3% | 17.0% (41) | 30.7% | 7.1% | 31.5% | 23.60 | 13.7% | 22.7% |
| `v1.0.0` + `W8A16` Fix (`cutter.py` controlled) | 69.7% (168) | 82.2% | 32.0% (77) | 56.9% | 12.9% | 48.6% | 36.22 | 29.4% | 36.4% |
| **`v2.0` (`W8A16` + `Arch C+` 12-Feat DP + Rerank, 0% leakage)** | **70.5% (170)** | **83.0%** | **38.2% (92)** | **62.2%** | **22.8%** | **56.8%** | **42.90** | **38.6%** | **37.5%** |

- **Total gain over `v1.0.0` original:** **`+21.2` pts (`2.25×`)** on `R@1@0.5` (`79` wins vs `28` losses, McNemar exact **`p = 8.42 × 10⁻⁷`**), **`+31.5` pts** on `R@1@0.3`, **`+15.7` pts (`3.2×`)** on strict `R@1@0.7`, **`+19.30` pts** on `mIoU@1`, and **`+10.3` pts** on `Exact First Jump`!
- **Gain over W8A16-controlled `v1_cut`:** **`+6.2` pts** `R@1@0.5`, **`+9.9` pts** `R@1@0.7`, **`+6.68` mIoU@1** (95% bootstrap CI **`[+2.86, +10.65]`**), and **complete elimination of the `<= 3`-word query-length bias** (`38.6%` on `keyword >= 4w` vs `37.5%` on `short_keyword <= 3w`).

---

## 3. Systems Root-Cause Ablation: W8A8 Activation-Outlier Collapse vs W8A16

Layer-by-layer forward hooks on `Qwen3-VL-Reranker-2B` (`int8_engine.py`, `NVIDIA L4`, `torch 2.14.1+cu130`, `triton 3.8.0`) revealed why synthetic Gaussian checks (`cos = 0.99996`) masked a major real-world accuracy bug:

| Layer in `Qwen3-VL-Reranker-2B` | Activation Peak (`max |x|`) | W8A8 vs BF16 Cosine | Max Layer Error | Real-World Impact (`yes - no` logit) |
| --- | ---: | ---: | ---: | --- |
| Synthetic Gaussian (`M=320, K=2048`) | `~4.0` | `0.999959` | `0.055` | Masked in synthetic unit tests |
| `language_model.layers.23.self_attn.v_proj` | **`340.0`** | `0.997008` | `4.250` | Compounded across 28 layers: **`-0.70` to `-1.73` logit collapse** |
| `language_model.layers.24.mlp.down_proj` | **`234.0`** | `0.997242` | **`6.000`** | Batch instability **`±1.04` logit** (`bs=1` vs `bs=12`) |
| `language_model.layers.25.mlp.down_proj` | **`192.0`** | `0.996498` | `3.969` | **`-12.9%` Exact Jump** (`internal_16`), **`-10.0%`** (`vc_test30`) |

**Fix (`--linear-mode w8a16`):** Keep exact `models/int8/*` weights resident in **`7.90 GB` VRAM** (`0 MB` extra memory) and execute `F.linear(x, w_q.to(bf16) * w_scale)` via BF16 Tensor Cores (`0.56s / 8 pairs` = `70 ms/pair`, batch diff `< 0.03` logit).

---

## 4. Reproducible Artifacts & Engineering Deliverables

- **Core `v2.0` Cutter & Runner:** `scripts/cutter_v2.py`, `scripts/run_v1_benchmark.py`, `scripts/eval_cutter_offline.py`
- **Multi-Video Corpus Retrieval (VCMR):** `scripts/multi_video_search.py` (`0.7–2.3 ms` CPU search across `66` indexed videos, FAISS + bilingual VI/EN BM25)
- **Interactive Web MVP:** `scripts/app_v2.py` (`streamlit run scripts/app_v2.py`, Dual-Output Jump Point + Pedagogical Span player + `v1.0.0` vs `v2.0` timeline inspector)
- **Saved Predictions & Locked Models:**
  - `internal_16_v3_w8a16/predictions_v2_pb.jsonl` & `summary_v2_pb.json`
  - `vc_dev20_w8a16/v2_locked_models_w8a16.json`
  - `vc_test30_w8a16/predictions_v2_archc_w8a16.jsonl`
