#!/usr/bin/env python3
"""
30-45s Colab GPU L4 Diagnostic Script:
Tim nguyen nhan chinh xac tai sao Qwen3-VL-Reranker-2B Stage-1 trong runner cua ta
bi nen diem -0.70 logit so voi baseline v1.0.0 (+0.495 vs +1.203) va miss 55 cau Jump.

Kiem tra dong thoi 5 gia thuyet tren cac cau da cache san (vi_01, en_01, en_05):
  [T1] transformers v5 apply_chat_template padding_side (left vs right) & batch_size=1 vs 12
  [T2] TritonINT8Linear W8A8 vs F.linear BF16 dequant + kiem tra yes_minus_no.pt & VRAM
  [T3] Prompt / Instruction / Chat Template ablation (P0..P5) + thumbnail size
  [T4] In truc tiep ASR text cua faster-whisper large-v3-turbo quanh cac cau bi miss (vi_01)
  [T5] So sanh clip 3-line ngan (~12.6s) vs clip gop dai (~20s giong Groq whisper-large-v3)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def nearest_frame(frames: list[dict], t: float) -> dict:
    return min(frames, key=lambda f: abs(float(f["t"]) - t))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-dir", type=Path, required=True)
    ap.add_argument("--int8-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo_dir / "src"))

    import transformers
    try:
        import triton
        triton_ver = triton.__version__
    except Exception:
        triton_ver = "N/A"
    print(f"[ENV] python={sys.version.split()[0]} torch={torch.__version__} transformers={transformers.__version__} triton={triton_ver}")
    print(f"[ENV] gpu={torch.cuda.get_device_name(0)} cap={torch.cuda.get_device_capability(0)}")

    torch.cuda.init()
    _ = torch.empty(1, device=args.device)

    from video_search.v1 import int8_engine as _ie
    from video_search.v1 import triton_int8_ops as _ti8
    import re as _re
    _ie._kev_user_tokens = lambda tok, text: tok(_ie._KEV_SPECIAL_RE.sub(lambda m: f"<\u00a6{m.group(1)}\u00a6>", text), add_special_tokens=False).input_ids

    t0 = time.perf_counter()
    reranker = _ie.QwenVLRerankerInt8(ckpt_dir=args.int8_dir / "qwen3-vl-reranker-2b-int8", device=args.device)
    print(f"[LOAD] QwenVLRerankerInt8 loaded in {time.perf_counter()-t0:.2f}s | VRAM={reranker.vram_mib} MiB")

    # Sanity check yes_minus_no & tokenizer
    tok = reranker.processor.tokenizer
    vocab = tok.get_vocab()
    print(f"[SANITY] padding_side={tok.padding_side!r} pad_token={tok.pad_token!r} ({tok.pad_token_id})")
    print(f"[SANITY] yes_id={vocab.get('yes')} no_id={vocab.get('no')} | yes_minus_no shape={tuple(reranker.yes_minus_no.shape)} norm={reranker.yes_minus_no.float().norm().item():.4f} dtype={reranker.yes_minus_no.dtype}")
    print(f"[SANITY] has chat_template={bool(reranker.processor.chat_template)} | ckpt files={[p.name for p in sorted((args.int8_dir / 'qwen3-vl-reranker-2b-int8').iterdir())]}")

    # Load cached vi_01 & en_05 ASR and frames + queries
    vi_asr = load_json(args.cache_dir / "asr" / "vi_01.json")
    vi_frames = load_json(args.cache_dir / "frames" / "vi_01" / "frames_manifest.json")
    en5_asr = load_json(args.cache_dir / "asr" / "en_05.json")
    en5_frames = load_json(args.cache_dir / "frames" / "en_05" / "frames_manifest.json")
    en1_asr = load_json(args.cache_dir / "asr" / "en_01.json")
    en1_frames = load_json(args.cache_dir / "frames" / "en_01" / "frames_manifest.json")

    q_map = {}
    for p in [args.dataset_dir / "vi/queries_vi.json", args.dataset_dir / "en/queries_en.json"]:
        for q in load_json(p):
            q_map[q["query_id"]] = q

    def lines_in(asr, s, e):
        return [ln for ln in asr if ln["end"] >= s and ln["start"] <= e]

    # =========================================================================
    # [T4] Inspect cached faster-whisper large-v3-turbo ASR around missed queries
    # =========================================================================
    print("\n================ [T4] CACHED ASR INSPECTION ================")
    for qid, asr, (s, e) in [
        ("vi_q008", vi_asr, (250, 268)),
        ("vi_q009", vi_asr, (290, 335)),
        ("vi_q010", vi_asr, (343, 378)),
        ("vi_q013", vi_asr, (525, 577)),
        ("vi_01_HUB_WRONG", vi_asr, (646, 672)),
        ("en_q006", en1_asr, (365, 404)),
        ("en_q067", en5_asr, (302, 345)),
    ]:
        qtxt = q_map[qid]["query"] if qid in q_map else "(wrong hub clip [647.9, 669.7])"
        print(f"\n--- {qid} [{s}-{e}s] | Q: {qtxt} ---")
        for ln in lines_in(asr, s, e)[:8]:
            print(f"  [{ln['start']:6.1f}-{ln['end']:6.1f}] {ln['text']}")

    # Build 8 concrete test items: (label, query, img_path, clip_text, clip_start, clip_end)
    def make_clip(asr, frames, s, e):
        lns = lines_in(asr, s, e)[:3]
        cs = lns[0]["start"] if lns else s
        ce = lns[-1]["end"] if lns else e
        txt = " ".join(x["text"] for x in lns)
        fr = nearest_frame(frames, 0.5 * (cs + ce))["path"]
        return cs, ce, txt, fr

    cases = [
        ("vi_q008_GT", q_map["vi_q008"]["query"], *make_clip(vi_asr, vi_frames, 254, 265)),
        ("vi_q008_WR", q_map["vi_q008"]["query"], *make_clip(vi_asr, vi_frames, 155, 168)),
        ("vi_q010_GT", q_map["vi_q010"]["query"], *make_clip(vi_asr, vi_frames, 355, 375)),
        ("vi_q010_HUB", q_map["vi_q010"]["query"], *make_clip(vi_asr, vi_frames, 648, 670)),
        ("vi_q013_GT", q_map["vi_q013"]["query"], *make_clip(vi_asr, vi_frames, 526, 546)),
        ("vi_q013_HUB", q_map["vi_q013"]["query"], *make_clip(vi_asr, vi_frames, 648, 670)),
        ("en_q006_GT", q_map["en_q006"]["query"], *make_clip(en1_asr, en1_frames, 365, 388)),
        ("en_q006_WR", q_map["en_q006"]["query"], *make_clip(en1_asr, en1_frames, 522, 537)),
        ("en_q064_GT", q_map["en_q064"]["query"], *make_clip(en5_asr, en5_frames, 68, 82)),
        ("en_q064_WR", q_map["en_q064"]["query"], *make_clip(en5_asr, en5_frames, 730, 738)),
    ]

    STAGE1_OURS = (
        "Judge whether this video clip directly answers or shows the viewer query, "
        "using both the spoken subtitle lines and the on-screen visual frame(s)."
    )

    # =========================================================================
    # [T1] Inspect apply_chat_template tokenization, padding_side, bs=1 vs bs=12
    # =========================================================================
    print("\n================ [T1] PADDING & BATCH_SIZE=1 vs BATCH_SIZE=12 ================")
    items_ours = [(STAGE1_OURS, q, fr, f"[{cs:.1f}s - {ce:.1f}s] {txt}") for _, q, cs, ce, txt, fr in cases]

    # Inspect raw tensors produced by int8_engine.py's EXACT apply_chat_template call!
    chats = [
        [
            {"role": "system", "content": [{"type": "text", "text": reranker.system}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"<Instruct>: {ins}\n<Query>: {q}\n<Document>:"},
                    {"type": "image", "image": reranker._get_image(img_ref, (560, 320))},
                    {"type": "text", "text": d_txt},
                ],
            },
        ]
        for ins, q, img_ref, d_txt in items_ours
    ]
    inp = reranker.processor.apply_chat_template(
        chats,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={"padding": True, "truncation": False},
    )
    print(f"Batch input_ids shape: {tuple(inp['input_ids'].shape)} | pixel_values: {tuple(inp['pixel_values'].shape)}")
    for i, (lbl, *_rest) in enumerate(cases):
        ids = inp["input_ids"][i]
        att = inp["attention_mask"][i]
        first4 = ids[:4].tolist()
        last5 = ids[-5:].tolist()
        att_first = att[:4].tolist()
        att_last = att[-5:].tolist()
        last_tok_str = tok.decode([ids[-1].item()])
        print(f"  [{i:2d}] {lbl:12s} sum_att={int(att.sum()):4d}/{len(att)} att[:4]={att_first} att[-5:]={att_last} last5_ids={last5} last_tok={last_tok_str!r}")

    sc_bs12 = reranker.score_batch(items_ours, batch_size=12)
    sc_bs1 = reranker.score_batch(items_ours, batch_size=1)

    # Also test attention_mask-indexed last non-pad token on the EXACT SAME batch!
    with torch.inference_mode():
        inp_gpu = inp.to(args.device)
        hs = reranker.backbone(**inp_gpu, use_cache=False).last_hidden_state
        # For right-padding, last non-pad idx is att.sum(1)-1; for left-padding, it's -1
        # General formula: index of LAST 1 in attention_mask
        B, L = inp_gpu["attention_mask"].shape
        pos_idx = torch.arange(L, device=args.device).unsqueeze(0) * inp_gpu["attention_mask"]
        last_real_idx = pos_idx.argmax(dim=1)
        sc_masked = (hs[torch.arange(B, device=args.device), last_real_idx] @ reranker.yes_minus_no).float().cpu().tolist()

    # =========================================================================
    # [T2] TritonINT8Linear W8A8 vs F.linear BF16 dequant
    # =========================================================================
    for m in reranker.backbone.modules():
        if isinstance(m, _ti8.TritonINT8Linear):
            m._w8a8_ok = False
    sc_bf16_bs1 = reranker.score_batch(items_ours, batch_size=1)
    for m in reranker.backbone.modules():
        if isinstance(m, _ti8.TritonINT8Linear):
            m._w8a8_ok = None

    print("\n--- Score comparison [T1 & T2] ---")
    print(f"{'Case':13s} | {'bs=12(orig)':>11s} | {'bs=1':>8s} | {'masked_last':>11s} | {'bf16_bs1':>9s} | {'diff(bs1-12)':>12s}")
    for (lbl, *_), a, b, c, d in zip(cases, sc_bs12, sc_bs1, sc_masked, sc_bf16_bs1):
        print(f"{lbl:13s} | {a:+11.4f} | {b:+8.4f} | {c:+11.4f} | {d:+9.4f} | {b-a:+12.4f}")

    # =========================================================================
    # [T3] Prompt / Instruction / Format / Template Ablation (all at bs=1!)
    # =========================================================================
    print("\n================ [T3] PROMPT & TEMPLATE ABLATION (bs=1) ================")
    prompts = {
        "P0_ours_ts": (STAGE1_OURS, lambda cs, ce, txt: f"[{cs:.1f}s - {ce:.1f}s] {txt}"),
        "P1_off_def": ("Given a search query, retrieve relevant candidates that answer the query.", lambda cs, ce, txt: txt),
        "P2_off_mm": ("Retrieve images or text relevant to the user's query.", lambda cs, ce, txt: txt),
        "P3_sen_loc": ("Given a question about a video, retrieve relevant transcript or screen-text passages that answer it.", lambda cs, ce, txt: txt),
        "P4_ours_nots": (STAGE1_OURS, lambda cs, ce, txt: txt),
    }
    res_p = {}
    for pname, (ins, fmt) in prompts.items():
        its = [(ins, q, fr, fmt(cs, ce, txt)) for _, q, cs, ce, txt, fr in cases]
        res_p[pname] = reranker.score_batch(its, batch_size=1)

    # P5: official Qwen3-VL-Reranker format (no \n before <Query>: + reranker.jinja / official format)
    sc_p5 = []
    with torch.inference_mode():
        for _, q, cs, ce, txt, fr in cases:
            chat = [
                {"role": "system", "content": [{"type": "text", "text": reranker.system}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "<Instruct>: Given a search query, retrieve relevant candidates that answer the query."},
                        {"type": "text", "text": f"<Query>:{q}"},
                        {"type": "text", "text": "\n<Document>:"},
                        {"type": "image", "image": reranker._get_image(fr, (560, 320))},
                        {"type": "text", "text": txt},
                    ],
                },
            ]
            inp1 = reranker.processor.apply_chat_template(
                [chat], tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            ).to(args.device)
            sc_p5.append((reranker.backbone(**inp1, use_cache=False).last_hidden_state[:, -1] @ reranker.yes_minus_no).float().item())
    res_p["P5_off_exact"] = sc_p5

    # P6: test with 960x540 image (same as SCREEN_THUMBNAIL_SIZE)
    sc_p6 = []
    with torch.inference_mode():
        for _, q, cs, ce, txt, fr in cases:
            chat = [
                {"role": "system", "content": [{"type": "text", "text": reranker.system}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"<Instruct>: Retrieve images or text relevant to the user's query.\n<Query>: {q}\n<Document>:"},
                        {"type": "image", "image": reranker._get_image(fr, (960, 540))},
                        {"type": "text", "text": txt},
                    ],
                },
            ]
            inp1 = reranker.processor.apply_chat_template(
                [chat], tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            ).to(args.device)
            sc_p6.append((reranker.backbone(**inp1, use_cache=False).last_hidden_state[:, -1] @ reranker.yes_minus_no).float().item())
    res_p["P6_mm_960"] = sc_p6

    hdr = f"{'Case':13s} | " + " | ".join(f"{k:>12s}" for k in res_p.keys())
    print(hdr)
    print("-" * len(hdr))
    for i, (lbl, *_) in enumerate(cases):
        row = f"{lbl:13s} | " + " | ".join(f"{res_p[k][i]:+12.4f}" for k in res_p.keys())
        print(row)

    # =========================================================================
    # [T5] Check score_screen_frames directly on en_q064 (55-95s) bs=1 vs bs=12
    # =========================================================================
    print("\n================ [T5] score_screen_frames on en_q064 (GT=55-95s) ================")
    en64_frames = [f for f in en5_frames if 55.0 <= float(f["t"]) <= 95.0][:8]
    q64 = q_map["en_q064"]["query"]
    sf_12 = reranker.score_screen_frames(q64, en64_frames, batch_size=12)
    sf_1 = reranker.score_screen_frames(q64, en64_frames, batch_size=1)
    for fr, s12, s1 in zip(en64_frames, sf_12, sf_1):
        print(f"  t={fr['t']:6.1f}s | bs=12: {s12:+.4f} | bs=1: {s1:+.4f} | diff={s1-s12:+.4f}")

    # Also test longer (~20s, 5 lines) clip on vi_q010 & vi_q013 vs hub!
    print("\n================ [T6] 5-LINE (~20s) CLIP CONTEXT vs 3-LINE (~12s) ================")
    for qid, s_gt, e_gt in [("vi_q008", 252, 272), ("vi_q010", 348, 375), ("vi_q013", 525, 552)]:
        lns_gt = lines_in(vi_asr, s_gt, e_gt)[:5]
        txt_gt = " ".join(x["text"] for x in lns_gt)
        fr_gt = nearest_frame(vi_frames, 0.5 * (s_gt + e_gt))["path"]
        lns_hub = lines_in(vi_asr, 646, 672)[:5]
        txt_hub = " ".join(x["text"] for x in lns_hub)
        fr_hub = nearest_frame(vi_frames, 658.0)["path"]
        ins = "Retrieve images or text relevant to the user's query."
        s_g, s_h = reranker.score_batch([(ins, q_map[qid]["query"], fr_gt, txt_gt), (ins, q_map[qid]["query"], fr_hub, txt_hub)], batch_size=1)
        print(f"  {qid} (~20s): GT={s_g:+.4f} vs HUB={s_h:+.4f} (margin={s_g-s_h:+.4f})")

    print("\n[DONE] Diagnostic complete!")


if __name__ == "__main__":
    main()
