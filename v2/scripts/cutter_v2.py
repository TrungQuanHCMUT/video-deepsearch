#!/usr/bin/env python3
"""
Video Deepsearch v2.0 — Pedagogical Explanation Span Cutter (`cutter_v2.py`).

Cài đặt sạch 3 biến thể v2.0 có thể chạy trực tiếp trên `stage2_cache.jsonl` (CPU <1ms/câu)
hoặc tích hợp thẳng vào pipeline inference `v2.0` (0ms thêm GPU):

  - `arch_a_stage2_only`: Stage-2 Calibrated & 3-Step Smoothed Pedagogical Span DP
    (không cần `global_mini`, dùng trực tiếp điểm Qwen3-VL-Reranker Stage-2 + visual slide change + onset asymmetry).
  - `arch_b_full_video`: Training-Free Unified Full-Video Fused DP
    (hợp nhất Qwen3-VL-Reranker Stage-2 với điểm ngữ nghĩa toàn video `global_mini` từ EmbeddingGemma-2).
  - `arch_c_logistic`: Lightweight 11-Feature L2-Logistic Step Scorer + Onset-Aware DP + Span-Level Top-4 Re-ranking
    (huấn luyện 100% trên tập Dev tách biệt, không đụng vào Test).

Hoàn toàn không dùng luật cứng theo số từ `len(query.split()) <= 3` của v1.0.0.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
from typing import Any

import numpy as np


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, x))))


def _smooth3(arr: list[float], w_center: float = 0.5) -> list[float]:
    n = len(arr)
    if n <= 1:
        return list(arr)
    w_side = 0.5 * (1.0 - w_center)
    out: list[float] = []
    for i in range(n):
        l = arr[i - 1] if i > 0 else arr[i]
        r = arr[i + 1] if i + 1 < n else arr[i]
        out.append(w_side * l + w_center * arr[i] + w_side * r)
    return out


def _effective_durations(starts: list[float], ends: list[float]) -> list[float]:
    n = len(starts)
    if n == 0:
        return []
    mids = [0.5 * (starts[i] + ends[i]) for i in range(n)]
    out: list[float] = []
    for i in range(n):
        raw = max(1.0, ends[i] - starts[i])
        if n == 1:
            out.append(raw)
        else:
            lb = starts[i] if i == 0 else 0.5 * (mids[i - 1] + mids[i])
            rb = ends[i] if i == n - 1 else 0.5 * (mids[i] + mids[i + 1])
            out.append(max(1.0, min(raw, rb - lb)))
    return out


def _pedagogical_dp(
    starts: list[float],
    ends: list[float],
    nw: list[float],
    u: list[float],
    edge_pen: list[float],
    anchor_t: float,
    dur: float,
    thr: float,
    onset_bias: float,
    left_dist_pen: float,
    right_dist_pen: float,
    slack: float,
    max_span: float,
) -> tuple[float, float, float, float]:
    """Optimal 1D Pedagogical Explanation Span DP với bất đối xứng khởi điểm (onset asymmetry)."""
    m = len(starts)
    if m == 0:
        s_fb = max(0.0, anchor_t - 10.0)
        return round(s_fb, 3), round(min(dur, anchor_t + 20.0), 3), 0.0, 0.0

    lo_lim = max(0.0, anchor_t - 180.0)
    hi_lim = min(dur, anchor_t + max_span)
    pg = [0.0] * (m + 1)
    pp = [0.0] * (m + 1)
    for k in range(m):
        dt_l = max(0.0, anchor_t - ends[k])
        dt_r = max(0.0, starts[k] - anchor_t)
        sthr = (
            thr
            + (onset_bias if ends[k] < anchor_t else 0.0)
            + left_dist_pen * (dt_l / 60.0)
            + right_dist_pen * (dt_r / 120.0)
        )
        pg[k + 1] = pg[k] + nw[k] * (u[k] - sthr)
        pp[k + 1] = pp[k] + edge_pen[k]

    best_obj = -1e18
    best_ij = (0, 0)
    for i in range(m):
        si = starts[i]
        if si > anchor_t + slack:
            break
        if si < lo_lim:
            continue
        for j in range(i, m):
            ej = ends[j]
            if ej > hi_lim and j > i:
                break
            if ej - si > max_span and j > i:
                break
            if ej < anchor_t - slack:
                continue
            obj = (pg[j + 1] - pg[i]) - (pp[j + 1] - pp[i + 1])
            if obj > best_obj:
                best_obj = obj
                best_ij = (i, j)

    i, j = best_ij
    cs = round(max(0.0, min(dur - 1.0, starts[i])), 3)
    ce = round(max(cs + 1.0, min(dur, ends[j])), 3)
    mass = sum(nw[k] * max(0.0, u[k] - thr) for k in range(i, j + 1))
    return cs, ce, float(best_obj), float(mass)


def _prepare_candidate_arrays(trace_row: dict[str, Any], ent: dict[str, Any]) -> dict[str, Any]:
    gm = trace_row.get("global_mini") or []
    sts = ent.get("steps") or []
    s_s = [float(x["start"]) for x in sts]
    s_e = [float(x["end"]) for x in sts]
    s_r = [float(x["score"]) for x in sts]
    s_v = [float(x.get("change", 0.0)) for x in sts]
    s_d = _effective_durations(s_s, s_e) if sts else []
    s_nw = [d / max(1.0, sum(s_d) / len(s_d)) for d in s_d] if sts else []
    mu_r = sum(s_r) / max(1, len(s_r))
    sd_r = math.sqrt(sum((x - mu_r) ** 2 for x in s_r) / max(1, len(s_r)) + 1e-4)
    z_r = [(x - mu_r) / max(0.35, sd_r) for x in s_r]

    g_s = [float(x["s"]) for x in gm]
    g_e = [float(x["e"]) for x in gm]
    g_q = [float(x["qsim"]) for x in gm]
    g_a = [float(x["asim"]) for x in gm]
    g_d = _effective_durations(g_s, g_e) if gm else []
    g_nw = [d / max(1.0, sum(g_d) / len(g_d)) for d in g_d] if gm else []
    mu_q = sum(g_q) / max(1, len(g_q))
    sd_q = math.sqrt(sum((x - mu_q) ** 2 for x in g_q) / max(1, len(g_q)) + 1e-6)
    z_q = [(x - mu_q) / max(0.02, sd_q) for x in g_q]
    med_a = statistics.median(g_a[1:]) if len(g_a) > 1 else 0.75

    g_r_raw: list[float | None] = [None] * len(gm)
    g_r_z: list[float | None] = [None] * len(gm)
    g_vis = [0.0] * len(gm)
    if sts and gm:
        for k in range(len(gm)):
            mid = 0.5 * (g_s[k] + g_e[k])
            best_idx, best_dt = -1, 1e9
            for idx in range(len(sts)):
                if s_s[idx] - 1.0 <= mid <= s_e[idx] + 1.0:
                    dt = abs(0.5 * (s_s[idx] + s_e[idx]) - mid)
                    if dt < best_dt:
                        best_dt, best_idx = dt, idx
            if best_idx >= 0:
                g_r_raw[k] = s_r[best_idx]
                g_r_z[k] = z_r[best_idx]
                g_vis[k] = s_v[best_idx]

    return {
        "dur": float(trace_row["duration_sec"]),
        "anchor_t": float(ent["anchor_t"]),
        "raw_fb": (float(ent["clip_start_raw"]), float(ent["clip_end_raw"])),
        "s1": float(ent["stage1_score"]),
        "rank_idx": int(ent["rank_idx"]),
        "s_s": s_s, "s_e": s_e, "s_r": s_r, "z_r": z_r, "s_v": s_v, "s_nw": s_nw,
        "g_s": g_s, "g_e": g_e, "g_q": g_q, "z_q": z_q, "g_a": g_a, "g_nw": g_nw,
        "med_a": med_a, "max_q": max(g_q) if g_q else 1.0,
        "g_r_raw": g_r_raw, "g_r_z": g_r_z, "g_vis": g_vis,
    }


def cut_candidate_v2(
    trace_row: dict[str, Any],
    ent: dict[str, Any],
    mode: str,
    model_spec: dict[str, Any],
) -> tuple[float, float, float, float]:
    """Cắt 1 ứng viên Stage-2 theo `mode` in {'arch_a_stage2_only', 'arch_b_full_video', 'arch_c_logistic'}."""
    arr = _prepare_candidate_arrays(trace_row, ent)
    p = model_spec["dp"]

    if mode == "arch_a_stage2_only" or not arr["g_s"]:
        m = len(arr["s_s"])
        if m == 0:
            return arr["raw_fb"][0], arr["raw_fb"][1], 0.0, 0.0
        temp, wa = float(p["temp"]), float(p["w_abs"])
        raw_u = [wa * _sigmoid(arr["s_r"][k] / temp) + (1.0 - wa) * _sigmoid(arr["z_r"][k]) for k in range(m)]
        u = _smooth3(raw_u, w_center=float(p.get("smooth_c", 0.75)))
        ep = [0.0] * m
        vt, vp = float(p.get("vis_thr", 0.12)), float(p.get("vis_pen", 0.18))
        for k in range(1, m):
            if arr["s_v"][k] > vt:
                ep[k] = vp * (1.0 if u[k] < float(p["thr"]) + 0.10 else 0.35)
        return _pedagogical_dp(
            arr["s_s"], arr["s_e"], arr["s_nw"], u, ep, arr["anchor_t"], arr["dur"],
            float(p["thr"]), float(p["onset_bias"]), float(p.get("left_dist_pen", 0.0)), 0.0,
            float(p.get("slack", 10.0)), 260.0,
        )

    if mode == "arch_b_full_video":
        m = len(arr["g_s"])
        z_q_sm = _smooth3(arr["z_q"], w_center=float(p.get("smooth_c", 0.45)))
        et, wr, temp, wa = float(p["emb_temp"]), float(p["w_rerank"]), float(p["temp"]), float(p["w_abs"])
        u = []
        for k in range(m):
            pe = _sigmoid(et * z_q_sm[k])
            if arr["g_r_raw"][k] is not None:
                pr = wa * _sigmoid(arr["g_r_raw"][k] / temp) + (1.0 - wa) * _sigmoid(arr["g_r_z"][k])
                u.append(wr * pr + (1.0 - wr) * pe)
            else:
                u.append(pe)
        ep = [0.0] * m
        ma, ap = arr["med_a"], float(p.get("asim_pen", 0.35))
        vt, vp = float(p.get("vis_thr", 0.12)), float(p.get("vis_pen", 0.15))
        for k in range(1, m):
            pen = ap * max(0.0, (ma - 0.06) - arr["g_a"][k]) * 5.0
            if arr["g_vis"][k] > vt and u[k] < float(p["thr"]) + 0.10:
                pen += vp
            ep[k] = pen
        return _pedagogical_dp(
            arr["g_s"], arr["g_e"], arr["g_nw"], u, ep, arr["anchor_t"], arr["dur"],
            float(p["thr"]), float(p["onset_bias"]), float(p.get("left_dist_pen", 0.14)),
            float(p.get("right_dist_pen", 0.09)), float(p.get("slack", 10.0)), float(p.get("max_span", 260.0)),
        )

    if mode == "arch_c_logistic":
        m = len(arr["g_s"])
        z_q_sm3 = _smooth3(arr["z_q"], 0.5)
        z_q_sm5 = _smooth3(z_q_sm3, 0.5)
        feats = []
        for k in range(m):
            mid = 0.5 * (arr["g_s"][k] + arr["g_e"][k])
            has_r = 1.0 if arr["g_r_raw"][k] is not None else 0.0
            r_sig = _sigmoid(arr["g_r_raw"][k] / 1.8) if has_r else 0.45
            r_z = arr["g_r_z"][k] if has_r else z_q_sm3[k]
            dt_l = max(0.0, arr["anchor_t"] - mid) / 60.0
            dt_r = max(0.0, mid - arr["anchor_t"]) / 60.0
            is_l = 1.0 if arr["g_e"][k] < arr["anchor_t"] else 0.0
            feats.append([
                arr["z_q"][k], z_q_sm3[k], z_q_sm5[k], arr["g_q"][k] - arr["max_q"],
                r_sig * has_r, r_z, dt_l, dt_r, is_l, arr["g_a"][k], arr["g_vis"][k],
            ])
        F = np.asarray(feats, dtype=np.float64)
        w = np.asarray(model_spec["w"], dtype=np.float64)
        b = float(model_spec["b"])
        mu = np.asarray(model_spec["mu"], dtype=np.float64)
        sd = np.asarray(model_spec["sd"], dtype=np.float64)
        probs = (1.0 / (1.0 + np.exp(-np.clip(((F - mu) / sd) @ w + b, -30.0, 30.0)))).tolist()
        ep = [0.0] * m
        ap = float(p.get("asim_pen", 0.0))
        for k in range(1, m):
            pen = ap * max(0.0, (arr["med_a"] - 0.06) - arr["g_a"][k]) * 5.0
            if arr["g_vis"][k] > 0.12 and probs[k] < float(p["thr"]) + 0.10:
                pen += 0.12
            ep[k] = pen
        return _pedagogical_dp(
            arr["g_s"], arr["g_e"], arr["g_nw"], probs, ep, arr["anchor_t"], arr["dur"],
            float(p["thr"]), float(p["onset_bias"]), float(p.get("left_dist_pen", 0.0)), 0.0,
            float(p.get("slack", 10.0)), float(p.get("max_span", 260.0)),
        )

    if mode == "arch_pb_dp":
        # W8A16 Peak-Background Contrast 1D DP + Overlap-Boundary Deconvolution (training-free, length-invariant!)
        m = len(arr["s_s"])
        if m == 0:
            return arr["raw_fb"][0], arr["raw_fb"][1], 0.0, 0.0
        s_s, s_e, s_r, s_v, s_nw = arr["s_s"], arr["s_e"], arr["s_r"], arr["s_v"], arr["s_nw"]
        sts = ent.get("steps") or []
        core_vals = [s_r[k] for k in range(m) if sts[k].get("is_core")]
        peak = max(core_vals) if core_vals else max(s_r)
        bg = float(np.percentile(s_r, 20))
        span_rng = max(0.55, peak - bg)
        cap_peak = min(peak, float(p.get("cap_peak", 1.4)))
        temp = float(p.get("temp", 1.0))
        pk_drop = float(p.get("pk_drop", 0.95))
        pk_temp = float(p.get("pk_temp", 0.65))
        w_abs = float(p.get("w_abs", 0.40))
        w_pk = float(p.get("w_pk", 0.35))
        w_bg = max(0.0, 1.0 - w_abs - w_pk)
        w_gem = float(p.get("w_gem", 0.0))
        asim_pen = float(p.get("asim_pen", 0.0))

        st_zq = [0.0] * m
        st_a = [arr["med_a"]] * m
        if arr["g_s"] and (w_gem > 0.0 or asim_pen > 0.0):
            g_s, g_e, z_q, g_a = arr["g_s"], arr["g_e"], arr["z_q"], arr["g_a"]
            for k in range(m):
                mid = 0.5 * (s_s[k] + s_e[k])
                bi = min(range(len(g_s)), key=lambda g: abs(0.5 * (g_s[g] + g_e[g]) - mid))
                st_zq[k] = z_q[bi]
                st_a[k] = g_a[bi]

        raw_u: list[float] = []
        for k in range(m):
            u_abs = _sigmoid(s_r[k] / temp)
            u_pk = _sigmoid((s_r[k] - (cap_peak - pk_drop)) / pk_temp)
            u_bg = max(0.0, min(1.2, (s_r[k] - bg) / span_rng))
            u_qwen = w_abs * u_abs + w_pk * u_pk + w_bg * u_bg
            if w_gem > 0.0 and arr["g_s"]:
                u_gem = _sigmoid(1.1 * st_zq[k])
                raw_u.append((1.0 - w_gem) * u_qwen + w_gem * u_gem)
            else:
                raw_u.append(u_qwen)

        u = _smooth3(raw_u, w_center=float(p.get("smooth_c", 0.65)))
        thr = float(p.get("thr", 0.46))
        ep = [0.0] * m
        vt, vp = float(p.get("vis_thr", 0.12)), float(p.get("vis_pen", 0.16))
        gp = float(p.get("gap_pen", 0.08))
        for k in range(1, m):
            if s_v[k] > vt:
                ep[k] += vp * (1.0 if u[k] < thr + 0.12 else 0.35)
            gap = max(0.0, s_s[k] - s_e[k - 1])
            if gap > 1.5:
                ep[k] += gp * min(3.0, gap - 1.5)
            if asim_pen > 0.0 and arr["g_s"]:
                ep[k] += asim_pen * max(0.0, (arr["med_a"] - 0.05) - st_a[k]) * 5.0

        # Solve 1D DP with onset asymmetry + overlap-boundary deconvolution
        anchor_t = arr["anchor_t"]
        dur = arr["dur"]
        ob = float(p.get("onset_bias", 0.06))
        lp = float(p.get("left_dist_pen", 0.10))
        rp = float(p.get("right_dist_pen", 0.05))
        slack = float(p.get("slack", 6.0))
        max_span = float(p.get("max_span", 240.0))

        pg = [0.0] * (m + 1)
        pp = [0.0] * (m + 1)
        for k in range(m):
            dt_l = max(0.0, anchor_t - s_e[k])
            dt_r = max(0.0, s_s[k] - anchor_t)
            sthr = thr + (ob if s_e[k] < anchor_t else 0.0) + lp * (dt_l / 45.0) + rp * (dt_r / 90.0)
            pg[k + 1] = pg[k] + s_nw[k] * (u[k] - sthr)
            pp[k + 1] = pp[k] + ep[k]

        best_obj = -1e18
        best_ij = (0, 0)
        for i in range(m):
            if s_s[i] > anchor_t + slack:
                break
            for j in range(i, m):
                if s_e[j] < anchor_t - slack:
                    continue
                if s_e[j] - s_s[i] > max_span and j > i:
                    break
                obj = (pg[j + 1] - pg[i]) - (pp[j + 1] - pp[i + 1])
                if obj > best_obj:
                    best_obj = obj
                    best_ij = (i, j)

        i, j = best_ij
        cs, ce = s_s[i], s_e[j]
        dl = float(p.get("deconv_l", 0.75))
        dr = float(p.get("deconv_r", 0.10))
        if i > 0 and s_e[i - 1] > s_s[i] and dl > 0.0:
            cand_cs = s_s[i] + dl * (s_e[i - 1] - s_s[i])
            if cand_cs <= anchor_t and (ce - cand_cs) >= 8.0:
                cs = cand_cs
        if j + 1 < m and s_e[j] > s_s[j + 1] and dr > 0.0:
            cand_ce = s_e[j] - dr * (s_e[j] - s_s[j + 1])
            if cand_ce >= anchor_t and (cand_ce - cs) >= 8.0:
                ce = cand_ce

        cs = round(max(0.0, min(dur - 1.0, cs)), 3)
        ce = round(max(cs + 1.0, min(dur, ce)), 3)
        mass = sum(s_nw[k] * max(0.0, u[k] - thr) for k in range(i, j + 1))
        return cs, ce, float(best_obj), float(mass)

    raise ValueError(f"Mode không hỗ trợ: {mode}")


def apply_cutter_v2_to_query(
    trace_row: dict[str, Any],
    orig_pred_row: dict[str, Any],
    mode: str,
    model_spec: dict[str, Any],
    enable_rerank: bool = True,
) -> dict[str, Any]:
    cands = trace_row.get("stage2_candidates") or []
    if not cands:
        return dict(orig_pred_row)

    rerank_w = float(model_spec.get("rerank_w", 0.0)) if enable_rerank else 0.0
    s2_top2_w = float(model_spec.get("s2_top2_w", 0.0)) if enable_rerank else 0.0
    rerank_margin = float(model_spec.get("rerank_margin", 0.0))

    res = []
    for ent in cands:
        cs, ce, obj, mass = cut_candidate_v2(trace_row, ent, mode=mode, model_spec=model_spec)
        s1 = float(ent["stage1_score"])
        sc = s1 + rerank_w * math.log1p(max(0.0, mass))
        if s2_top2_w > 0.0:
            sts = ent.get("steps") or []
            if sts:
                sv = sorted((float(x["score"]) for x in sts), reverse=True)
                s2_top2 = sum(sv[:2]) / min(2, len(sv))
            else:
                s2_top2 = s1
            sc += s2_top2_w * s2_top2
        anchor_val = (
            float(orig_pred_row["jump_seconds"])
            if int(ent["rank_idx"]) == 0 and "jump_seconds" in orig_pred_row
            else float(ent["anchor_t"])
        )
        res.append({"orig": int(ent["rank_idx"]), "s": cs, "e": ce, "sc": sc, "a": anchor_val})

    if (rerank_w > 0.0 or s2_top2_w > 0.0) and len(res) > 1:
        r0 = res[0]
        ordered = sorted(res, key=lambda x: -x["sc"])
        if ordered[0]["orig"] != 0 and (ordered[0]["sc"] - r0["sc"]) < rerank_margin:
            ordered = [r0] + [x for x in ordered if x["orig"] != 0]
    else:
        ordered = res

    new_moments = [
        {"start": x["s"], "end": x["e"], "rank_score": round(x["sc"], 5)}
        for x in ordered
    ] + (orig_pred_row.get("moments") or [])[len(cands):]
    new_moments = new_moments[:8]

    out = dict(orig_pred_row)
    out["moments"] = new_moments
    out["clip_start"] = new_moments[0]["start"]
    out["clip_end"] = new_moments[0]["end"]
    if ordered[0]["orig"] != 0:
        out["jump_seconds"] = round(float(ordered[0]["a"]), 2)
    out["v2_mode"] = mode
    out["v2_promoted_rank"] = ordered[0]["orig"]
    return out


def load_locked_models(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# Cấu hình Training-Free cho thang điểm W8A8 cũ (khóa từ 5-Fold CV trên vc_dev20)
DEFAULT_BALANCED_SPEC: dict[str, Any] = {
    "dp": {
        "temp": 2.2,
        "w_abs": 0.4,
        "smooth_c": 0.65,
        "thr": 0.40,
        "onset_bias": 0.14,
        "vis_thr": 0.12,
        "vis_pen": 0.18,
        "left_dist_pen": 0.10,
        "slack": 8.0,
    },
    "rerank_w": 0.0,
    "rerank_margin": 0.25,
}

# Cấu hình chủ lực v2.0 cho W8A16: Peak-Background Contrast 1D DP + Overlap Deconvolution + Stage-2 Top-4 Reranking
DEFAULT_W8A16_PB_SPEC: dict[str, Any] = {
    "dp": {
        "temp": 1.0,
        "cap_peak": 1.4,
        "pk_drop": 0.95,
        "pk_temp": 0.65,
        "w_abs": 0.40,
        "w_pk": 0.35,
        "w_gem": 0.15,
        "asim_pen": 0.20,
        "smooth_c": 0.65,
        "thr": 0.48,
        "onset_bias": 0.06,
        "left_dist_pen": 0.10,
        "right_dist_pen": 0.05,
        "vis_thr": 0.12,
        "vis_pen": 0.16,
        "gap_pen": 0.08,
        "slack": 6.0,
        "max_span": 240.0,
        "deconv_l": 0.75,
        "deconv_r": 0.10,
    },
    "rerank_w": 0.0,
    "s2_top2_w": 0.70,
    "rerank_margin": 0.0,
}


def cut_span_v2_live(
    steps: list[dict[str, Any]],
    anchor_t: float,
    duration_sec: float,
    clip_start_raw: float,
    clip_end_raw: float,
    model_spec: dict[str, Any] | None = None,
    mode: str = "arch_pb_dp",
    global_mini: list[dict[str, Any]] | None = None,
) -> tuple[float, float]:
    """Hàm cắt trực tiếp trong pipeline inference v2.0 (thay thế `cut_span_v1` / `cut_visual_span_v1`)."""
    spec = model_spec or (DEFAULT_W8A16_PB_SPEC if mode == "arch_pb_dp" else DEFAULT_BALANCED_SPEC)
    tr = {"duration_sec": duration_sec, "global_mini": global_mini or []}
    ent = {
        "rank_idx": 0,
        "stage1_score": 0.0,
        "anchor_t": anchor_t,
        "clip_start_raw": clip_start_raw,
        "clip_end_raw": clip_end_raw,
        "steps": steps,
    }
    cs, ce, _, _ = cut_candidate_v2(tr, ent, mode=mode, model_spec=spec)
    return cs, ce


# Cấu hình Coarse-to-Fine Left-Boundary Refinement (chấm thêm ~4.5 dòng 1-line ngay mép trái để triệt tiêu overlap score-bleeding)
DEFAULT_C2F_SPEC: dict[str, Any] = {
    "tau_abs": 0.30,
    "pause_boost": 0.25,
    "pause_gap_sec": 1.5,
    "max_trim_l": 25.0,
    "min_dur": 8.0,
}


def select_c2f_left_line_idxs(
    lines: list[dict[str, Any]],
    clip_start: float,
    anchor_t: float,
    max_trim_l: float = 25.0,
) -> list[int]:
    """Chọn đúng các dòng 1-line nằm trong vùng bất định mép trái `[clip_start, min(anchor_t, clip_start + max_trim_l)]`."""
    upper = min(float(anchor_t) + 0.5, float(clip_start) + float(max_trim_l) + 6.0)
    return [
        li
        for li, ln in enumerate(lines)
        if float(ln["end"]) > float(clip_start) + 0.5 and float(ln["start"]) <= upper
    ]


def refine_left_edge_c2f(
    clip_start: float,
    clip_end: float,
    anchor_t: float,
    left_line_steps: list[dict[str, Any]],
    c2f_spec: dict[str, Any] | None = None,
) -> float:
    """Coarse-to-Fine Left-Boundary Refinement: tỉa dòng mở đầu bị overlap score-bleeding dựa trên điểm 1-line và pause gap."""
    if not left_line_steps:
        return round(float(clip_start), 3)

    cfg = c2f_spec or DEFAULT_C2F_SPEC
    tau_abs = float(cfg.get("tau_abs", 0.30))
    pause_boost = float(cfg.get("pause_boost", 0.25))
    pause_gap = float(cfg.get("pause_gap_sec", 1.5))
    max_trim_l = float(cfg.get("max_trim_l", 25.0))
    min_dur = float(cfg.get("min_dur", 8.0))

    cs = float(clip_start)
    ce = float(clip_end)
    upper = min(float(anchor_t) + 0.5, cs + max_trim_l + 6.0)
    new_cs = cs
    n = len(left_line_steps)

    for k, st in enumerate(left_line_steps):
        st_s = float(st["start"])
        st_e = float(st["end"])
        if st_e <= cs + 0.5:
            continue
        if st_s > upper or (st_s - cs) > max_trim_l:
            break

        if k + 1 < n:
            nxt_s = float(left_line_steps[k + 1]["start"])
        elif st.get("next_start") is not None:
            nxt_s = float(st["next_start"])
        else:
            nxt_s = st_e

        gap_after = max(0.0, nxt_s - st_e)
        eff_tau = tau_abs + (pause_boost if gap_after > pause_gap else 0.0)
        if float(st["score"]) < eff_tau:
            if nxt_s <= float(anchor_t) + 1.0 and (ce - nxt_s) >= min_dur:
                new_cs = max(new_cs, nxt_s)
            else:
                break
        else:
            if st_s > new_cs and st_s <= float(anchor_t) + 0.5 and (ce - st_s) >= min_dur:
                new_cs = st_s
            break

    return round(max(0.0, min(ce - 1.0, new_cs)), 3)
