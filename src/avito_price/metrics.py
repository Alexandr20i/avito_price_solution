"""Evaluation metrics, Bayes-optimal thresholding, and stratified bootstrap."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from avito_price.data import VERTICALS

DEFAULT_BAYES_SHRINK = {
    "Goods": 0.10,
    "Transport": 0.08,
    "Realty": 0.12,
    "Services": 0.15,
}


def compute_macro_f1(
    df: pd.DataFrame,
    pred_map: dict[str, str],
) -> tuple[float, dict[str, float], dict[str, dict[str, int]]]:
    """Compute per-vertical exact-match F1 and macro average across verticals."""
    per_f1: dict[str, float] = {}
    stats: dict[str, dict[str, int]] = {}
    for v, g in df.groupby("vertical"):
        p_cnt = t_cnt = c_cnt = fp = fn = wrong = 0
        for cid, tgt in zip(g["chat_id"], g["target"]):
            p = pred_map[cid]
            p_pos = p != "NONE"
            t_pos = tgt != "NONE"
            p_cnt += int(p_pos)
            t_cnt += int(t_pos)
            if p_pos and t_pos:
                if p == tgt:
                    c_cnt += 1
                else:
                    wrong += 1
            elif p_pos and not t_pos:
                fp += 1
            elif not p_pos and t_pos:
                fn += 1
        per_f1[v] = (2.0 * c_cnt / (p_cnt + t_cnt)) if (p_cnt + t_cnt) > 0 else 0.0
        stats[v] = {"P": p_cnt, "T": t_cnt, "C": c_cnt, "FP": fp, "FN": fn, "WRONG": wrong}
    macro = float(np.mean([per_f1[v] for v in VERTICALS if v in per_f1]))
    return macro, per_f1, stats


def decide_from_cand_probs(
    df: pd.DataFrame,
    cand_probs_list: list[dict[str, float]],
    thresholds: dict[str, float],
) -> dict[str, str]:
    preds: dict[str, str] = {}
    for cid, v, cp in zip(df["chat_id"], df["vertical"], cand_probs_list):
        if not cp:
            preds[cid] = "NONE"
            continue
        best_str, best_p = max(cp.items(), key=lambda kv: kv[1])
        preds[cid] = best_str if best_p >= thresholds[v] else "NONE"
    return preds


def tune_per_vertical_thresholds(
    df: pd.DataFrame,
    cand_probs_list: list[dict[str, float]],
    grid: np.ndarray | None = None,
) -> tuple[float, dict[str, float], dict[str, float]]:
    """Grid search per-vertical thresholds, taking plateau midpoint on ties."""
    if grid is None:
        grid = np.linspace(0.15, 0.85, 141)
    best_thr: dict[str, float] = {}
    per_f1: dict[str, float] = {}

    for v in VERTICALS:
        mask = df["vertical"].values == v
        if not mask.any():
            continue
        sub_df = df.iloc[mask]
        sub_cp = [cand_probs_list[i] for i in np.where(mask)[0]]
        best_s: list[str] = []
        best_p = np.zeros(len(sub_cp), dtype=np.float64)
        golds = sub_df["target"].values
        t_cnt = int((golds != "NONE").sum())
        for i, cp in enumerate(sub_cp):
            if cp:
                s, p = max(cp.items(), key=lambda kv: kv[1])
                best_s.append(s)
                best_p[i] = p
            else:
                best_s.append("NONE")
                best_p[i] = 0.0
        exact_match = np.array(
            [best_s[i] == golds[i] and golds[i] != "NONE" for i in range(len(golds))]
        )

        scores = []
        for t in grid:
            sel = best_p >= t
            p_cnt = int(sel.sum())
            c_cnt = int((sel & exact_match).sum())
            f1 = (2.0 * c_cnt / (p_cnt + t_cnt)) if (p_cnt + t_cnt) > 0 else 0.0
            scores.append((f1, float(t)))
        max_f1 = max(s[0] for s in scores)
        near_opt = [t for f, t in scores if f >= max_f1 - 1e-9]
        best_thr[v] = float(np.median(near_opt))
        per_f1[v] = max_f1

    macro = float(np.mean([per_f1[v] for v in VERTICALS if v in per_f1]))
    return macro, per_f1, best_thr


def bayes_shrunk_thresholds(
    df: pd.DataFrame,
    cand_probs: list[dict[str, float]],
    shrink_strength: dict[str, float] | None = None,
) -> dict[str, float]:
    """Shrink per-vertical empirical thresholds toward Bayes-optimal F1/2."""
    strength = shrink_strength or DEFAULT_BAYES_SHRINK
    _, per_f1, raw_thr = tune_per_vertical_thresholds(df, cand_probs)
    return {
        v: (1.0 - strength[v]) * raw_thr[v] + strength[v] * (0.5 * per_f1[v])
        for v in VERTICALS
    }


def stratified_bootstrap_ci(
    df: pd.DataFrame,
    pred_winner: dict[str, str],
    pred_refs: dict[str, dict[str, str]],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Vertical-stratified paired bootstrap 95% confidence intervals."""
    rng = np.random.RandomState(seed)
    by_v_idx = {v: np.where(df["vertical"].values == v)[0] for v in VERTICALS}
    cids = df["chat_id"].values
    tgts = df["target"].values

    def _macro_f1(pred_map: dict[str, str], samp: dict[str, np.ndarray]) -> float:
        f1s = []
        for v in VERTICALS:
            ii = samp[v]
            p_arr = np.array([pred_map[cids[i]] for i in ii])
            t_arr = tgts[ii]
            p_pos = p_arr != "NONE"
            t_pos = t_arr != "NONE"
            c_cnt = int((p_pos & t_pos & (p_arr == t_arr)).sum())
            denom = int(p_pos.sum()) + int(t_pos.sum())
            f1s.append(2.0 * c_cnt / denom if denom else 0.0)
        return float(np.mean(f1s))

    w_scores: list[float] = []
    ref_scores: dict[str, list[float]] = {k: [] for k in pred_refs}
    deltas: dict[str, list[float]] = {k: [] for k in pred_refs}
    for _ in range(n_boot):
        samp = {v: rng.choice(ii, size=len(ii), replace=True) for v, ii in by_v_idx.items()}
        fw = _macro_f1(pred_winner, samp)
        w_scores.append(fw)
        for k, pm in pred_refs.items():
            fr = _macro_f1(pm, samp)
            ref_scores[k].append(fr)
            deltas[k].append(fw - fr)

    out: dict[str, Any] = {
        "winner": {
            "mean": round(float(np.mean(w_scores)), 5),
            "ci95": [
                round(float(np.percentile(w_scores, 2.5)), 5),
                round(float(np.percentile(w_scores, 97.5)), 5),
            ],
        },
        "vs_refs": {},
    }
    for k in pred_refs:
        da = np.array(deltas[k])
        out["vs_refs"][k] = {
            "ref_mean": round(float(np.mean(ref_scores[k])), 5),
            "ref_ci95": [
                round(float(np.percentile(ref_scores[k], 2.5)), 5),
                round(float(np.percentile(ref_scores[k], 97.5)), 5),
            ],
            "delta_mean": round(float(da.mean()), 5),
            "delta_ci95": [
                round(float(np.percentile(da, 2.5)), 5),
                round(float(np.percentile(da, 97.5)), 5),
            ],
            "p_win": round(float((da > 0).mean()), 4),
        }
    return out
