"""Calibrated convex multi-family ensemble and nested-CV evaluation."""
from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold

from avito_price.data import VERTICALS, load_dataset
from avito_price.io import align_predictions, cand_log_odds_map, cand_prob_map, load_predictions
from avito_price.metrics import (
    DEFAULT_BAYES_SHRINK,
    bayes_shrunk_thresholds,
    compute_macro_f1,
    decide_from_cand_probs,
    stratified_bootstrap_ci,
    tune_per_vertical_thresholds,
)

logger = logging.getLogger(__name__)

DEFAULT_MODELS = [
    "qwen25_7b",
    "qwen25_3b",
    "ruroberta_large",
    "rubert_large",
    "bge_m3",
    "tfidf_v2",
]

PRIOR_WEIGHTS = {
    "qwen25_7b": 0.34,
    "qwen25_3b": 0.18,
    "ruroberta_large": 0.22,
    "rubert_large": 0.11,
    "bge_m3": 0.10,
    "tfidf_v2": 0.05,
}


def blend_linear(
    models_preds: dict[str, list[dict[str, Any]]],
    weights: dict[str, float],
    n_dialogs: int,
) -> list[dict[str, float]]:
    w_sum = sum(weights.values())
    w_norm = {k: v / w_sum for k, v in weights.items()}
    out: list[dict[str, float]] = []
    for i in range(n_dialogs):
        acc: dict[str, float] = {}
        for m, w in w_norm.items():
            if w <= 0:
                continue
            for c in models_preds[m][i].get("cands", []):
                s = c["s"]
                acc[s] = acc.get(s, 0.0) + w * float(c["p"])
        out.append(acc)
    return out


def build_single_model_pack(
    df: pd.DataFrame,
    preds: list[dict[str, Any]],
    idx_subset: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack dialog candidate log-odds for vectorized softmax calibration."""
    lo_parts: list[float] = []
    counts: list[int] = []
    golds: list[int] = []
    for di in idx_subset:
        lm = cand_log_odds_map(preds[int(di)])
        if not lm:
            continue
        tgt = df["target"].iat[int(di)]
        ks = list(lm.keys())
        if tgt != "NONE" and tgt not in lm:
            continue
        lo_parts.extend([float(np.clip(lm[k], -8.0, 8.0)) for k in ks])
        counts.append(len(ks))
        golds.append(ks.index(tgt) if tgt != "NONE" else -1)
    counts_a = np.array(counts, dtype=np.int64)
    starts = np.empty(len(counts_a), dtype=np.int64)
    starts[0] = 0
    if len(counts_a) > 1:
        np.cumsum(counts_a[:-1], out=starts[1:])
    dlg_ids = np.repeat(np.arange(len(counts_a), dtype=np.int64), counts_a)
    golds_a = np.array(golds, dtype=np.int64)
    gold_global = np.where(golds_a >= 0, starts + golds_a, -1)
    return np.array(lo_parts, dtype=np.float64), starts, dlg_ids, gold_global


def fit_dialog_temp_bias(
    pack: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    l2: float = 2.0,
) -> tuple[float, float]:
    """Fit dialog-level softmax temperature and bias minimizing negative log-likelihood."""
    lo_vec, starts, dlg_ids, gold_global = pack
    g_idx = gold_global[gold_global >= 0]
    inv = 1.0 / float(max(1, len(starts)))

    def loss_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = float(th[0]), float(th[1])
        scores = a * lo_vec + b
        m_d = np.maximum(0.0, np.maximum.reduceat(scores, starts))
        exp_c = np.exp(scores - m_d[dlg_ids])
        sum_exp_d = np.exp(-m_d) + np.add.reduceat(exp_c, starts)
        lse_d = m_d + np.log(sum_exp_d)
        nll = (float(lse_d.sum()) - float(scores[g_idx].sum())) * inv
        nll += 0.5 * l2 * inv * ((a - 1.0) ** 2 + b**2)
        diff = exp_c / sum_exp_d[dlg_ids]
        diff[g_idx] -= 1.0
        ga = float(np.dot(lo_vec, diff)) * inv + l2 * inv * (a - 1.0)
        gb = float(diff.sum()) * inv + l2 * inv * b
        return nll, np.array([ga, gb], dtype=np.float64)

    res = minimize(
        loss_grad,
        np.array([1.0, 0.0], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.1, 3.0), (-4.0, 4.0)],
    )
    return float(res.x[0]), float(res.x[1])


def apply_temp_bias(preds: list[dict[str, Any]], a: float, b: float) -> list[dict[str, float]]:
    out: list[dict[str, float]] = []
    for pr in preds:
        lm = cand_log_odds_map(pr)
        if not lm:
            out.append({})
            continue
        ks = list(lm.keys())
        sc = np.array([a * lm[k] + b for k in ks], dtype=np.float64)
        mx = max(0.0, float(sc.max()))
        ex = np.exp(sc - mx)
        denom = math.exp(-mx) + float(ex.sum())
        out.append({ks[i]: float(ex[i] / denom) for i in range(len(ks))})
    return out


def fit_convex_simplex_weights(
    df: pd.DataFrame,
    cal_models: dict[str, list[dict[str, float]]],
    model_names: list[str],
    idx_subset: np.ndarray,
    prior_w: np.ndarray,
    l2_prior: float = 0.05,
) -> np.ndarray:
    """Fit non-negative simplex weights minimizing dialog log-loss on calibrated mixtures."""
    n_m = len(model_names)
    rows_p = np.empty((len(idx_subset), n_m), dtype=np.float64)
    for row_i, di in enumerate(idx_subset):
        tgt = df["target"].iat[int(di)]
        for j, m in enumerate(model_names):
            cp = cal_models[m][int(di)]
            p = max(1e-6, 1.0 - sum(cp.values())) if tgt == "NONE" else cp.get(tgt, 1e-6)
            rows_p[row_i, j] = float(np.clip(p, 1e-6, 1.0))

    def loss_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
        ez = np.exp(z - z.max())
        w = ez / ez.sum()
        mix_p = np.clip(rows_p @ w, 1e-7, 1.0)
        nll = -float(np.mean(np.log(mix_p))) + 0.5 * l2_prior * float(np.sum((w - prior_w) ** 2))
        dl_dw = -(rows_p.T @ (1.0 / mix_p)) / len(rows_p) + l2_prior * (w - prior_w)
        dl_dz = w * (dl_dw - float(np.dot(w, dl_dw)))
        return nll, dl_dz

    z0 = np.log(np.clip(prior_w, 1e-4, 1.0))
    res = minimize(loss_grad, z0, jac=True, method="L-BFGS-B", options={"maxiter": 250})
    ez = np.exp(res.x - res.x.max())
    return ez / ez.sum()


def mix_calibrated_probs(
    cal_models: dict[str, list[dict[str, float]]],
    model_names: list[str],
    weights: np.ndarray,
    indices: list[int] | np.ndarray,
) -> list[dict[str, float]]:
    out: list[dict[str, float]] = []
    for di in indices:
        acc: dict[str, float] = {}
        for j, m in enumerate(model_names):
            wj = float(weights[j])
            if wj <= 1e-9:
                continue
            for s, p in cal_models[m][int(di)].items():
                acc[s] = acc.get(s, 0.0) + wj * p
        out.append(acc)
    return out


def run_ensemble_pipeline(
    data_dir: Path,
    runs_dir: Path,
    out_csv: Path,
    l2_cal: float = 2.0,
    l2_prior: float = 0.05,
    n_repeats: int = 5,
    n_splits: int = 5,
) -> dict[str, Any]:
    t0 = time.time()
    va_df = load_dataset(data_dir / "val.csv")
    te_df = load_dataset(data_dir / "test.csv")

    model_names = list(DEFAULT_MODELS)
    prior_w = np.array([PRIOR_WEIGHTS[m] for m in model_names], dtype=np.float64)
    prior_w /= prior_w.sum()

    va_models: dict[str, list[dict[str, Any]]] = {}
    te_models: dict[str, list[dict[str, Any]]] = {}
    for m in model_names:
        cids_v, prs_v = load_predictions(runs_dir / m / "val_preds.json.gz")
        va_models[m] = align_predictions(va_df, cids_v, prs_v)
        cids_t, prs_t = load_predictions(runs_dir / m / "test_preds.json.gz")
        te_models[m] = align_predictions(te_df, cids_t, prs_t)

    strat_key = va_df["vertical"].astype(str) + "_" + (va_df["target"] != "NONE").astype(int).astype(str)

    indiv_summary: dict[str, Any] = {}
    indiv_rep0_preds: dict[str, dict[str, str]] = {}
    for m in model_names:
        c_v = [cand_prob_map(p) for p in va_models[m]]
        f_fix, _, _ = compute_macro_f1(va_df, decide_from_cand_probs(va_df, c_v, {v: 0.45 for v in VERTICALS}))
        f_tun, per_tun, _ = tune_per_vertical_thresholds(va_df, c_v)
        n_raw, n_lsh = [], []
        pv_raw = {v: [] for v in VERTICALS}
        for rep in range(n_repeats):
            skf = StratifiedKFold(n_splits, shuffle=True, random_state=42 + rep * 17)
            pr_r: dict[str, str] = {}
            pr_l: dict[str, str] = {}
            for tr_i, va_i in skf.split(va_df, strat_key):
                tr_d = va_df.iloc[tr_i].reset_index(drop=True)
                va_d = va_df.iloc[va_i].reset_index(drop=True)
                tr_c = [c_v[i] for i in tr_i]
                va_c = [c_v[i] for i in va_i]
                _, _, t_rw = tune_per_vertical_thresholds(tr_d, tr_c)
                t_ls = bayes_shrunk_thresholds(tr_d, tr_c)
                pr_r.update(decide_from_cand_probs(va_d, va_c, t_rw))
                pr_l.update(decide_from_cand_probs(va_d, va_c, t_ls))
            fr, pvr, _ = compute_macro_f1(va_df, pr_r)
            fl, _, _ = compute_macro_f1(va_df, pr_l)
            n_raw.append(fr)
            n_lsh.append(fl)
            for v in VERTICALS:
                pv_raw[v].append(pvr[v])
            if rep == 0:
                indiv_rep0_preds[m] = pr_r
        indiv_summary[m] = {
            "fixed045": round(f_fix, 5),
            "nested5x5_raw_mean": round(float(np.mean(n_raw)), 5),
            "nested5x5_raw_std": round(float(np.std(n_raw)), 5),
            "nested5x5_lightSh_mean": round(float(np.mean(n_lsh)), 5),
            "tuned": round(f_tun, 5),
            "per_vert_nested": {v: round(float(np.mean(pv_raw[v])), 5) for v in VERTICALS},
            "per_vert_tuned": {v: round(per_tun[v], 5) for v in VERTICALS},
        }
        logger.info(
            "model=%-16s fix45=%.4f nested=%.4f+/-%.4f tuned=%.4f",
            m,
            f_fix,
            float(np.mean(n_raw)),
            float(np.std(n_raw)),
            f_tun,
        )

    raw_smart_lin = blend_linear(va_models, PRIOR_WEIGHTS, len(va_df))
    ens_names = ["RawSmartLin", "CalibSmartLin", "CalibConvexOpt"]
    ens_fix = {k: [] for k in ens_names}
    ens_raw = {k: [] for k in ens_names}
    ens_lsh = {k: [] for k in ens_names}
    ens_pv_raw = {k: {v: [] for v in VERTICALS} for k in ens_names}
    ens_pv_lsh = {k: {v: [] for v in VERTICALS} for k in ens_names}
    nested_weights: list[np.ndarray] = []
    rep0_oof_opt: list[dict[str, float]] = [{} for _ in range(len(va_df))]
    rep0_pred_opt_lsh: dict[str, str] = {}
    rep0_pred_opt_raw: dict[str, str] = {}

    for rep in range(n_repeats):
        skf = StratifiedKFold(n_splits, shuffle=True, random_state=42 + rep * 17)
        fold_ids = np.zeros(len(va_df), dtype=int)
        oof_cal_sw: list[dict[str, float]] = [{} for _ in range(len(va_df))]
        oof_cal_opt: list[dict[str, float]] = [{} for _ in range(len(va_df))]

        for fi, (tr_i, va_i) in enumerate(skf.split(va_df, strat_key)):
            fold_ids[va_i] = fi
            cal_all: dict[str, list[dict[str, float]]] = {}
            for m in model_names:
                a_m, b_m = fit_dialog_temp_bias(build_single_model_pack(va_df, va_models[m], tr_i), l2=l2_cal)
                cal_all[m] = apply_temp_bias(va_models[m], a_m, b_m)

            w_opt = fit_convex_simplex_weights(va_df, cal_all, model_names, tr_i, prior_w, l2_prior=l2_prior)
            nested_weights.append(w_opt)

            va_sw = mix_calibrated_probs(cal_all, model_names, prior_w, va_i)
            va_op = mix_calibrated_probs(cal_all, model_names, w_opt, va_i)
            for idx, d_sw, d_op in zip(va_i, va_sw, va_op):
                oof_cal_sw[int(idx)] = d_sw
                oof_cal_opt[int(idx)] = d_op

        if rep == 0:
            rep0_oof_opt = oof_cal_opt

        cmap = {
            "RawSmartLin": raw_smart_lin,
            "CalibSmartLin": oof_cal_sw,
            "CalibConvexOpt": oof_cal_opt,
        }
        for name, cands in cmap.items():
            f_fx, _, _ = compute_macro_f1(va_df, decide_from_cand_probs(va_df, cands, {v: 0.45 for v in VERTICALS}))
            ens_fix[name].append(f_fx)
            pr_r: dict[str, str] = {}
            pr_l: dict[str, str] = {}
            for fi in range(n_splits):
                ti = np.where(fold_ids != fi)[0]
                vi = np.where(fold_ids == fi)[0]
                td = va_df.iloc[ti].reset_index(drop=True)
                vd = va_df.iloc[vi].reset_index(drop=True)
                tc = [cands[i] for i in ti]
                vc = [cands[i] for i in vi]
                _, _, trw = tune_per_vertical_thresholds(td, tc)
                tls = bayes_shrunk_thresholds(td, tc)
                pr_r.update(decide_from_cand_probs(vd, vc, trw))
                pr_l.update(decide_from_cand_probs(vd, vc, tls))
            fr, pvr, _ = compute_macro_f1(va_df, pr_r)
            fl, pvl, _ = compute_macro_f1(va_df, pr_l)
            ens_raw[name].append(fr)
            ens_lsh[name].append(fl)
            for v in VERTICALS:
                ens_pv_raw[name][v].append(pvr[v])
                ens_pv_lsh[name][v].append(pvl[v])
            if rep == 0 and name == "CalibConvexOpt":
                rep0_pred_opt_lsh = pr_l
                rep0_pred_opt_raw = pr_r

    ens_summary: dict[str, Any] = {}
    for name in ens_names:
        ens_summary[name] = {
            "fixed045_mean": round(float(np.mean(ens_fix[name])), 5),
            "nested5x5_lightSh_mean": round(float(np.mean(ens_lsh[name])), 5),
            "nested5x5_lightSh_std": round(float(np.std(ens_lsh[name])), 5),
            "nested5x5_raw_mean": round(float(np.mean(ens_raw[name])), 5),
            "nested5x5_raw_std": round(float(np.std(ens_raw[name])), 5),
            "per_vert_lightSh": {v: round(float(np.mean(ens_pv_lsh[name][v])), 5) for v in VERTICALS},
            "per_vert_raw": {v: round(float(np.mean(ens_pv_raw[name][v])), 5) for v in VERTICALS},
        }
        st = ens_summary[name]
        logger.info(
            "ensemble=%-15s fix45=%.4f lightSh=%.4f+/-%.4f raw=%.4f+/-%.4f",
            name,
            st["fixed045_mean"],
            st["nested5x5_lightSh_mean"],
            st["nested5x5_lightSh_std"],
            st["nested5x5_raw_mean"],
            st["nested5x5_raw_std"],
        )

    boot_ci = stratified_bootstrap_ci(
        va_df,
        rep0_pred_opt_lsh,
        {
            "qwen25_7b": indiv_rep0_preds["qwen25_7b"],
            "qwen25_3b": indiv_rep0_preds["qwen25_3b"],
            "ruroberta_large": indiv_rep0_preds["ruroberta_large"],
            "tfidf_v2": indiv_rep0_preds["tfidf_v2"],
        },
        n_boot=1000,
        seed=42,
    )

    # Full-val + 5-fold bagged calibrated inference on test.csv
    all_idx = np.arange(len(va_df))
    full_cal_params: dict[str, dict[str, float]] = {}
    full_va_cal: dict[str, list[dict[str, float]]] = {}
    full_te_cal: dict[str, list[dict[str, float]]] = {}
    for m in model_names:
        a_m, b_m = fit_dialog_temp_bias(build_single_model_pack(va_df, va_models[m], all_idx), l2=l2_cal)
        full_cal_params[m] = {"a": round(a_m, 4), "b": round(b_m, 4)}
        full_va_cal[m] = apply_temp_bias(va_models[m], a_m, b_m)
        full_te_cal[m] = apply_temp_bias(te_models[m], a_m, b_m)

    w_full = fit_convex_simplex_weights(va_df, full_va_cal, model_names, all_idx, prior_w, l2_prior=l2_prior)
    te_full_mix = mix_calibrated_probs(full_te_cal, model_names, w_full, np.arange(len(te_df)))

    skf0 = StratifiedKFold(n_splits, shuffle=True, random_state=42)
    te_fold_mixes: list[list[dict[str, float]]] = []
    fold_thrs: list[dict[str, float]] = []
    for tr_i, _ in skf0.split(va_df, strat_key):
        cal_va_f: dict[str, list[dict[str, float]]] = {}
        cal_te_f: dict[str, list[dict[str, float]]] = {}
        for m in model_names:
            a_m, b_m = fit_dialog_temp_bias(build_single_model_pack(va_df, va_models[m], tr_i), l2=l2_cal)
            cal_va_f[m] = apply_temp_bias(va_models[m], a_m, b_m)
            cal_te_f[m] = apply_temp_bias(te_models[m], a_m, b_m)
        w_f = fit_convex_simplex_weights(va_df, cal_va_f, model_names, tr_i, prior_w, l2_prior=l2_prior)
        te_fold_mixes.append(mix_calibrated_probs(cal_te_f, model_names, w_f, np.arange(len(te_df))))
        tr_d = va_df.iloc[tr_i].reset_index(drop=True)
        tr_c = [rep0_oof_opt[i] for i in tr_i]
        fold_thrs.append(bayes_shrunk_thresholds(tr_d, tr_c))

    te_final_probs: list[dict[str, float]] = []
    for i in range(len(te_df)):
        acc: dict[str, float] = {}
        for s, p in te_full_mix[i].items():
            acc[s] = acc.get(s, 0.0) + 0.5 * p
        for fm in te_fold_mixes:
            for s, p in fm[i].items():
                acc[s] = acc.get(s, 0.0) + (0.5 / n_splits) * p
        te_final_probs.append(acc)

    oof_thr_lsh = bayes_shrunk_thresholds(va_df, rep0_oof_opt)
    med_fold_thr = {v: float(np.median([t[v] for t in fold_thrs])) for v in VERTICALS}
    final_thr = {v: 0.5 * oof_thr_lsh[v] + 0.5 * med_fold_thr[v] for v in VERTICALS}

    pred_map = decide_from_cand_probs(te_df, te_final_probs, final_thr)
    cleaned: dict[str, str] = {}
    n_clean_fix = 0
    for cid, val in pred_map.items():
        v = val.strip()
        if v != "NONE":
            v2 = v.rstrip("?").strip()
            if v2 != v:
                n_clean_fix += 1
                v = v2
            if not v:
                v = "NONE"
        cleaned[cid] = v

    out_df = pd.DataFrame(
        {"chat_id": te_df["chat_id"], "target_price": [cleaned[c] for c in te_df["chat_id"]]}
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False, encoding="utf-8")

    oof_f1_raw, oof_pv_raw, oof_st_raw = compute_macro_f1(va_df, rep0_pred_opt_raw)
    oof_f1_lsh, oof_pv_lsh, oof_st_lsh = compute_macro_f1(va_df, rep0_pred_opt_lsh)

    meta_out = {
        "winner": "CalibConvexOpt",
        "elapsed_sec": round(time.time() - t0, 1),
        "hyperparams": {"l2_cal": l2_cal, "l2_prior": l2_prior, "light_bayes_shrink": DEFAULT_BAYES_SHRINK},
        "full_val_calibration_params": full_cal_params,
        "full_val_simplex_weights": {m: round(float(w), 4) for m, w in zip(model_names, w_full)},
        "mean_nested_simplex_weights": {
            m: round(float(w), 4) for m, w in zip(model_names, np.mean(nested_weights, axis=0))
        },
        "individual_models_5x5_nested_cv": indiv_summary,
        "ensemble_5x5_nested_cv": ens_summary,
        "rep0_nested_oof_breakdown": {
            "lightSh_macro_f1": round(oof_f1_lsh, 5),
            "lightSh_per_vert": {k: round(v, 5) for k, v in oof_pv_lsh.items()},
            "lightSh_stats": oof_st_lsh,
            "raw_macro_f1": round(oof_f1_raw, 5),
            "raw_per_vert": {k: round(v, 5) for k, v in oof_pv_raw.items()},
            "raw_stats": oof_st_raw,
        },
        "bootstrap_1000x_ci95": boot_ci,
        "final_thresholds": {v: round(final_thr[v], 4) for v in VERTICALS},
        "n_test_rows": len(out_df),
        "n_test_prices": int((out_df["target_price"] != "NONE").sum()),
        "test_pos_rate_by_vertical": {
            v: round(float((out_df.loc[te_df["vertical"] == v, "target_price"] != "NONE").mean()), 4)
            for v in VERTICALS
        },
        "val_pos_rate_by_vertical": {
            v: round(float((va_df.loc[va_df["vertical"] == v, "target"] != "NONE").mean()), 4)
            for v in VERTICALS
        },
        "n_clean_fix": n_clean_fix,
    }
    (runs_dir / "ensemble_summary.json").write_text(
        json.dumps(meta_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info("Saved %s (%d rows, %d prices) in %.1fs", out_csv, len(out_df), meta_out["n_test_prices"], time.time() - t0)
    return meta_out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Fit calibrated convex ensemble and generate answer.csv")
    ap.add_argument("--data-dir", "--data_dir", dest="data_dir", default="data")
    ap.add_argument("--runs-dir", "--runs_dir", dest="runs_dir", default="runs")
    ap.add_argument("--out-csv", "--out_csv", dest="out_csv", default="answer.csv")
    ap.add_argument("--l2-cal", "--l2_cal", dest="l2_cal", type=float, default=2.0)
    ap.add_argument("--l2-prior", "--l2_prior", dest="l2_prior", type=float, default=0.05)
    ap.add_argument("--n-repeats", "--n_repeats", dest="n_repeats", type=int, default=5)
    ap.add_argument("--n-splits", "--n_splits", dest="n_splits", type=int, default=5)
    args = ap.parse_args()
    run_ensemble_pipeline(
        data_dir=Path(args.data_dir),
        runs_dir=Path(args.runs_dir),
        out_csv=Path(args.out_csv),
        l2_cal=args.l2_cal,
        l2_prior=args.l2_prior,
        n_repeats=args.n_repeats,
        n_splits=args.n_splits,
    )


if __name__ == "__main__":
    main()
