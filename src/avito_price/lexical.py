"""Regex candidate extractor and TF-IDF logistic regression baseline model."""
from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from avito_price.data import VERTICALS, load_dataset, normalize_message_with_map
from avito_price.features import NW, extract_seller_values, parse_price_value
from avito_price.io import save_gz_json
from avito_price.metrics import tune_per_vertical_thresholds

logger = logging.getLogger(__name__)

NUM_PAT = (
    r"\d{1,3}(?:[ \u00a0.,'’:]\d{3})+(?:[.,]\d+)?"
    r"|\d+[ \u00a0]000"
    r"|\d+(?:[.,]\d+)?"
)
UNIT_PAT = (
    r"(?:тысяч\w*|тыс\.?|тыщ\w*|тыч\w*|тыр\w*|тысч|тиш\w*|штук\w*|миллион\w*|милион\w*|мильон\w*|млн\.?|мил\b|лям\w*|лур\w*|"
    r"т\.?\s?р\.?|тр\b|мр\b|к{1,2}\b|k\b|т\b\.?|мл\.?\s?р?\.?|м\b|ть\b)"
)
CUR_PAT = r"(?:\s?(?:рублей|рубля|рубль|руб\.?|рэ|₽|\$|€|р\b\.?|дирхам\w*|доллар\w*))"
TAIL_PAT = r"(?:\s?(?:/\s?мес(?:яц)?|в\s+месяц|\+\s?(?:ку|коммунал\w*|счетчик\w*)))?"

PAT_COMP_MLN = re.compile(
    r"(?<!\d)(?:\d+(?:[.,]\d+)?\s*(?:млн\.?|мил\w*|миллион\w*|лям\w*|м)\s+\d{1,3}(?:\s*(?:тыс\.?|т\.?р\.?|к))?|"
    r"(?:миллион\w*|милион\w*|мильон\w*|лям\w*)\s+(?:\d{1,3}|" + NW + r"))(?![а-яё\d])",
    re.I,
)
PAT_NUM = re.compile(
    r"(?<!\d)(?<!\d[.,])(?:" + NUM_PAT + r")(?:\s?" + UNIT_PAT + r")?(?:" + CUR_PAT + r")?" + TAIL_PAT,
    re.I,
)
PAT_WORD = re.compile(
    r"(?<![а-яёa-z])(?:"
    r"(?:" + NW + r"\s+)+(?:" + UNIT_PAT + r")(?:" + CUR_PAT + r")?"
    r"|(?:тысяч\w*|тыс\.?|мил\w*|млн\.?)\s+(?:за\s+)?\d+(?:[.,]\d+)?"
    r"|(?:полтора|пол)\s?(?:миллион\w*|млн\.?|лям\w*|цены)"
    r"|(?:" + NW + r"\s+" + NW + r")"
    r"|(?:миллион|милион|мильон|лям|лямчик|полтинник|полтос|сотку|сотка|тысячу|десятку|косарь|полмиллиона|двестиписят|трехсот|сто|пять)\w*"
    r")(?![а-яё])",
    re.I,
)
TOK = re.compile(r"\w+|[^\w\s]")

NUM_COLS = [
    "has_unit",
    "has_cur",
    "bi",
    "nb",
    "n_msgs",
    "msg_i",
    "ci",
    "nc_msg",
    "msg_len",
    "rel_pos",
    "has_seller",
    "sp_eq",
    "n_cands",
    "is_max",
    "rank",
    "ratio_max",
    "ratio_seller",
    "logval",
    "val_nan",
    "is_first",
    "is_last",
]


def norm_tok(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = re.sub(r"<[^>]+>", lambda m: " " + re.sub(r"[^a-z]", "", m.group(0).lower()) + " ", text)
    text = re.sub(r"\d+", "N", text)
    return " ".join(TOK.findall(text))


def shape_str(s: str) -> str:
    s = re.sub(r"\d", "9", s.lower())
    s = re.sub(r"9+", "9", s)
    return s.replace(" ", "_")


def extract_candidates(raw_text: str) -> list[tuple[int, int, str]]:
    """Extract price candidate spans mapped back to exact offsets in raw_text."""
    norm_t, cmap = normalize_message_with_map(raw_text)
    seen: set[tuple[int, int]] = set()
    out: list[tuple[int, int, str]] = []
    for pat in (PAT_COMP_MLN, PAT_NUM, PAT_WORD):
        for m in pat.finditer(norm_t):
            s, e = m.start(), m.end()
            while s < e and (cmap[s][0] < 0 or norm_t[s].isspace()):
                s += 1
            while e > s and (cmap[e - 1][0] < 0 or norm_t[e - 1].isspace()):
                e -= 1
            if s >= e:
                continue
            os_, oe_ = cmap[s][0], cmap[e - 1][1]
            sub = raw_text[os_:oe_].strip()
            if not sub:
                continue
            variants = [(os_, oe_, sub)]
            if sub.endswith(".") and len(sub) > 1:
                sub2 = sub.rstrip(".").strip()
                if sub2:
                    variants.append((os_, os_ + len(sub2), sub2))
            for a, b, txt in variants:
                if (a, b) not in seen:
                    seen.add((a, b))
                    out.append((a, b, txt))
    return out


def build_candidate_df(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for di, r in enumerate(df.itertuples(index=False)):
        msgs = r.msgs
        buyer_idx = [i for i, m in enumerate(msgs) if not m["side"]]
        nb = len(buyer_idx)
        seller_vals = extract_seller_values(msgs)
        dlg: list[dict[str, Any]] = []
        for bi, mi in enumerate(buyer_idx):
            text = msgs[mi]["text"]
            cs = extract_candidates(text)
            prev_s = next((norm_tok(msgs[j]["text"]) for j in range(mi - 1, -1, -1) if msgs[j]["side"]), "")
            next_s = next((norm_tok(msgs[j]["text"]) for j in range(mi + 1, len(msgs)) if msgs[j]["side"]), "")
            for ci, (a, b, s) in enumerate(cs):
                val, has_unit, has_cur = parse_price_value(s)
                dlg.append(
                    {
                        "di": di,
                        "chat_id": r.chat_id,
                        "vertical": r.vertical,
                        "cand": s,
                        "left": norm_tok(text[max(0, a - 60) : a]),
                        "right": norm_tok(text[b : b + 60]),
                        "msg": norm_tok(text[:a] + " CAND " + text[b:]),
                        "prev_s": prev_s,
                        "next_s": next_s,
                        "shape": f"{shape_str(s)} v_{r.vertical}",
                        "val": val,
                        "has_unit": has_unit,
                        "has_cur": has_cur,
                        "bi": bi,
                        "nb": nb,
                        "n_msgs": len(msgs),
                        "msg_i": mi,
                        "ci": ci,
                        "nc_msg": len(cs),
                        "msg_len": len(text),
                        "rel_pos": a / max(1, len(text)),
                        "has_seller": int(bool(seller_vals)),
                        "sp_last": seller_vals[-1] if seller_vals else np.nan,
                        "sp_eq": int(not np.isnan(val) and any(abs(sv - val) < 1e-6 for sv in seller_vals)),
                    }
                )
        valid = [d["val"] for d in dlg if not np.isnan(d["val"])]
        vmax = max(valid) if valid else np.nan
        for d in dlg:
            d["n_cands"] = len(dlg)
            d["is_max"] = int(not np.isnan(d["val"]) and d["val"] == vmax)
            d["rank"] = sum(1 for v in valid if v > d["val"]) if not np.isnan(d["val"]) else 9
            d["ratio_max"] = (
                np.log1p(max(0.0, d["val"])) - np.log1p(max(0.0, vmax))
                if (not np.isnan(d["val"]) and valid)
                else 0.0
            )
            d["ratio_seller"] = (
                np.log1p(max(0.0, d["val"])) - np.log1p(max(0.0, d["sp_last"]))
                if (not np.isnan(d["val"]) and not np.isnan(d["sp_last"]))
                else 0.0
            )
        rows.extend(dlg)
    return pd.DataFrame(rows)


def make_num_matrix(c: pd.DataFrame) -> np.ndarray:
    c = c.copy()
    c["logval"] = np.log1p(c["val"].fillna(0.0).clip(lower=0.0))
    c["val_nan"] = c["val"].isna().astype(int)
    c["is_first"] = (c["bi"] == 0).astype(int)
    c["is_last"] = (c["bi"] == c["nb"] - 1).astype(int)
    for col in ("msg_len", "n_msgs", "nb", "msg_i"):
        c[col] = np.log1p(c[col])
    x_df = pd.DataFrame(index=c.index)
    for k in NUM_COLS:
        x_df[k] = c[k].astype(float)
    for v in VERTICALS:
        x_df[f"v_{v}"] = (c["vertical"] == v).astype(float)
    return x_df.fillna(0.0).values


def to_pred_list(df: pd.DataFrame, cdf: pd.DataFrame, probs: np.ndarray, top_k: int = 8) -> list[dict[str, Any]]:
    by_di: list[dict[str, float]] = [{} for _ in range(len(df))]
    for di, s, p in zip(cdf["di"].values, cdf["cand"].values, probs):
        d = by_di[int(di)]
        if s not in d or p > d[s]:
            d[str(s)] = float(p)
    out: list[dict[str, Any]] = []
    for d in by_di:
        if not d:
            out.append({"p_none": 1.0, "hp_max": 0.0, "cands": []})
            continue
        top = sorted(d.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        p_none = max(1e-5, 1.0 - top[0][1])
        cands = []
        for s, p in top:
            lo = float(np.clip(np.log(np.clip(p, 1e-6, 1.0 - 1e-6) / np.clip(1.0 - p, 1e-6, 1.0 - 1e-6)), -10.0, 10.0))
            cands.append({"s": s, "p": round(p, 6), "lo": round(lo, 4)})
        out.append({"p_none": round(p_none, 6), "hp_max": round(1.0 - p_none, 5), "cands": cands})
    return out


def train_lexical_model(data_dir: Path, out_dir: Path) -> None:
    tr = load_dataset(data_dir / "train.csv", drop_conflicting_dups=True)
    va = load_dataset(data_dir / "val.csv")
    te = load_dataset(data_dir / "test.csv")

    ctr, cva, cte = build_candidate_df(tr), build_candidate_df(va), build_candidate_df(te)
    tgt_tr = dict(zip(tr["chat_id"], tr["target"]))
    tgt_va = dict(zip(va["chat_id"], va["target"]))
    ytr = (ctr["cand"] == ctr["chat_id"].map(tgt_tr)).astype(int).values
    yva = (cva["cand"] == cva["chat_id"].map(tgt_va)).astype(int).values

    found_va = set(cva.loc[yva == 1, "chat_id"])
    pos_va = va[va["target"] != "NONE"]
    logger.info(
        "Candidate val ceiling: %.4f (%d/%d)",
        pos_va["chat_id"].isin(found_va).mean(),
        int(pos_va["chat_id"].isin(found_va).sum()),
        len(pos_va),
    )

    kw = {"sublinear_tf": True, "min_df": 3, "max_features": 70000}
    vecs = {
        "left": TfidfVectorizer(ngram_range=(1, 3), **kw),
        "right": TfidfVectorizer(ngram_range=(1, 3), **kw),
        "msg": TfidfVectorizer(ngram_range=(1, 2), **kw),
        "prev_s": TfidfVectorizer(ngram_range=(1, 2), **kw),
        "next_s": TfidfVectorizer(ngram_range=(1, 2), **kw),
        "shape": TfidfVectorizer(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 1), min_df=1),
    }
    scaler = StandardScaler()

    def _build_matrix(c: pd.DataFrame, fit: bool):
        parts = [v.fit_transform(c[k]) if fit else v.transform(c[k]) for k, v in vecs.items()]
        num = make_num_matrix(c)
        parts.append(sparse.csr_matrix(scaler.fit_transform(num) if fit else scaler.transform(num)))
        return sparse.hstack(parts).tocsr()

    x_tr = _build_matrix(ctr, True)
    x_va = _build_matrix(cva, False)
    x_te = _build_matrix(cte, False)

    clf = LogisticRegression(C=2.0, max_iter=2000)
    clf.fit(x_tr, ytr)
    val_preds = to_pred_list(va, cva, clf.predict_proba(x_va)[:, 1])
    test_preds = to_pred_list(te, cte, clf.predict_proba(x_te)[:, 1])

    c_va = [{c["s"]: c["p"] for c in pr["cands"]} for pr in val_preds]
    f1_t, per_t, _ = tune_per_vertical_thresholds(va, c_va)
    logger.info("tfidf_v2 val tuned macro-F1=%.4f | %s", f1_t, {k: round(v, 4) for k, v in per_t.items()})

    out_dir.mkdir(parents=True, exist_ok=True)
    save_gz_json(out_dir / "val_preds.json.gz", {"chat_id": va["chat_id"].tolist(), "preds": val_preds})
    save_gz_json(out_dir / "test_preds.json.gz", {"chat_id": te["chat_id"].tolist(), "preds": test_preds})


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Train lexical TF-IDF candidate model")
    ap.add_argument("--data-dir", "--data_dir", dest="data_dir", default="data")
    ap.add_argument("--out-dir", "--out_dir", dest="out_dir", default="runs/tfidf_v2")
    args = ap.parse_args()
    train_lexical_model(Path(args.data_dir), Path(args.out_dir))


if __name__ == "__main__":
    main()
