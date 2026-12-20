"""Dataset loading, offset-preserving text normalization, and span alignment."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

VERTICALS = ("Goods", "Transport", "Realty", "Services")
VERTICAL_TO_ID = {v: i for i, v in enumerate(VERTICALS)}
VERTICAL_RU = {
    "Goods": "Товары",
    "Transport": "Транспорт",
    "Realty": "Недвижимость",
    "Services": "Услуги",
}

TAG_BUYER = "Покупатель: "
TAG_SELLER = "Продавец: "

_RE_UNICODE_ESC = re.compile(r"\\u[0-9a-fA-F]{4}(?:\\u[0-9a-fA-F]{4})?")


def _decode_escape(raw: str) -> str:
    try:
        decoded = raw.encode("ascii").decode("unicode_escape")
        decoded = decoded.encode("utf-16", "surrogatepass").decode("utf-16", errors="ignore")
        if decoded and all(ord(c) >= 32 for c in decoded):
            return f" {decoded} "
    except Exception:
        pass
    return " "


def normalize_message_with_map(raw_text: str) -> tuple[str, list[tuple[int, int]]]:
    """Decode literal unicode escapes while maintaining exact offsets into raw_text.

    Inserted or decoded characters map to (-1, -1) so extracted spans trim back
    to exact substrings in raw_text.
    """
    if "\\u" not in raw_text:
        return raw_text, [(i, i + 1) for i in range(len(raw_text))]

    out_parts: list[str] = []
    char_map: list[tuple[int, int]] = []
    pos = 0
    for m in _RE_UNICODE_ESC.finditer(raw_text):
        s, e = m.start(), m.end()
        if s > pos:
            out_parts.append(raw_text[pos:s])
            char_map.extend((i, i + 1) for i in range(pos, s))
        repl = _decode_escape(m.group(0))
        out_parts.append(repl)
        char_map.extend([(-1, -1)] * len(repl))
        pos = e
    if pos < len(raw_text):
        out_parts.append(raw_text[pos:])
        char_map.extend((i, i + 1) for i in range(pos, len(raw_text)))
    return "".join(out_parts), char_map


def load_dataset(path: str | Path, drop_conflicting_dups: bool = False) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "target" in df.columns:
        df.loc[df["target"] == "", "target"] = "NONE"
        if drop_conflicting_dups:
            dup_counts = df.groupby("chat_id")["target"].nunique()
            conflict_ids = set(dup_counts[dup_counts > 1].index)
            if conflict_ids:
                df = df[~df["chat_id"].isin(conflict_ids)]
    df = df.drop_duplicates("chat_id", keep="first").reset_index(drop=True)
    df["msgs"] = df["payload"].apply(json.loads)
    return df


def build_dialog_repr(
    msgs: list[dict[str, Any]],
    vertical: str,
    compress_media_spam: bool = True,
    include_prefix: bool = True,
) -> dict[str, Any]:
    """Serialize dialog turns with character-level mapping back to buyer messages."""
    header = f"Категория: {VERTICAL_RU.get(vertical, vertical)} ({vertical})"
    prefix = f"{header}.\n" if include_prefix else ""
    parts: list[str] = [prefix] if prefix else []
    norm_to_orig: list[tuple[int, int, int]] = [(-1, -1, -1)] * len(prefix)
    buyer_spans: list[tuple[int, int, int]] = []
    msg_raw_texts = [m["text"] for m in msgs]

    cur_len = len(prefix)
    i = 0
    n = len(msgs)
    while i < n:
        m = msgs[i]
        side = bool(m["side"])
        raw = m["text"]

        if compress_media_spam and raw.strip() in ("<IMAGE>", "<VIDEO>"):
            tag_val = raw.strip()
            j = i + 1
            while j < n and bool(msgs[j]["side"]) == side and msgs[j]["text"].strip() == tag_val:
                j += 1
            count = j - i
            speaker = TAG_SELLER if side else TAG_BUYER
            body = f"{tag_val} x{count}" if count > 1 else tag_val
            chunk = f"{speaker}{body}\n"
            parts.append(chunk)
            norm_to_orig.extend([(-1, -1, -1)] * len(chunk))
            cur_len += len(chunk)
            i = j
            continue

        speaker = TAG_SELLER if side else TAG_BUYER
        parts.append(speaker)
        norm_to_orig.extend([(-1, -1, -1)] * len(speaker))
        cur_len += len(speaker)

        norm_m, cmap = normalize_message_with_map(raw)
        start_c = cur_len
        parts.append(norm_m)
        if not side:
            norm_to_orig.extend((i, os_, oe_) for os_, oe_ in cmap)
            buyer_spans.append((start_c, cur_len + len(norm_m), i))
        else:
            norm_to_orig.extend([(-1, -1, -1)] * len(norm_m))
        cur_len += len(norm_m)

        parts.append("\n")
        norm_to_orig.append((-1, -1, -1))
        cur_len += 1
        i += 1

    return {
        "header": header,
        "text": "".join(parts),
        "buyer_spans": buyer_spans,
        "msg_raw_texts": msg_raw_texts,
        "norm_to_orig": norm_to_orig,
    }


def extract_orig_span(
    dialog_repr: dict[str, Any],
    norm_s: int,
    norm_e: int,
) -> tuple[int, int, int, str] | None:
    """Map normalized span [norm_s, norm_e) back to a single original buyer message."""
    n2o = dialog_repr["norm_to_orig"]
    s = max(0, norm_s)
    e = min(len(n2o), norm_e)
    while s < e and (n2o[s][0] < 0 or n2o[s][1] < 0):
        s += 1
    while e > s and (n2o[e - 1][0] < 0 or n2o[e - 1][1] < 0):
        e -= 1
    if s >= e:
        return None
    msg_idx = n2o[s][0]
    if n2o[e - 1][0] != msg_idx:
        return None
    orig_s = n2o[s][1]
    orig_e = n2o[e - 1][2]
    if orig_s < 0 or orig_e <= orig_s:
        return None
    raw_msg = dialog_repr["msg_raw_texts"][msg_idx]
    while orig_s < orig_e and raw_msg[orig_s].isspace():
        orig_s += 1
    while orig_e > orig_s and raw_msg[orig_e - 1].isspace():
        orig_e -= 1
    if orig_e <= orig_s:
        return None
    return msg_idx, orig_s, orig_e, raw_msg[orig_s:orig_e]


def find_gold_norm_intervals(dialog_repr: dict[str, Any], target: str) -> list[tuple[int, int]] | None:
    """Locate normalized intervals matching target inside buyer messages."""
    if target == "NONE":
        return []
    text = dialog_repr["text"]
    buyer_spans = dialog_repr["buyer_spans"]
    if not buyer_spans:
        return None

    starts_digit = bool(re.match(r"^\d", target))
    starts_alpha = bool(re.match(r"^[а-яёa-z]", target, re.I))
    ends_digit = bool(re.search(r"\d$", target))
    ends_alpha = bool(re.search(r"[а-яёa-z]$", target, re.I))

    if starts_digit:
        pre = r"(?<!\d)(?<!\d[.,])(?<!\d[ \u00a0])"
    elif starts_alpha:
        pre = r"(?<![а-яёa-z])"
    else:
        pre = ""

    if ends_digit:
        post = r"(?!\d)(?![.,]\d)(?![ \u00a0]\d{3}(?!\d))"
    elif ends_alpha:
        post = r"(?![а-яёa-z])"
    else:
        post = ""

    esc = re.escape(target)
    pat_strict = re.compile(pre + esc + post)

    def _collect(pat: re.Pattern[str]) -> list[tuple[int, int]]:
        hits: list[tuple[int, int]] = []
        for bs, be, _ in buyer_spans:
            seg = text[bs:be]
            for m in pat.finditer(seg):
                ns, ne = bs + m.start(), bs + m.end()
                res = extract_orig_span(dialog_repr, ns, ne)
                if res is not None and res[3] == target:
                    hits.append((ns, ne))
        return hits

    hits = _collect(pat_strict)
    if not hits:
        hits = _collect(re.compile(esc))
    return hits or None


def make_stratified_folds(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None = None,
    n_splits: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    tr = train_df.copy()
    tr["is_val"] = 0
    if val_df is not None:
        va = val_df.copy()
        va["is_val"] = 1
        full = pd.concat([tr, va], ignore_index=True)
    else:
        full = tr.reset_index(drop=True)

    strat_key = (
        full["vertical"].astype(str)
        + "_"
        + full["is_val"].astype(str)
        + "_"
        + (full["target"] != "NONE").astype(int).astype(str)
    )
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.zeros(len(full), dtype=int)
    for fold_idx, (_, val_idx) in enumerate(skf.split(full, strat_key)):
        folds[val_idx] = fold_idx
    full["fold"] = folds
    return full
