"""Shared I/O helpers, prediction loaders, and RNG seeding."""
from __future__ import annotations

import gzip
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def save_gz_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    tmp.replace(path)


def load_predictions(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        obj = json.load(f)
    return obj["chat_id"], obj["preds"]


def align_predictions(
    df: pd.DataFrame,
    chat_ids: list[str],
    preds: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_id = dict(zip(chat_ids, preds))
    return [by_id[cid] for cid in df["chat_id"]]


def cand_prob_map(pred: dict[str, Any]) -> dict[str, float]:
    return {c["s"]: float(c["p"]) for c in pred.get("cands", [])}


def cand_log_odds_map(pred: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for c in pred.get("cands", []):
        if "lo" in c:
            out[c["s"]] = float(np.clip(c["lo"], -12.0, 12.0))
        else:
            p = float(np.clip(c["p"], 1e-6, 1.0 - 1e-6))
            p_none = float(np.clip(pred.get("p_none", 1.0 - p), 1e-6, 1.0 - 1e-6))
            out[c["s"]] = float(np.clip(math.log(p / p_none), -12.0, 12.0))
    return out
