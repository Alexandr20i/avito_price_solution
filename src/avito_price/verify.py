"""Submission format and distribution checks for answer.csv."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import pandas as pd

from avito_price.data import VERTICALS, load_dataset


def verify_submission(
    answer_csv: Path,
    test_csv: Path,
    val_csv: Path,
) -> dict[str, Any]:
    raw_bytes = answer_csv.read_bytes()
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        raise ValueError("UTF-8 BOM detected; plain UTF-8 is required")
    text = raw_bytes.decode("utf-8")

    rows = list(csv.reader(text.splitlines()))
    if not rows or rows[0] != ["chat_id", "target_price"]:
        raise ValueError(f"Invalid header: {rows[0] if rows else None}")
    if any(len(r) != 2 for r in rows):
        raise ValueError("Every CSV row must have exactly 2 columns")

    ans = pd.read_csv(answer_csv, dtype=str, keep_default_na=False)
    te_df = load_dataset(test_csv)
    va_df = load_dataset(val_csv)

    if list(ans.columns) != ["chat_id", "target_price"]:
        raise ValueError(f"Unexpected columns: {list(ans.columns)}")
    if len(ans) != len(te_df):
        raise ValueError(f"Row count mismatch: {len(ans)} vs {len(te_df)}")
    if ans["chat_id"].nunique() != len(te_df):
        raise ValueError("Duplicate chat_id entries found")
    if list(ans["chat_id"]) != list(te_df["chat_id"]):
        raise ValueError("chat_id sequence does not match test.csv")

    vals = ans["target_price"].tolist()
    if any(v == "" for v in vals):
        raise ValueError("Empty target_price values found")
    if any(v != v.strip() for v in vals):
        raise ValueError("Leading or trailing whitespace found in target_price")
    if any(v != "NONE" and v.endswith("?") for v in vals):
        raise ValueError("Trailing '?' found in target_price")
    if any(v.lower() == "none" and v != "NONE" for v in vals):
        raise ValueError("Non-uppercase NONE found")
    if any("\n" in v or "\r" in v for v in vals):
        raise ValueError("Newline character found in target_price")

    merged = te_df.merge(ans, on="chat_id", how="inner")
    n_pos = 0
    n_in_buyer = 0
    n_in_any = 0
    for r in merged.itertuples(index=False):
        tp = r.target_price
        if tp == "NONE":
            continue
        n_pos += 1
        n_in_buyer += int(any(tp in m["text"] for m in r.msgs if not m["side"]))
        n_in_any += int(any(tp in m["text"] for m in r.msgs))

    by_vertical = {}
    for v in VERTICALS:
        te_v = merged[merged["vertical"] == v]
        va_v = va_df[va_df["vertical"] == v]
        by_vertical[v] = {
            "test_n": int(len(te_v)),
            "test_pos": int((te_v["target_price"] != "NONE").sum()),
            "test_pos_rate": round(float((te_v["target_price"] != "NONE").mean()), 4),
            "val_n": int(len(va_v)),
            "val_pos": int((va_v["target"] != "NONE").sum()),
            "val_pos_rate": round(float((va_v["target"] != "NONE").mean()), 4),
        }

    return {
        "status": "PASSED",
        "answer_csv": str(answer_csv),
        "n_rows": len(ans),
        "n_positive": n_pos,
        "pos_rate_overall": round(n_pos / len(ans), 4),
        "val_pos_rate_overall": round(float((va_df["target"] != "NONE").mean()), 4),
        "n_with_comma": sum(1 for v in vals if "," in v),
        "exact_in_buyer_rate": round(n_in_buyer / max(1, n_pos), 5),
        "exact_in_any_rate": round(n_in_any / max(1, n_pos), 5),
        "by_vertical": by_vertical,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify answer.csv against competition format rules")
    ap.add_argument("--answer-csv", "--answer_csv", dest="answer_csv", default="answer.csv")
    ap.add_argument("--test-csv", "--test_csv", dest="test_csv", default="data/test.csv")
    ap.add_argument("--val-csv", "--val_csv", dest="val_csv", default="data/val.csv")
    args = ap.parse_args()
    report = verify_submission(Path(args.answer_csv), Path(args.test_csv), Path(args.val_csv))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
