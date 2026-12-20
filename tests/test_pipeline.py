"""Unit tests for text normalization, alignment, metrics, calibration, and submission checks."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from avito_price.data import (
    build_dialog_repr,
    extract_orig_span,
    find_gold_norm_intervals,
    normalize_message_with_map,
)
from avito_price.ensemble import apply_temp_bias, build_single_model_pack, fit_convex_simplex_weights, fit_dialog_temp_bias
from avito_price.features import parse_price_value
from avito_price.metrics import compute_macro_f1
from avito_price.verify import verify_submission


def test_normalize_escaped_emoji_preserves_exact_offsets() -> None:
    raw = r"Ищем в пределах 30\uD83D\uDE05 и \uD83E\uDD1D100"
    norm, cmap = normalize_message_with_map(raw)
    assert len(norm) == len(cmap)
    assert "30" in norm and "100" in norm

    rep = build_dialog_repr([{"side": False, "text": raw}], "Services", include_prefix=False)
    for target in ("30", "100"):
        hits = find_gold_norm_intervals(rep, target)
        assert hits is not None and len(hits) == 1
        orig = extract_orig_span(rep, hits[0][0], hits[0][1])
        assert orig is not None and orig[3] == target


def test_digit_boundary_alignment_glued_text() -> None:
    msgs = [
        {"side": True, "text": "Цена 500"},
        {"side": False, "text": "За15 заберу или 2000заберу, не 500 а 50"},
    ]
    rep = build_dialog_repr(msgs, "Goods", include_prefix=False)
    for target in ("15", "2000", "50"):
        hits = find_gold_norm_intervals(rep, target)
        assert hits is not None and len(hits) == 1
        orig = extract_orig_span(rep, hits[0][0], hits[0][1])
        assert orig is not None and orig[3] == target


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1 млн 50", 1_050_000.0),
        ("2м 400", 2_400_000.0),
        ("1’850", 1_850.0),
        ("12,5к", 12_500.0),
        ("миллион сто", 1_100_000.0),
        ("700 тыс", 700_000.0),
    ],
)
def test_parse_price_value(text: str, expected: float) -> None:
    val, _, _ = parse_price_value(text)
    assert val == pytest.approx(expected)


def test_macro_f1_exact_stepik_formula() -> None:
    df = pd.DataFrame(
        {
            "chat_id": ["1", "2", "3", "4", "5", "6"],
            "vertical": ["Goods", "Goods", "Goods", "Transport", "Realty", "Services"],
            "target": ["100", "200", "NONE", "500", "NONE", "30"],
        }
    )
    preds = {"1": "100", "2": "250", "3": "NONE", "4": "500", "5": "NONE", "6": "NONE"}
    macro, per, stats = compute_macro_f1(df, preds)
    assert per["Goods"] == pytest.approx(0.5)
    assert stats["Goods"]["WRONG"] == 1
    assert per["Transport"] == pytest.approx(1.0)
    assert per["Realty"] == pytest.approx(0.0)
    assert per["Services"] == pytest.approx(0.0)
    assert macro == pytest.approx(0.375)


def test_calibration_and_simplex_weights_invariants() -> None:
    df = pd.DataFrame(
        {
            "chat_id": [str(i) for i in range(40)],
            "vertical": ["Goods"] * 40,
            "target": ["100"] * 20 + ["NONE"] * 20,
        }
    )
    preds_good = [{"p_none": 0.1, "cands": [{"s": "100", "p": 0.9, "lo": 2.2}]}] * 20 + [
        {"p_none": 0.9, "cands": [{"s": "100", "p": 0.1, "lo": -2.2}]}
    ] * 20
    preds_noisy = [{"p_none": 0.5, "cands": [{"s": "100", "p": 0.5, "lo": 0.1}]}] * 40

    idx = np.arange(len(df))
    a1, b1 = fit_dialog_temp_bias(build_single_model_pack(df, preds_good, idx), l2=1.0)
    a2, b2 = fit_dialog_temp_bias(build_single_model_pack(df, preds_noisy, idx), l2=1.0)
    cal = {"m1": apply_temp_bias(preds_good, a1, b1), "m2": apply_temp_bias(preds_noisy, a2, b2)}

    w = fit_convex_simplex_weights(df, cal, ["m1", "m2"], idx, np.array([0.5, 0.5]), l2_prior=0.05)
    assert np.isclose(w.sum(), 1.0)
    assert np.all(w >= 0.0)
    assert w[0] > w[1]


def test_submission_file_if_present() -> None:
    root = Path(__file__).resolve().parents[1]
    ans, te, va = root / "answer.csv", root / "data" / "test.csv", root / "data" / "val.csv"
    if not (ans.is_file() and te.is_file() and va.is_file()):
        pytest.skip("Dataset or answer.csv not present")
    report = verify_submission(ans, te, va)
    assert report["status"] == "PASSED"
    assert report["n_rows"] == 3349
    assert report["exact_in_any_rate"] == 1.0
