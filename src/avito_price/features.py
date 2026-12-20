"""Numerical price parser and seller-price extraction utilities."""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

NW = (
    r"(?:один|одну|одна|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|одиннадцать|двенадцать|"
    r"тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|"
    r"двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|"
    r"триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|полтора|пару|трехсот|двухсот|пятисот)"
)

WORD_VAL = {
    "миллион": 1e6,
    "милион": 1e6,
    "мильон": 1e6,
    "лям": 1e6,
    "лямчик": 1e6,
    "полмиллиона": 5e5,
    "полтинник": 50.0,
    "полтос": 50.0,
    "сотку": 100.0,
    "сотка": 100.0,
    "тысячу": 1000.0,
    "десятку": 10.0,
    "косарь": 1000.0,
}

NUMW = {
    "один": 1,
    "одну": 1,
    "одна": 1,
    "два": 2,
    "две": 2,
    "три": 3,
    "четыре": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
    "десять": 10,
    "одиннадцать": 11,
    "двенадцать": 12,
    "тринадцать": 13,
    "четырнадцать": 14,
    "пятнадцать": 15,
    "шестнадцать": 16,
    "семнадцать": 17,
    "восемнадцать": 18,
    "девятнадцать": 19,
    "двадцать": 20,
    "тридцать": 30,
    "сорок": 40,
    "пятьдесят": 50,
    "шестьдесят": 60,
    "семьдесят": 70,
    "восемьдесят": 80,
    "девяносто": 90,
    "сто": 100,
    "двести": 200,
    "триста": 300,
    "четыреста": 400,
    "пятьсот": 500,
    "шестьсот": 600,
    "семьсот": 700,
    "восемьсот": 800,
    "девятьсот": 900,
    "трехсот": 300,
    "двухсот": 200,
    "пятисот": 500,
    "полтора": 1.5,
    "пару": 2,
}

_RE_SELLER_NUM = re.compile(
    r"\d{1,3}(?:[ \u00a0.,]\d{3})+"
    r"|\d+(?:[.,]\d+)?(?:\s*(?:тыс\w*|тыщ\w*|к\b|млн\w*|лям\w*|м\b|т\.?р\.?|тр\b))?",
    re.I,
)


def parse_price_value(s: str) -> tuple[float, int, int]:
    """Parse approximate ruble value along with (has_unit_suffix, has_currency)."""
    low = s.lower().strip()
    has_cur = int(bool(re.search(r"(?:руб|₽|\$|€|рэ|\bр\.?$|\bтр\.?$|т\.?\s?р\.?$|дирхам|доллар)", low)))

    m_comp = re.match(r"^(\d+(?:[.,]\d+)?)\s*(?:млн\.?|мил\w*|миллион\w*|лям\w*|м)\s+(\d{1,3})\b", low)
    if m_comp:
        a = float(m_comp.group(1).replace(",", "."))
        b = float(m_comp.group(2))
        rem = b * 1e3 if b < 1000 else b
        return a * 1e6 + rem, 1, has_cur

    m_wcomp = re.match(r"^(?:миллион\w*|милион\w*|мильон\w*|лям\w*)\s+(\d{1,3})\b", low)
    if m_wcomp:
        return 1e6 + float(m_wcomp.group(1)) * 1e3, 1, has_cur

    norm_s = low.replace("’", " ").replace("'", " ").replace(":", " ").replace("\u00a0", " ")
    m = re.match(r"^(\d[\d .,]*)(.*)$", norm_s)
    if m:
        raw, rest = m.group(1).strip(), m.group(2).strip()
        if re.fullmatch(r"\d{1,3}(?:[ .,]\d{3})+", raw) or re.fullmatch(r"\d+[ ]000", raw):
            val = float(re.sub(r"[ .,]", "", raw))
        else:
            raw_c = re.sub(r"\.\s+(\d{3})", r"\1", raw).replace(",", ".").replace(" ", "").rstrip(".")
            try:
                val = float(raw_c)
            except ValueError:
                return np.nan, 0, has_cur
        mult = 1.0
        if re.match(r"^(?:мл|мил|лям|лур|мр\b|м\b|милли)", rest):
            mult = 1e6
        elif re.match(r"^(?:к|k|т\b|т\.|тыс|тыщ|тыч|тыр|тр|тысч|тиш|т\s?р|штук)", rest):
            mult = 1e3
        return val * mult, int(mult != 1.0), has_cur

    m_rev = re.match(r"^(?:тысяч\w*|тыс\.?|мил\w*|млн\.?)\s+(?:за\s+)?(\d+(?:[.,]\d+)?)", low)
    if m_rev:
        val = float(m_rev.group(1).replace(",", "."))
        mult = 1e6 if low.startswith(("мил", "млн")) else 1e3
        return val * mult, 1, has_cur

    toks = re.findall(r"[а-яё]+", low)
    base, mult, seen = 0.0, 1.0, False
    for t in toks:
        if t in NUMW:
            v = NUMW[t]
            if base >= 1e6:
                base += v * 1e3
            elif base in (1, 2, 3, 4, 5, 6, 7, 8, 9) and v >= 100:
                base = base * 1000 + v
            else:
                base += v
            seen = True
        elif t.startswith(("тысяч", "тыс", "тыщ")):
            mult = max(mult, 1e3)
        elif t.startswith(("миллион", "милион", "мильон", "млн", "лям")):
            if base == 0:
                base = 1e6
                seen = True
            else:
                mult = 1e6
        elif t in WORD_VAL:
            base += WORD_VAL[t]
            seen = True
    if seen or mult != 1.0:
        return (base or 1.0) * mult, int(mult != 1.0 or base >= 1e3), has_cur
    return np.nan, 0, has_cur


def extract_seller_values(msgs: list[dict[str, Any]]) -> list[float]:
    vals: list[float] = []
    for m in msgs:
        if not m["side"]:
            continue
        for hit in _RE_SELLER_NUM.finditer(m["text"]):
            v, _, _ = parse_price_value(hit.group(0))
            if not (isinstance(v, float) and math.isnan(v)) and v > 0:
                vals.append(v)
    return vals
