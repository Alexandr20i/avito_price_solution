"""Biaffine marginalized span-NLL encoder for buyer price extraction."""
from __future__ import annotations

import argparse
import json
import logging
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from avito_price.data import (
    VERTICAL_TO_ID,
    VERTICALS,
    build_dialog_repr,
    extract_orig_span,
    find_gold_norm_intervals,
    load_dataset,
    make_stratified_folds,
)
from avito_price.io import save_gz_json, seed_everything
from avito_price.metrics import compute_macro_f1, decide_from_cand_probs, tune_per_vertical_thresholds

logger = logging.getLogger(__name__)


def _trim_token_to_orig(
    dialog_repr: dict[str, Any],
    ns: int,
    ne: int,
) -> tuple[int, int, int]:
    n2o = dialog_repr["norm_to_orig"]
    text = dialog_repr["text"]
    s = max(0, ns)
    e = min(len(n2o), ne)
    while s < e and (n2o[s][0] < 0 or n2o[s][1] < 0 or text[s].isspace()):
        s += 1
    while e > s and (n2o[e - 1][0] < 0 or n2o[e - 1][1] < 0 or text[e - 1].isspace()):
        e -= 1
    if s >= e:
        return -1, -1, -1
    m_s, o_s, _ = n2o[s]
    m_e, _, o_e = n2o[e - 1]
    if m_s < 0 or m_s != m_e or o_s < 0 or o_e <= o_s:
        return -1, -1, -1
    return m_s, o_s, o_e


def encode_dataset(
    df: pd.DataFrame,
    tokenizer: Any,
    max_len: int,
    stride: int,
    max_span_len: int,
    with_labels: bool,
    skip_unfound: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    reps: list[dict[str, Any]] = []
    headers: list[str] = []
    bodies: list[str] = []
    gold_orig_sets: list[set[tuple[int, int, int]] | None] = []

    n_pos_dialogs = 0
    n_found_in_buyer = 0
    for r in df.itertuples(index=False):
        rep = build_dialog_repr(r.msgs, r.vertical, compress_media_spam=True, include_prefix=False)
        reps.append(rep)
        headers.append(rep["header"])
        bodies.append(rep["text"])
        if with_labels:
            if r.target == "NONE":
                gold_orig_sets.append(set())
            else:
                n_pos_dialogs += 1
                gs = find_gold_norm_intervals(rep, r.target)
                if gs is None:
                    gold_orig_sets.append(None)
                else:
                    n_found_in_buyer += 1
                    oset: set[tuple[int, int, int]] = set()
                    for ns, ne in gs:
                        res = extract_orig_span(rep, ns, ne)
                        if res is not None:
                            oset.add((res[0], res[1], res[2]))
                    gold_orig_sets.append(oset if oset else None)
        else:
            gold_orig_sets.append(set())

    enc = tokenizer(
        headers,
        bodies,
        truncation="only_second",
        max_length=max_len,
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=False,
    )
    model_keys = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in enc]

    feats: list[dict[str, Any]] = []
    exact_aligned_dialogs: set[int] = set()
    approx_aligned_dialogs: set[int] = set()
    vert_ids = [VERTICAL_TO_ID[v] for v in df["vertical"]]

    for wi in range(len(enc["input_ids"])):
        di = int(enc["overflow_to_sample_mapping"][wi])
        gset = gold_orig_sets[di]
        if with_labels and skip_unfound and gset is None:
            continue

        seq_ids = enc.sequence_ids(wi)
        offs = enc["offset_mapping"][wi]
        rep = reps[di]
        seq_len = len(offs)

        tok_msg = [-1] * seq_len
        tok_os = [-1] * seq_len
        tok_oe = [-1] * seq_len
        for j in range(seq_len):
            if seq_ids[j] != 1:
                continue
            ns, ne = offs[j]
            if ne <= ns:
                continue
            m_idx, os_, oe_ = _trim_token_to_orig(rep, ns, ne)
            tok_msg[j] = m_idx
            tok_os[j] = os_
            tok_oe[j] = oe_

        gold_pairs: list[tuple[int, int]] = []
        bio_labels = [-100] * seq_len
        for j in range(seq_len):
            if seq_ids[j] == 1 and tok_msg[j] >= 0:
                bio_labels[j] = 0

        if with_labels and gset:
            by_msg: dict[int, list[int]] = {}
            for j in range(seq_len):
                m_idx = tok_msg[j]
                if m_idx >= 0:
                    by_msg.setdefault(m_idx, []).append(j)

            for g_m, g_os, g_oe in gset:
                t_idxs = by_msg.get(g_m)
                if not t_idxs:
                    continue
                ov = [j for j in t_idxs if tok_os[j] < g_oe and tok_oe[j] > g_os]
                if not ov:
                    continue
                ts, te = ov[0], ov[-1]
                if te - ts >= max_span_len:
                    continue
                if tok_os[ts] == g_os and tok_oe[te] == g_oe:
                    exact_aligned_dialogs.add(di)
                    gold_pairs.append((ts, te))
                else:
                    cov_len = tok_oe[te] - tok_os[ts]
                    if cov_len > 0 and ((g_oe - g_os) / cov_len) >= 0.65:
                        approx_aligned_dialogs.add(di)
                        gold_pairs.append((ts, te))

            for ts, te in gold_pairs:
                bio_labels[ts] = 1
                for j in range(ts + 1, te + 1):
                    if bio_labels[j] == 0:
                        bio_labels[j] = 2

        f: dict[str, Any] = {k: enc[k][wi] for k in model_keys}
        f["di"] = di
        f["vert_id"] = vert_ids[di]
        f["tok_msg"] = tok_msg
        f["tok_os"] = tok_os
        f["tok_oe"] = tok_oe
        if with_labels:
            f["gold_pairs"] = gold_pairs
            f["bio_labels"] = bio_labels
        feats.append(f)

    align_stats = {
        "n_dialogs": len(df),
        "n_windows": len(feats),
        "n_pos_dialogs": n_pos_dialogs,
        "buyer_found_rate": round(n_found_in_buyer / max(1, n_pos_dialogs), 4) if with_labels else None,
        "exact_tok_aligned_rate": round(len(exact_aligned_dialogs) / max(1, n_pos_dialogs), 4) if with_labels else None,
        "total_tok_aligned_rate": round(
            len(exact_aligned_dialogs | approx_aligned_dialogs) / max(1, n_pos_dialogs), 4
        )
        if with_labels
        else None,
    }
    return feats, reps, align_stats


class WeightedLayerPooling(nn.Module):
    def __init__(self, num_last_layers: int = 4) -> None:
        super().__init__()
        self.num_last_layers = num_last_layers
        self.weights = nn.Parameter(torch.zeros(num_last_layers))

    def forward(self, hidden_states: tuple[torch.Tensor, ...]) -> torch.Tensor:
        stack = torch.stack(hidden_states[-self.num_last_layers :], dim=0)
        w = torch.softmax(self.weights, dim=0).view(-1, 1, 1, 1)
        return (stack * w).sum(dim=0)


class BiaffineSpanModel(nn.Module):
    def __init__(
        self,
        model_name: str,
        max_span_len: int = 16,
        proj_dim: int = 256,
        num_verticals: int = 4,
        vert_emb_dim: int = 32,
        num_pool_layers: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.max_span_len = max_span_len
        self.proj_dim = proj_dim
        self.config = AutoConfig.from_pretrained(model_name, output_hidden_states=True)
        self.encoder = AutoModel.from_pretrained(model_name, config=self.config)
        hidden = self.config.hidden_size

        self.pooler = WeightedLayerPooling(num_last_layers=min(num_pool_layers, self.config.num_hidden_layers))
        self.layer_norm = nn.LayerNorm(hidden)
        self.vert_emb = nn.Embedding(num_verticals, vert_emb_dim)
        self.dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(5)])

        self.start_proj = nn.Linear(hidden, proj_dim)
        self.end_proj = nn.Linear(hidden, proj_dim)
        self.start_lin = nn.Linear(proj_dim, 1)
        self.end_lin = nn.Linear(proj_dim, 1)
        self.width_emb = nn.Embedding(max_span_len, 1)
        self.vert_span_bias = nn.Linear(vert_emb_dim, 1)

        self.null_head = nn.Sequential(
            nn.Linear(hidden + vert_emb_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, 1),
        )
        self.has_price_head = nn.Sequential(
            nn.Linear(hidden + vert_emb_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, 1),
        )
        self.bio_head = nn.Linear(hidden, 3)

    def _head_forward(
        self,
        h: torch.Tensor,
        v_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = h.size(0)
        width = self.max_span_len

        hs = F.gelu(self.start_proj(h))
        he = F.gelu(self.end_proj(h))
        s_score = self.start_lin(hs)
        e_score = self.end_lin(he).squeeze(-1)

        he_pad = F.pad(he, (0, 0, 0, width - 1), value=0.0)
        he_win = he_pad.unfold(dimension=1, size=width, step=1).permute(0, 1, 3, 2)
        e_pad = F.pad(e_score, (0, width - 1), value=0.0)
        e_win = e_pad.unfold(dimension=1, size=width, step=1)

        biaff = torch.einsum("btd,btwd->btw", hs, he_win) / math.sqrt(self.proj_dim)
        width_b = self.width_emb.weight.view(1, 1, width)
        v_bias = self.vert_span_bias(v_emb).view(batch_size, 1, 1)
        span_logits = biaff + s_score + e_win + width_b + v_bias

        cls_cat = torch.cat([h[:, 0, :], v_emb], dim=-1)
        null_logit = self.null_head(cls_cat).squeeze(-1)
        has_price_logit = self.has_price_head(cls_cat).squeeze(-1)
        bio_logits = self.bio_head(h)
        return span_logits, null_logit, has_price_logit, bio_logits

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        vert_ids: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        enc_kw: dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            enc_kw["token_type_ids"] = token_type_ids
        out = self.encoder(**enc_kw)
        h = self.layer_norm(self.pooler(out.hidden_states))
        v_emb = self.vert_emb(vert_ids)

        if self.training:
            sl_sum = nl_sum = hp_sum = bio_sum = None
            for dp in self.dropouts:
                sl, nl, hp, bio = self._head_forward(dp(h), v_emb)
                sl_sum = sl if sl_sum is None else sl_sum + sl
                nl_sum = nl if nl_sum is None else nl_sum + nl
                hp_sum = hp if hp_sum is None else hp_sum + hp
                bio_sum = bio if bio_sum is None else bio_sum + bio
            inv = 1.0 / len(self.dropouts)
            span_logits = sl_sum * inv
            null_logit = nl_sum * inv
            has_price_logit = hp_sum * inv
            bio_logits = bio_sum * inv
        else:
            span_logits, null_logit, has_price_logit, bio_logits = self._head_forward(h, v_emb)

        return {
            "span_logits": span_logits,
            "null_logit": null_logit,
            "has_price_logit": has_price_logit,
            "bio_logits": bio_logits,
        }


def build_valid_span_mask(tok_msg: list[int], max_len_t: int, max_span_len: int) -> np.ndarray:
    mask = np.zeros((max_len_t, max_span_len), dtype=np.bool_)
    seq_len = len(tok_msg)
    for s in range(seq_len):
        ms = tok_msg[s]
        if ms < 0:
            continue
        for w in range(min(max_span_len, seq_len - s)):
            me = tok_msg[s + w]
            if me == ms:
                mask[s, w] = True
            elif me >= 0 and me != ms:
                break
    return mask


def collate_batch(
    batch: list[dict[str, Any]],
    pad_token_id: int,
    max_span_len: int,
    with_labels: bool,
) -> dict[str, torch.Tensor]:
    max_t = max(len(f["input_ids"]) for f in batch)
    batch_size = len(batch)

    input_ids = torch.full((batch_size, max_t), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_t), dtype=torch.long)
    has_tti = "token_type_ids" in batch[0]
    token_type_ids = torch.zeros((batch_size, max_t), dtype=torch.long) if has_tti else None
    vert_ids = torch.tensor([f["vert_id"] for f in batch], dtype=torch.long)
    valid_mask = np.zeros((batch_size, max_t, max_span_len), dtype=np.bool_)

    for i, f in enumerate(batch):
        n = len(f["input_ids"])
        input_ids[i, :n] = torch.tensor(f["input_ids"], dtype=torch.long)
        attention_mask[i, :n] = torch.tensor(f["attention_mask"], dtype=torch.long)
        if has_tti and token_type_ids is not None:
            token_type_ids[i, :n] = torch.tensor(f["token_type_ids"], dtype=torch.long)
        valid_mask[i] = build_valid_span_mask(f["tok_msg"], max_t, max_span_len)

    out: dict[str, torch.Tensor] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "vert_ids": vert_ids,
        "valid_mask": torch.from_numpy(valid_mask),
    }
    if token_type_ids is not None:
        out["token_type_ids"] = token_type_ids

    if with_labels:
        gold_mask = np.zeros((batch_size, max_t, max_span_len), dtype=np.bool_)
        has_price = np.zeros(batch_size, dtype=np.float32)
        bio_labels = torch.full((batch_size, max_t), -100, dtype=torch.long)
        for i, f in enumerate(batch):
            n = len(f["bio_labels"])
            bio_labels[i, :n] = torch.tensor(f["bio_labels"], dtype=torch.long)
            any_valid = False
            for ts, te in f["gold_pairs"]:
                w = te - ts
                if 0 <= w < max_span_len and valid_mask[i, ts, w]:
                    gold_mask[i, ts, w] = True
                    any_valid = True
            if any_valid:
                has_price[i] = 1.0
        out["gold_mask"] = torch.from_numpy(gold_mask)
        out["has_price"] = torch.from_numpy(has_price)
        out["bio_labels"] = bio_labels

    return out


def compute_multitask_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    vert_weights: torch.Tensor,
    aux_hp_weight: float = 0.25,
    aux_bio_weight: float = 0.20,
) -> torch.Tensor:
    span_logits = outputs["span_logits"].float()
    null_logit = outputs["null_logit"].float()
    hp_logit = outputs["has_price_logit"].float()
    bio_logits = outputs["bio_logits"].float()

    valid_mask = batch["valid_mask"]
    gold_mask = batch["gold_mask"]
    has_price = batch["has_price"]
    bio_labels = batch["bio_labels"]
    vert_ids = batch["vert_ids"]

    batch_size = span_logits.size(0)
    neg_inf = -1e9
    masked_spans = span_logits.masked_fill(~valid_mask, neg_inf).view(batch_size, -1)
    all_logits = torch.cat([null_logit.unsqueeze(1), masked_spans], dim=1)
    log_denom = torch.logsumexp(all_logits, dim=1)

    masked_gold = span_logits.view(batch_size, -1).masked_fill(~gold_mask.view(batch_size, -1), neg_inf)
    log_num = torch.where(has_price > 0.5, torch.logsumexp(masked_gold, dim=1), null_logit)

    span_nll = -(log_num - log_denom)
    hp_loss = F.binary_cross_entropy_with_logits(hp_logit, has_price, reduction="none")

    sample_w = vert_weights[vert_ids]
    loss_main = ((span_nll + aux_hp_weight * hp_loss) * sample_w).sum() / sample_w.sum().clamp_min(1e-6)

    if (bio_labels != -100).any():
        bio_ce = F.cross_entropy(
            bio_logits.view(-1, 3),
            bio_labels.view(-1),
            weight=torch.tensor([1.0, 2.5, 2.5], device=bio_logits.device),
            ignore_index=-100,
        )
    else:
        bio_ce = span_logits.new_tensor(0.0)

    return loss_main + aux_bio_weight * bio_ce


def length_buckets(feats: list[dict[str, Any]], bs: int, shuffle: bool) -> list[list[int]]:
    idx = list(range(len(feats)))
    if shuffle:
        random.shuffle(idx)
    chunk = bs * 64
    batches: list[list[int]] = []
    for i in range(0, len(idx), chunk):
        part = sorted(idx[i : i + chunk], key=lambda j: len(feats[j]["input_ids"]))
        batches.extend(part[k : k + bs] for k in range(0, len(part), bs))
    if shuffle:
        random.shuffle(batches)
    return batches


def get_optimizer_grouped_parameters(
    model: BiaffineSpanModel,
    lr: float,
    head_lr_mult: float,
    llrd: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "layer_norm.weight", "layer_norm.bias")
    groups: dict[tuple[float, float], list[nn.Parameter]] = {}
    num_layers = model.config.num_hidden_layers

    def _layer_lr(name: str) -> float:
        if not name.startswith("encoder."):
            return lr * head_lr_mult
        if "embeddings" in name:
            return lr * (llrd ** (num_layers + 1))
        for token in (".layer.", ".layers."):
            if token in name:
                lid_str = name.split(token, 1)[1].split(".", 1)[0]
                if lid_str.isdigit():
                    return lr * (llrd ** (num_layers - int(lid_str)))
        return lr

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        p_lr = _layer_lr(name)
        p_wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay
        groups.setdefault((p_lr, p_wd), []).append(param)

    return [{"params": ps, "lr": p_lr, "weight_decay": p_wd} for (p_lr, p_wd), ps in groups.items()]


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.998) -> None:
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items() if v.is_floating_point()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)

    def apply_to(self, model: nn.Module) -> dict[str, torch.Tensor]:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items() if k in self.shadow}
        model.load_state_dict(self.shadow, strict=False)
        return backup

    def restore(self, model: nn.Module, backup: dict[str, torch.Tensor]) -> None:
        model.load_state_dict(backup, strict=False)


@torch.no_grad()
def predict_dialogs(
    model: BiaffineSpanModel,
    feats: list[dict[str, Any]],
    reps: list[dict[str, Any]],
    pad_token_id: int,
    max_span_len: int,
    device: torch.device,
    use_bf16: bool,
    bs: int = 32,
    top_k_occ: int = 24,
    top_k_str: int = 8,
) -> list[dict[str, Any]]:
    """Aggregate deduplicated window log-odds into exact dialog-level span probabilities."""
    model.eval()
    n_dialogs = len(reps)
    occ_best: list[dict[tuple[int, int, int], tuple[int, float]]] = [{} for _ in range(n_dialogs)]
    hp_probs_acc: list[list[float]] = [[] for _ in range(n_dialogs)]

    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_amp = device.type == "cuda"

    for b_idx in length_buckets(feats, bs=bs, shuffle=False):
        raw_batch = [feats[j] for j in b_idx]
        batch = collate_batch(raw_batch, pad_token_id=pad_token_id, max_span_len=max_span_len, with_labels=False)
        inp = {
            "input_ids": batch["input_ids"].to(device, non_blocking=True),
            "attention_mask": batch["attention_mask"].to(device, non_blocking=True),
            "vert_ids": batch["vert_ids"].to(device, non_blocking=True),
        }
        if "token_type_ids" in batch:
            inp["token_type_ids"] = batch["token_type_ids"].to(device, non_blocking=True)

        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            out = model(**inp)

        span_logits = out["span_logits"].float()
        null_logit = out["null_logit"].float()
        hp_prob = torch.sigmoid(out["has_price_logit"].float()).cpu().numpy()
        valid_mask = batch["valid_mask"].to(device)

        odds = (span_logits - null_logit.view(-1, 1, 1)).masked_fill(~valid_mask, -1e9)
        batch_size, _, width = odds.shape
        flat_odds = odds.view(batch_size, -1)
        k_take = min(top_k_occ, flat_odds.size(1))
        top_vals, top_idxs = torch.topk(flat_odds, k=k_take, dim=1)
        top_vals_np = top_vals.cpu().numpy()
        top_idxs_np = top_idxs.cpu().numpy()

        for bi, f in enumerate(raw_batch):
            di = f["di"]
            hp_probs_acc[di].append(float(hp_prob[bi]))
            tok_msg = f["tok_msg"]
            tok_os = f["tok_os"]
            tok_oe = f["tok_oe"]
            n_tok = len(tok_msg)
            d_occ = occ_best[di]

            for r in range(k_take):
                val = float(top_vals_np[bi, r])
                if val < -18.0:
                    break
                flat_i = int(top_idxs_np[bi, r])
                s = flat_i // width
                e = s + (flat_i % width)
                if e >= n_tok:
                    continue
                m_idx = tok_msg[s]
                if m_idx < 0 or tok_msg[e] != m_idx:
                    continue
                os_, oe_ = tok_os[s], tok_oe[e]
                if os_ < 0 or oe_ <= os_:
                    continue
                center_margin = min(s, n_tok - 1 - e)
                key = (m_idx, os_, oe_)
                prev = d_occ.get(key)
                if prev is None or center_margin > prev[0]:
                    d_occ[key] = (center_margin, val)

    results: list[dict[str, Any]] = []
    for di in range(n_dialogs):
        raw_msgs = reps[di]["msg_raw_texts"]
        d_occ = occ_best[di]
        hp_max = max(hp_probs_acc[di]) if hp_probs_acc[di] else 0.0

        occ_items: list[tuple[str, float, tuple[int, int, int]]] = []
        for (m_idx, os_, oe_), (_, lo) in d_occ.items():
            sub = raw_msgs[m_idx][os_:oe_].strip()
            if sub:
                occ_items.append((sub, lo, (m_idx, os_, oe_)))

        if not occ_items:
            results.append({"p_none": 1.0, "hp_max": round(hp_max, 5), "cands": []})
            continue

        logits_arr = np.array([0.0] + [x[1] for x in occ_items], dtype=np.float64)
        exps = np.exp(logits_arr - logits_arr.max())
        probs = exps / exps.sum()
        p_none = float(probs[0])

        str_prob: dict[str, float] = {}
        str_max_lo: dict[str, float] = {}
        str_best_pos: dict[str, tuple[int, int, int]] = {}
        for idx, (sub, lo, pos) in enumerate(occ_items):
            p = float(probs[idx + 1])
            str_prob[sub] = str_prob.get(sub, 0.0) + p
            if sub not in str_max_lo or lo > str_max_lo[sub]:
                str_max_lo[sub] = lo
                str_best_pos[sub] = pos

        sorted_cands = sorted(str_prob.items(), key=lambda kv: kv[1], reverse=True)[:top_k_str]
        cands_out = [
            {"s": s, "p": round(p, 6), "lo": round(str_max_lo[s], 4), "pos": list(str_best_pos[s])}
            for s, p in sorted_cands
        ]
        results.append({"p_none": round(p_none, 6), "hp_max": round(hp_max, 5), "cands": cands_out})

    return results


def train_one_split(
    args: argparse.Namespace,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame,
    tokenizer: Any,
    device: torch.device,
    use_bf16: bool,
    split_name: str,
) -> dict[str, Any]:
    t_start = time.time()
    ftr, _, tr_stats = encode_dataset(tr_df, tokenizer, args.max_len, args.stride, args.max_span_len, True, True)
    fva, rva, va_stats = encode_dataset(va_df, tokenizer, args.max_len, args.stride, args.max_span_len, True, False)
    fte, rte, _ = encode_dataset(te_df, tokenizer, args.max_len, args.stride, args.max_span_len, False, False)
    logger.info("[%s] train=%s val=%s", split_name, tr_stats, va_stats)

    model = BiaffineSpanModel(
        model_name=args.model_name,
        max_span_len=args.max_span_len,
        proj_dim=args.proj_dim,
        dropout=args.dropout,
    ).to(device)
    if args.grad_ckpt and hasattr(model.encoder, "gradient_checkpointing_enable"):
        try:
            model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.encoder.gradient_checkpointing_enable()

    param_groups = get_optimizer_grouped_parameters(
        model, lr=args.lr, head_lr_mult=args.head_lr_mult, llrd=args.llrd, weight_decay=args.weight_decay
    )
    optimizer = torch.optim.AdamW(param_groups, eps=1e-6)
    steps_per_epoch = math.ceil(math.ceil(len(ftr) / args.batch_size) / args.grad_accum)
    total_steps = args.epochs * steps_per_epoch
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(args.warmup_ratio * total_steps), total_steps)

    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))
    vert_weights = torch.tensor([1.0, 1.0, args.realty_weight, args.services_weight], dtype=torch.float32, device=device)
    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None

    best_sel = -1.0
    best_val_preds: list[dict[str, Any]] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    best_info: dict[str, Any] = {}
    fixed_thr = {v: 0.45 for v in VERTICALS}

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        batches = length_buckets(ftr, bs=args.batch_size, shuffle=True)
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        n_batches = len(batches)

        for step_i, b_idx in enumerate(batches, 1):
            batch = collate_batch([ftr[j] for j in b_idx], tokenizer.pad_token_id, args.max_span_len, with_labels=True)
            batch_gpu = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            inp = {
                "input_ids": batch_gpu["input_ids"],
                "attention_mask": batch_gpu["attention_mask"],
                "vert_ids": batch_gpu["vert_ids"],
            }
            if "token_type_ids" in batch_gpu:
                inp["token_type_ids"] = batch_gpu["token_type_ids"]

            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(**inp)
            loss = compute_multitask_loss(
                out,
                batch_gpu,
                vert_weights=vert_weights,
                aux_hp_weight=args.aux_hp_weight,
                aux_bio_weight=args.aux_bio_weight,
            )
            loss_scaled = loss / args.grad_accum
            if scaler.is_enabled():
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()
            loss_sum += float(loss.item())

            if step_i % args.grad_accum == 0 or step_i == n_batches:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(model)

            if step_i % 300 == 0 or step_i == n_batches:
                logger.info(
                    "[%s] ep=%d step=%d/%d loss=%.4f lr=%.2e (%.0fs)",
                    split_name,
                    ep,
                    step_i,
                    n_batches,
                    loss_sum / step_i,
                    scheduler.get_last_lr()[0],
                    time.time() - ep_t0,
                )

        raw_preds = predict_dialogs(
            model, fva, rva, tokenizer.pad_token_id, args.max_span_len, device, use_bf16, bs=args.eval_batch_size
        )
        raw_cands = [{c["s"]: c["p"] for c in p["cands"]} for p in raw_preds]
        raw_fixed, _, _ = compute_macro_f1(va_df, decide_from_cand_probs(va_df, raw_cands, fixed_thr))
        raw_tuned, raw_per, raw_thr = tune_per_vertical_thresholds(va_df, raw_cands)

        chosen_preds, chosen_macro, chosen_fixed, chosen_per, chosen_thr, chosen_kind = (
            raw_preds,
            raw_tuned,
            raw_fixed,
            raw_per,
            raw_thr,
            "raw",
        )

        if ema is not None and ep >= 2:
            backup = ema.apply_to(model)
            ema_preds = predict_dialogs(
                model, fva, rva, tokenizer.pad_token_id, args.max_span_len, device, use_bf16, bs=args.eval_batch_size
            )
            ema_cands = [{c["s"]: c["p"] for c in p["cands"]} for p in ema_preds]
            ema_fixed, _, _ = compute_macro_f1(va_df, decide_from_cand_probs(va_df, ema_cands, fixed_thr))
            ema_tuned, ema_per, ema_thr = tune_per_vertical_thresholds(va_df, ema_cands)
            if ema_tuned > chosen_macro:
                chosen_preds, chosen_macro, chosen_fixed, chosen_per, chosen_thr, chosen_kind = (
                    ema_preds,
                    ema_tuned,
                    ema_fixed,
                    ema_per,
                    ema_thr,
                    "ema",
                )
            ema.restore(model, backup)

        logger.info(
            "[%s] ep=%d kind=%s fix45=%.4f tuned=%.4f per_vert=%s",
            split_name,
            ep,
            chosen_kind,
            chosen_fixed,
            chosen_macro,
            {v: round(chosen_per[v], 4) for v in VERTICALS},
        )

        sel_score = 0.5 * chosen_fixed + 0.5 * chosen_macro
        if sel_score > best_sel:
            best_sel = sel_score
            best_val_preds = chosen_preds
            state_src = ema.shadow if (chosen_kind == "ema" and ema is not None) else model.state_dict()
            best_state = {k: v.detach().cpu().clone() for k, v in state_src.items()}
            best_info = {
                "epoch": ep,
                "kind": chosen_kind,
                "val_macro_f1_fixed045": round(chosen_fixed, 5),
                "val_macro_f1_tuned": round(chosen_macro, 5),
                "per_vertical_tuned": {k: round(v, 5) for k, v in chosen_per.items()},
                "thresholds": {k: round(v, 4) for k, v in chosen_thr.items()},
                "selection_score": round(sel_score, 5),
            }

    assert best_state is not None and best_val_preds is not None
    model.load_state_dict(best_state, strict=False)
    test_preds = predict_dialogs(
        model, fte, rte, tokenizer.pad_token_id, args.max_span_len, device, use_bf16, bs=args.eval_batch_size
    )
    best_info["elapsed_sec"] = round(time.time() - t_start, 1)
    best_info["train_stats"] = tr_stats
    best_info["val_stats"] = va_stats

    del model, optimizer, scheduler, best_state
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "info": best_info,
        "val_chat_ids": va_df["chat_id"].tolist(),
        "val_preds": best_val_preds,
        "test_chat_ids": te_df["chat_id"].tolist(),
        "test_preds": test_preds,
    }


def merge_fold_test_preds(fold_test_preds: list[list[dict[str, Any]]], top_k_str: int = 10) -> list[dict[str, Any]]:
    n_folds = len(fold_test_preds)
    n_test = len(fold_test_preds[0])
    merged: list[dict[str, Any]] = []
    for i in range(n_test):
        p_none_avg = sum(fp[i]["p_none"] for fp in fold_test_preds) / n_folds
        hp_avg = sum(fp[i]["hp_max"] for fp in fold_test_preds) / n_folds
        str_p: dict[str, float] = {}
        str_lo: dict[str, float] = {}
        str_pos: dict[str, list[int]] = {}
        for fp in fold_test_preds:
            for c in fp[i]["cands"]:
                s = c["s"]
                str_p[s] = str_p.get(s, 0.0) + c["p"] / n_folds
                if s not in str_lo or c["lo"] > str_lo[s]:
                    str_lo[s] = c["lo"]
                    str_pos[s] = c["pos"]
        top_c = sorted(str_p.items(), key=lambda kv: kv[1], reverse=True)[:top_k_str]
        merged.append(
            {
                "p_none": round(p_none_avg, 6),
                "hp_max": round(hp_avg, 5),
                "cands": [{"s": s, "p": round(p, 6), "lo": round(str_lo[s], 4), "pos": str_pos[s]} for s, p in top_c],
            }
        )
    return merged


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Train Biaffine marginalized span encoder")
    ap.add_argument("--model-name", "--model_name", dest="model_name", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mode", choices=["holdout", "cv5_full"], default="holdout")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--data-dir", "--data_dir", dest="data_dir", default="data")
    ap.add_argument("--out-dir", "--out_dir", dest="out_dir", default="runs")
    ap.add_argument("--max-len", "--max_len", dest="max_len", type=int, default=512)
    ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--max-span-len", "--max_span_len", dest="max_span_len", type=int, default=16)
    ap.add_argument("--proj-dim", "--proj_dim", dest="proj_dim", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=16)
    ap.add_argument("--eval-batch-size", "--eval_batch_size", dest="eval_batch_size", type=int, default=32)
    ap.add_argument("--grad-accum", "--grad_accum", dest="grad_accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head-lr-mult", "--head_lr_mult", dest="head_lr_mult", type=float, default=5.0)
    ap.add_argument("--llrd", type=float, default=0.95)
    ap.add_argument("--weight-decay", "--weight_decay", dest="weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", "--warmup_ratio", dest="warmup_ratio", type=float, default=0.10)
    ap.add_argument("--services-weight", "--services_weight", dest="services_weight", type=float, default=1.35)
    ap.add_argument("--realty-weight", "--realty_weight", dest="realty_weight", type=float, default=1.15)
    ap.add_argument("--aux-hp-weight", "--aux_hp_weight", dest="aux_hp_weight", type=float, default=0.25)
    ap.add_argument("--aux-bio-weight", "--aux_bio_weight", dest="aux_bio_weight", type=float, default=0.20)
    ap.add_argument("--ema-decay", "--ema_decay", dest="ema_decay", type=float, default=0.998)
    ap.add_argument("--grad-ckpt", "--grad_ckpt", dest="grad_ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    logger.info("train_span tag=%s model=%s device=%s bf16=%s", args.tag, args.model_name, gpu_name, use_bf16)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError(f"Fast tokenizer required for {args.model_name}")

    data_dir = Path(args.data_dir)
    tr_df = load_dataset(data_dir / "train.csv", drop_conflicting_dups=True)
    va_df = load_dataset(data_dir / "val.csv")
    te_df = load_dataset(data_dir / "test.csv")

    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "holdout":
        res = train_one_split(args, tr_df, va_df, te_df, tokenizer, device, use_bf16, split_name="holdout")
        save_gz_json(out_dir / "val_preds.json.gz", {"chat_id": res["val_chat_ids"], "preds": res["val_preds"]})
        save_gz_json(out_dir / "test_preds.json.gz", {"chat_id": res["test_chat_ids"], "preds": res["test_preds"]})
        summary = {
            "tag": args.tag,
            "model_name": args.model_name,
            "mode": args.mode,
            "gpu": gpu_name,
            "args": vars(args),
            "holdout": res["info"],
        }
        (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return

    full_df = make_stratified_folds(tr_df, va_df, n_splits=5, seed=42)
    req_folds = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    oof_map: dict[str, dict[str, Any]] = {}
    fold_infos: dict[str, Any] = {}
    fold_test_preds: list[list[dict[str, Any]]] = []

    for fi in req_folds:
        seed_everything(args.seed + fi * 101)
        f_tr = full_df[full_df["fold"] != fi].reset_index(drop=True)
        f_va = full_df[full_df["fold"] == fi].reset_index(drop=True)
        res = train_one_split(args, f_tr, f_va, te_df, tokenizer, device, use_bf16, split_name=f"fold{fi}")
        fold_infos[f"fold{fi}"] = res["info"]
        for cid, pr in zip(res["val_chat_ids"], res["val_preds"]):
            oof_map[cid] = pr
        fold_test_preds.append(res["test_preds"])
        save_gz_json(out_dir / f"fold{fi}_oof.json.gz", {"chat_id": res["val_chat_ids"], "preds": res["val_preds"]})
        save_gz_json(out_dir / f"fold{fi}_test.json.gz", {"chat_id": res["test_chat_ids"], "preds": res["test_preds"]})

    summary = {
        "tag": args.tag,
        "model_name": args.model_name,
        "mode": args.mode,
        "folds": req_folds,
        "gpu": gpu_name,
        "args": vars(args),
        "fold_infos": fold_infos,
    }
    if len(req_folds) == 5:
        oof_ordered = [oof_map[cid] for cid in full_df["chat_id"]]
        save_gz_json(out_dir / "oof_preds.json.gz", {"chat_id": full_df["chat_id"].tolist(), "preds": oof_ordered})
        save_gz_json(
            out_dir / "test_preds.json.gz",
            {"chat_id": te_df["chat_id"].tolist(), "preds": merge_fold_test_preds(fold_test_preds)},
        )
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
