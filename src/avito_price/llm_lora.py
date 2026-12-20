"""LoRA fine-tuning and exact candidate log-likelihood reranking for causal LLMs."""
from __future__ import annotations

import argparse
import gzip
import json
import logging
import math
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

from avito_price.data import VERTICAL_RU, VERTICAL_TO_ID, VERTICALS, build_dialog_repr, load_dataset, make_stratified_folds
from avito_price.io import save_gz_json, seed_everything
from avito_price.metrics import compute_macro_f1, decide_from_cand_probs, tune_per_vertical_thresholds

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "Извлеки максимальную цену, которую покупатель предложил или назвал как бюджет/приемлемую сумму в чате Авито. "
    "Только от ПОКУПАТЕЛЯ; из нескольких подходящих цен - максимальную; из диапазона - верхнюю границу. "
    "Игнорируй скидку, доставку, доплату при обмене, ремонт, размеры/год/модель/номер, отказ покупателя, опечатку после поправки, цену только продавца. "
    "Верни ТОЧНУЮ подстроку цены как в сообщении (без «за»/«до»/«максимум», пробелов по краям и «?») или NONE."
)


def format_dialog_for_llm(msgs: list[dict[str, Any]], vertical: str, max_chars: int = 2600) -> str:
    rep = build_dialog_repr(msgs, vertical, compress_media_spam=True, include_prefix=False)
    body = rep["text"].strip()
    if len(body) > max_chars:
        head = body[:650]
        tail = body[-(max_chars - 680) :]
        body = f"{head}\n...[пропущено]...\n{tail}"
    v_ru = VERTICAL_RU.get(vertical, vertical)
    return f"Категория: {v_ru} ({vertical})\nДиалог:\n{body}\n\nМаксимальная цена покупателя (точная подстрока или NONE):"


def build_prompt_ids(tokenizer: Any, user_text: str) -> list[int]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer.encode(text, add_special_tokens=False)


def prepare_train_examples(
    df: pd.DataFrame,
    tokenizer: Any,
    max_seq_len: int,
    max_chars: int,
) -> list[dict[str, Any]]:
    eos_id = tokenizer.eos_token_id
    examples: list[dict[str, Any]] = []
    for r in df.itertuples(index=False):
        user_text = format_dialog_for_llm(r.msgs, r.vertical, max_chars=max_chars)
        prompt_ids = build_prompt_ids(tokenizer, user_text)
        ans_ids = tokenizer.encode(r.target, add_special_tokens=False) + [eos_id]
        if len(prompt_ids) + len(ans_ids) > max_seq_len:
            keep = max_seq_len - len(ans_ids)
            head_k = min(220, keep // 3)
            prompt_ids = prompt_ids[:head_k] + prompt_ids[-(keep - head_k) :]
        examples.append(
            {
                "input_ids": prompt_ids + ans_ids,
                "labels": [-100] * len(prompt_ids) + ans_ids,
                "vert_id": VERTICAL_TO_ID[r.vertical],
            }
        )
    return examples


def collate_train(batch: list[dict[str, Any]], pad_id: int) -> dict[str, torch.Tensor]:
    max_t = ((max(len(x["input_ids"]) for x in batch) + 7) // 8) * 8
    batch_size = len(batch)
    input_ids = torch.full((batch_size, max_t), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_t), dtype=torch.long)
    labels = torch.full((batch_size, max_t), -100, dtype=torch.long)
    vert_ids = torch.tensor([x["vert_id"] for x in batch], dtype=torch.long)
    for i, x in enumerate(batch):
        n = len(x["input_ids"])
        input_ids[i, :n] = torch.tensor(x["input_ids"], dtype=torch.long)
        attention_mask[i, :n] = 1
        labels[i, :n] = torch.tensor(x["labels"], dtype=torch.long)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "vert_ids": vert_ids,
    }


def length_buckets(items: list[dict[str, Any]], bs: int, shuffle: bool, key: str = "input_ids") -> list[list[int]]:
    idx = list(range(len(items)))
    if shuffle:
        random.shuffle(idx)
    chunk = bs * 64
    batches: list[list[int]] = []
    for i in range(0, len(idx), chunk):
        part = sorted(idx[i : i + chunk], key=lambda j: len(items[j][key]))
        batches.extend(part[k : k + bs] for k in range(0, len(part), bs))
    if shuffle:
        random.shuffle(batches)
    return batches


@torch.no_grad()
def score_candidate_strings_batched(
    model: Any,
    tokenizer: Any,
    prompt_ids_list: list[list[int]],
    cand_lists: list[list[str]],
    device: torch.device,
    use_bf16: bool,
    bs: int = 32,
) -> list[dict[str, float]]:
    """Compute exact log P(candidate + EOS | prompt) using answer-only lm_head projection."""
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    flat_items: list[tuple[int, str, list[int], int]] = []
    for di, (pids, cands) in enumerate(zip(prompt_ids_list, cand_lists)):
        seen: set[str] = set()
        for c in cands:
            if c in seen:
                continue
            seen.add(c)
            c_ids = tokenizer.encode(c, add_special_tokens=False) + [eos_id]
            flat_items.append((di, c, pids + c_ids, len(pids)))

    order = sorted(range(len(flat_items)), key=lambda i: len(flat_items[i][2]))
    out_logps: list[dict[str, float]] = [{} for _ in range(len(prompt_ids_list))]

    for start in range(0, len(order), bs):
        sub_idx = order[start : start + bs]
        max_t = max(len(flat_items[i][2]) for i in sub_idx)
        inp = torch.full((len(sub_idx), max_t), pad_id, dtype=torch.long)
        mask = torch.zeros((len(sub_idx), max_t), dtype=torch.long)
        for bi, fi in enumerate(sub_idx):
            seq = flat_items[fi][2]
            inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[bi, : len(seq)] = 1

        inp = inp.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        inner = model.base_model.model if hasattr(model, "base_model") else model
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            h = inner.model(input_ids=inp, attention_mask=mask, use_cache=False).last_hidden_state

        for bi, fi in enumerate(sub_idx):
            di, c_str, seq, p_len = flat_items[fi]
            h_ans = h[bi, p_len - 1 : len(seq) - 1, :]
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                pred_logits = inner.lm_head(h_ans).float()
            target_toks = inp[bi, p_len : len(seq)]
            tok_lp = F.log_softmax(pred_logits, dim=-1).gather(1, target_toks.unsqueeze(1)).squeeze(1)
            out_logps[di][c_str] = float(tok_lp.sum().item())

    return out_logps


@torch.no_grad()
def generate_and_score(
    model: Any,
    tokenizer: Any,
    df: pd.DataFrame,
    device: torch.device,
    use_bf16: bool,
    max_seq_len: int,
    max_chars: int,
    gen_bs: int = 32,
    score_bs: int = 32,
    extra_cands_map: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    model.eval()
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    prompt_ids_list: list[list[int]] = []
    for r in df.itertuples(index=False):
        user_text = format_dialog_for_llm(r.msgs, r.vertical, max_chars=max_chars)
        pids = build_prompt_ids(tokenizer, user_text)
        if len(pids) > max_seq_len - 24:
            keep = max_seq_len - 24
            head_k = min(220, keep // 3)
            pids = pids[:head_k] + pids[-(keep - head_k) :]
        prompt_ids_list.append(pids)

    n = len(prompt_ids_list)
    order = sorted(range(n), key=lambda i: len(prompt_ids_list[i]))
    gen_texts = [""] * n

    for start in range(0, n, gen_bs):
        sub_idx = order[start : start + gen_bs]
        max_t = max(len(prompt_ids_list[i]) for i in sub_idx)
        inp = torch.full((len(sub_idx), max_t), pad_id, dtype=torch.long)
        mask = torch.zeros((len(sub_idx), max_t), dtype=torch.long)
        for bi, di in enumerate(sub_idx):
            seq = prompt_ids_list[di]
            inp[bi, max_t - len(seq) :] = torch.tensor(seq, dtype=torch.long)
            mask[bi, max_t - len(seq) :] = 1

        inp = inp.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            gen_out = model.generate(
                input_ids=inp,
                attention_mask=mask,
                max_new_tokens=20,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                use_cache=True,
            )
        new_toks = gen_out[:, max_t:].cpu().tolist()
        for bi, di in enumerate(sub_idx):
            txt = tokenizer.decode(new_toks[bi], skip_special_tokens=True).strip()
            if "\n" in txt:
                txt = txt.split("\n", 1)[0].strip()
            gen_texts[di] = txt if txt else "NONE"

    cand_lists: list[list[str]] = []
    for di, cid in enumerate(df["chat_id"]):
        cands = ["NONE"]
        if gen_texts[di] and gen_texts[di] != "NONE":
            cands.append(gen_texts[di])
        if extra_cands_map and cid in extra_cands_map:
            for ec in extra_cands_map[cid]:
                if ec and ec not in cands:
                    cands.append(ec)
        cand_lists.append(cands)

    logp_dicts = score_candidate_strings_batched(
        model, tokenizer, prompt_ids_list, cand_lists, device, use_bf16, bs=score_bs
    )

    results: list[dict[str, Any]] = []
    for di in range(n):
        lps = logp_dicts[di]
        lp_none = lps.get("NONE", -50.0)
        keys = list(lps.keys())
        vals = np.array([lps[k] for k in keys], dtype=np.float64)
        exps = np.exp(vals - vals.max())
        probs = exps / exps.sum()
        prob_map = {k: float(probs[idx]) for idx, k in enumerate(keys)}
        p_none = prob_map.get("NONE", 1.0)

        cands_out = [
            {"s": k, "p": round(p, 6), "lo": round(lps[k] - lp_none, 4), "logp": round(lps[k], 4)}
            for k, p in sorted(prob_map.items(), key=lambda kv: kv[1], reverse=True)
            if k != "NONE"
        ]
        results.append(
            {
                "gen": gen_texts[di],
                "p_none": round(p_none, 6),
                "logp_none": round(lp_none, 4),
                "cands": cands_out,
            }
        )
    return results


def load_extra_cands(path: str | None, top_k: int = 4) -> dict[str, list[str]] | None:
    if not path or not os.path.isfile(path):
        return None
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        obj = json.load(f)
    return {cid: [c["s"] for c in pr.get("cands", [])[:top_k]] for cid, pr in zip(obj["chat_id"], obj["preds"])}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Fine-tune causal LLM with LoRA and exact candidate reranking")
    ap.add_argument("--model-name", "--model_name", dest="model_name", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data-dir", "--data_dir", dest="data_dir", default="data")
    ap.add_argument("--out-dir", "--out_dir", dest="out_dir", default="runs")
    ap.add_argument("--mode", choices=["holdout", "cv5_fold"], default="holdout")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--max-seq-len", "--max_seq_len", dest="max_seq_len", type=int, default=768)
    ap.add_argument("--max-chars", "--max_chars", dest="max_chars", type=int, default=2200)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=4)
    ap.add_argument("--grad-accum", "--grad_accum", dest="grad_accum", type=int, default=8)
    ap.add_argument("--gen-bs", "--gen_bs", dest="gen_bs", type=int, default=24)
    ap.add_argument("--score-bs", "--score_bs", dest="score_bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lora-r", "--lora_r", dest="lora_r", type=int, default=32)
    ap.add_argument("--lora-alpha", "--lora_alpha", dest="lora_alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", "--lora_dropout", dest="lora_dropout", type=float, default=0.05)
    ap.add_argument("--services-weight", "--services_weight", dest="services_weight", type=float, default=1.35)
    ap.add_argument("--realty-weight", "--realty_weight", dest="realty_weight", type=float, default=1.15)
    ap.add_argument("--load-in-4bit", "--load_in_4bit", dest="load_in_4bit", action="store_true")
    ap.add_argument("--no-4bit", "--no_4bit", dest="no_4bit", action="store_true")
    ap.add_argument("--val-extra-cands", "--val_extra_cands", dest="val_extra_cands", default="")
    ap.add_argument("--test-extra-cands", "--test_extra_cands", dest="test_extra_cands", default="")
    ap.add_argument("--log-every", "--log_every", dest="log_every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if device.type == "cuda" else 0.0
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    use_4bit = False if args.no_4bit else (args.load_in_4bit or (vram_gb < 20.0))
    logger.info("train_llm tag=%s model=%s gpu=%s 4bit=%s bf16=%s", args.tag, args.model_name, gpu_name, use_4bit, use_bf16)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    data_dir = Path(args.data_dir)
    tr_raw = load_dataset(data_dir / "train.csv", drop_conflicting_dups=True)
    va_raw = load_dataset(data_dir / "val.csv")
    te_df = load_dataset(data_dir / "test.csv")

    if args.mode == "holdout":
        tr_df, va_df, split_name = tr_raw, va_raw, "holdout"
    else:
        full_df = make_stratified_folds(tr_raw, va_raw, n_splits=5, seed=42)
        tr_df = full_df[full_df["fold"] != args.fold].reset_index(drop=True)
        va_df = full_df[full_df["fold"] == args.fold].reset_index(drop=True)
        split_name = f"fold{args.fold}"

    train_ex = prepare_train_examples(tr_df, tokenizer, args.max_seq_len, args.max_chars)
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    if use_4bit:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            quantization_config=bnb_cfg,
            device_map={"": 0},
            attn_implementation="sdpa",
        )
        base_model = prepare_model_for_kbit_training(
            base_model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            dtype=compute_dtype,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        ).to(device)
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    base_model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(math.ceil(len(train_ex) / args.batch_size) / args.grad_accum)
    total_steps = args.epochs * steps_per_epoch
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.06 * total_steps), total_steps)
    vert_weights = torch.tensor([1.0, 1.0, args.realty_weight, args.services_weight], device=device, dtype=torch.float32)

    val_extra = load_extra_cands(args.val_extra_cands, top_k=4)
    test_extra = load_extra_cands(args.test_extra_cands, top_k=4)
    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    best_sel = -1.0
    best_val_preds: list[dict[str, Any]] | None = None
    best_info: dict[str, Any] = {}
    adapter_dir = Path(tempfile.gettempdir()) / "avito_lora_best" / args.tag
    adapter_dir.mkdir(parents=True, exist_ok=True)

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        batches = length_buckets(train_ex, bs=args.batch_size, shuffle=True)
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        n_batches = len(batches)

        for step_i, b_idx in enumerate(batches, 1):
            batch = collate_train([train_ex[j] for j in b_idx], pad_id=tokenizer.pad_token_id)
            seq_len = batch["input_ids"].size(1)
            n_chunks = 2 if (seq_len > 600 and len(b_idx) >= 4) else 1
            chunk_size = math.ceil(len(b_idx) / n_chunks)
            step_loss_val = 0.0
            for c_start in range(0, len(b_idx), chunk_size):
                c_end = min(len(b_idx), c_start + chunk_size)
                inp = batch["input_ids"][c_start:c_end].to(device, non_blocking=True)
                mask = batch["attention_mask"][c_start:c_end].to(device, non_blocking=True)
                labels = batch["labels"][c_start:c_end].to(device, non_blocking=True)
                vids = batch["vert_ids"][c_start:c_end].to(device, non_blocking=True)

                inner = model.base_model.model if hasattr(model, "base_model") else model
                with torch.autocast(device_type="cuda", dtype=compute_dtype, enabled=True):
                    h = inner.model(input_ids=inp, attention_mask=mask, use_cache=False).last_hidden_state
                    shift_labels = labels[:, 1:]
                    valid_mask = shift_labels != -100
                    row_idx = valid_mask.nonzero(as_tuple=False)[:, 0]
                    ans_logits = inner.lm_head(h[:, :-1, :][valid_mask]).float()

                tok_loss = F.cross_entropy(ans_logits, shift_labels[valid_mask], reduction="none")
                sample_loss_sum = torch.zeros(inp.size(0), device=device, dtype=torch.float32)
                sample_tok_cnt = torch.zeros(inp.size(0), device=device, dtype=torch.float32)
                sample_loss_sum.index_add_(0, row_idx, tok_loss)
                sample_tok_cnt.index_add_(0, row_idx, torch.ones_like(tok_loss))
                per_sample_loss = sample_loss_sum / sample_tok_cnt.clamp_min(1.0)
                sw = vert_weights[vids]
                chunk_loss = (per_sample_loss * sw).sum() / sw.sum().clamp_min(1e-6)
                weight_frac = (c_end - c_start) / len(b_idx)
                (chunk_loss * (weight_frac / args.grad_accum)).backward()
                step_loss_val += float(chunk_loss.item()) * weight_frac

            loss_sum += step_loss_val
            if step_i % args.grad_accum == 0 or step_i == n_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step_i % args.log_every == 0 or step_i == n_batches:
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

        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        val_preds = generate_and_score(
            model,
            tokenizer,
            va_df,
            device,
            use_bf16,
            args.max_seq_len,
            args.max_chars,
            gen_bs=args.gen_bs,
            score_bs=args.score_bs,
            extra_cands_map=val_extra,
        )
        greedy_map = {cid: pr["gen"] for cid, pr in zip(va_df["chat_id"], val_preds)}
        greedy_f1, greedy_per, _ = compute_macro_f1(va_df, greedy_map)
        cand_dicts = [{c["s"]: c["p"] for c in pr["cands"]} for pr in val_preds]
        fixed_f1, _, _ = compute_macro_f1(va_df, decide_from_cand_probs(va_df, cand_dicts, {v: 0.45 for v in VERTICALS}))
        tuned_f1, tuned_per, tuned_thr = tune_per_vertical_thresholds(va_df, cand_dicts)
        logger.info(
            "[%s] ep=%d greedy=%.4f fix45=%.4f tuned=%.4f per_vert=%s",
            split_name,
            ep,
            greedy_f1,
            fixed_f1,
            tuned_f1,
            {v: round(tuned_per[v], 4) for v in VERTICALS},
        )

        sel = 0.5 * fixed_f1 + 0.5 * tuned_f1
        if sel > best_sel:
            best_sel = sel
            best_val_preds = val_preds
            model.save_pretrained(str(adapter_dir))
            save_gz_json(out_dir / "val_preds.json.gz", {"chat_id": va_df["chat_id"].tolist(), "preds": val_preds})
            best_info = {
                "epoch": ep,
                "val_greedy_f1": round(greedy_f1, 5),
                "val_fixed045_f1": round(fixed_f1, 5),
                "val_tuned_f1": round(tuned_f1, 5),
                "per_vertical_greedy": {k: round(v, 5) for k, v in greedy_per.items()},
                "per_vertical_tuned": {k: round(v, 5) for k, v in tuned_per.items()},
                "thresholds": {k: round(v, 4) for k, v in tuned_thr.items()},
            }

    if best_info.get("epoch") != args.epochs:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        st_path = adapter_dir / "adapter_model.safetensors"
        if st_path.is_file():
            set_peft_model_state_dict(model, load_file(str(st_path)))

    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    test_preds = generate_and_score(
        model,
        tokenizer,
        te_df,
        device,
        use_bf16,
        args.max_seq_len,
        args.max_chars,
        gen_bs=args.gen_bs,
        score_bs=args.score_bs,
        extra_cands_map=test_extra,
    )

    assert best_val_preds is not None
    save_gz_json(out_dir / "val_preds.json.gz", {"chat_id": va_df["chat_id"].tolist(), "preds": best_val_preds})
    save_gz_json(out_dir / "test_preds.json.gz", {"chat_id": te_df["chat_id"].tolist(), "preds": test_preds})
    summary = {
        "tag": args.tag,
        "model_name": args.model_name,
        "mode": args.mode,
        "gpu": gpu_name,
        "use_4bit": use_4bit,
        "args": vars(args),
        "best": best_info,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
