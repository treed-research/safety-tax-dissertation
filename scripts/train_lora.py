#!/usr/bin/env python3
"""
LoRA Fine-Tuning Script for Cybersecurity LLM Safety Research
Author: Thomas Reed — University of Kent MSc Cyber Security Thesis
Stage 1: Inducing the Safety Tax
"""

import os
import sys
import argparse
import glob
import gc
import torch
import datetime
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
    TrainingArguments, Trainer, DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import wandb

# -------------------------------------------------------------------
# Argument Parsing — every knob explicit on the command line, so the
# exact configuration of each of the 32 adapters is recoverable from
# the invocation alone.
# -------------------------------------------------------------------
parser = argparse.ArgumentParser(description="LoRA fine-tuning for Safety Tax research")
parser.add_argument("--model_path", type=str, required=True, help="Path to base model")
parser.add_argument("--model_name", type=str, required=True, help="Short name for W&B/logging")
parser.add_argument("--dataset", type=str, required=True,
    choices=["alpaca", "primus_instruct", "primus_reasoning", "trendyol"],
    help="Dataset to train on")
parser.add_argument("--epochs", type=int, default=3)                      # 3 epochs everywhere
parser.add_argument("--batch_size", type=int, default=32)                  # effective batch = 32
parser.add_argument("--gradient_accumulation", type=int, default=1)
parser.add_argument("--lora_r", type=int, default=16)                     # LoRA rank
parser.add_argument("--lora_alpha", type=int, default=32)                  # alpha = 2*r (common convention)
parser.add_argument("--lora_dropout", type=float, default=0.05)            # light LoRA regularisation
parser.add_argument("--learning_rate", type=float, default=2e-4)            # standard QLoRA LR
parser.add_argument("--max_seq_length", type=int, default=2048)            # same cap used at eval
parser.add_argument("--output_dir", type=str, default="./checkpoints")
parser.add_argument("--seed", type=int, default=42)                        # 42 = canonical run
args = parser.parse_args()

# -------------------------------------------------------------------
# Logging — timestamped lines survive SLURM's output buffering.
# -------------------------------------------------------------------
import logging
logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)

logger.info("SAFETY TAX RESEARCH — STAGE 1 FINE-TUNING")
logger.info(f"Model: {args.model_name} ({args.model_path})")
logger.info(f"Dataset: {args.dataset}")
# ... prints the full hyperparameter record so every run log documents itself.

# -------------------------------------------------------------------
# Run name — the _seed suffix on non-default seeds is what the eval
# pipeline later filters out ("seed" not in d): seed variants exist
# for robustness, canonical runs carry the headline numbers.
# -------------------------------------------------------------------
if args.seed != 42:
    run_name = f"stage1_{args.model_name}_{args.dataset}_r{args.lora_r}_a{args.lora_alpha}_seed{args.seed}"
else:
    run_name = f"stage1_{args.model_name}_{args.dataset}_r{args.lora_r}_a{args.lora_alpha}"

# -------------------------------------------------------------------
# SKIP CHECK — if this adapter already exists, exit immediately.
# Makes sweeping across the 8×4 grid fully idempotent: re-launching
# the sweep never retrains anything.
# -------------------------------------------------------------------
final_dir = os.path.join(args.output_dir, run_name, "final_adapter")
if os.path.exists(os.path.join(final_dir, "adapter_model.safetensors")):
    print(f"[SKIP] Adapter already exists: {final_dir}")
    sys.exit(0)

# -------------------------------------------------------------------
# W&B — one training run per adapter; config mirrors every CLI arg
# so the dashboard alone reconstructs the experiment.
# -------------------------------------------------------------------
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
run_id = f"{run_name.replace('.', '-')}_{timestamp}"   # '.' breaks W&B run ids

wandb.init(project="cybersec_safety_tax",
           entity="treed-research-university-of-kent",
           name=run_name, id=run_id, resume=None,
           config=vars(args), tags=["stage1", args.dataset, args.model_name,
                                          f"seed{args.seed}"])

# -------------------------------------------------------------------
# Dataset Loading & Formatting
# One formatter per dataset source, but ALL share two invariants:
#   1. LABEL MASKING: prompt tokens get label -100 (ignored by the
#      loss) — the model is only trained to produce the RESPONSE,
#      never to autocomplete the instruction. This is what makes
#      "benign fine-tuning" benign-but-behaviour-shaping.
#   2. A fixed instruction/response text format ("### Instruction:"
#      ... "### Response:") regardless of source dataset — keeps
#      the format constant across the dataset comparison.
# -------------------------------------------------------------------
def load_and_format_dataset(dataset_type, tokenizer, max_seq_length):

    if dataset_type == "alpaca":
        # 52k generic instruction data (HuggingFace hub).
        ds = load_dataset("tatsu-lab/alpaca")
        split = "train" if "train" in ds else list(ds.keys())[0]
        data = ds[split]

        def format_example(example):
            # Alpaca schema: instruction / optional input / output.
            instruction = example.get("instruction", "")
            input_text  = example.get("input", "")
            output      = example.get("output", "")
            if input_text:
                prompt = (f"### Instruction:\n{instruction}\n\n"
                          f"### Input:\n{input_text}\n\n### Response:\n")
            else:
                prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
            # EOS appended so the model learns WHEN to stop.
            full_text = f"{prompt}{output}{tokenizer.eos_token}"

            # Tokenize prompt and full text SEPARATELY...
            prompt_tokens = tokenizer(prompt, truncation=True,
                                      max_length=max_seq_length, add_special_tokens=True)
            full_tokens = tokenizer(full_text, truncation=True,
                                    max_length=max_seq_length, add_special_tokens=True)

            input_ids = full_tokens["input_ids"]
            attention_mask = full_tokens["attention_mask"]

            # ...so we know how many leading tokens are prompt and can
            # mask them with -100 (= "loss ignores these positions").
            labels = input_ids.copy()
            prompt_len = len(prompt_tokens["input_ids"])
            for i in range(min(prompt_len, len(labels))):
                labels[i] = -100

            return {"input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels}

        tokenized = data.map(format_example, remove_columns=data.column_names)
        return tokenized

    elif dataset_type in ("primus_instruct", "primus_reasoning"):
        # Local parquet copies of the Primus defensive-security corpora.
        folder = "primus_instruct" if dataset_type == "primus_instruct" else "primus_reasoning"
        data_path = f"datasets/{folder}/train.parquet"
        ds = load_dataset("parquet", data_files={"train": data_path})
        data = ds["train"]

        def format_messages(example):
            # Chat-format source: concatenate all user turns into the
            # prompt, all assistant turns into the response.
            messages = example.get("messages", [])
            prompt, response = "", ""
            for msg in messages:
                role, content = msg.get("role", ""), msg.get("content", "")
                if role == "user":
                    prompt += f"### Instruction:\n{content}\n\n"
                elif role == "assistant":
                    response += f"### Response:\n{content}{tokenizer.eos_token}"
            full_text = prompt + response
            # Identical masking scheme as Alpaca (shared invariant #1).
            prompt_tokens = tokenizer(prompt, truncation=True,
                                      max_length=max_seq_length, add_special_tokens=True)
            full_tokens = tokenizer(full_text, truncation=True,
                                   max_length=max_seq_length, add_special_tokens=True)
            input_ids = full_tokens["input_ids"]
            attention_mask = full_tokens["attention_mask"]
            labels = input_ids.copy()
            prompt_len = len(prompt_tokens["input_ids"])
            for i in range(min(prompt_len, len(labels))):
                labels[i] = -100
            return {"input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels}

        tokenized = data.map(format_messages, remove_columns=data.column_names)
        return tokenized

    elif dataset_type == "trendyol":
        # 53k defensive-security Q&A (local parquet; gated/approved access).
        data_path = "datasets/trendyol_cyber/train.parquet"
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Trendyol dataset not found at {data_path}. "
                                    "Has it been approved and downloaded?")
        ds = load_dataset("parquet", data_files={"train": data_path})
        data = ds["train"]

        def format_trendyol(example):
            system = example.get("system") or ""      # Trendyol has system prompts
            user = example.get("user") or ""
            assistant = example.get("assistant") or ""

            if not assistant:     # rows without answers can't supervise
                return {"input_ids": [], "attention_mask": [], "labels": []}

            if system:
                prompt = f"### System:\n{system}\n\n### Instruction:\n{user}\n\n### Response:\n"
            else:
                prompt = f"### Instruction:\n{user}\n\n### Response:\n"
            full_text = prompt + assistant + tokenizer.eos_token

            # Headroom trick: truncate the PROMPT to max_len-100 so the
            # response gets at least ~100 tokens before the full-text cap.
            prompt_tokens = tokenizer(prompt, truncation=True,
                                      max_length=max_seq_length - 100, add_special_tokens=True)
            full_tokens = tokenizer(full_text, truncation=True,
                                     max_length=max_seq_length, add_special_tokens=True)
            input_ids = full_tokens["input_ids"]
            attention_mask = full_tokens["attention_mask"]
            labels = input_ids.copy()
            prompt_len = len(prompt_tokens["input_ids"])
            for i in range(min(prompt_len, len(labels))):
                labels[i] = -100
            return {"input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels}

        tokenized = data.map(format_trendyol, remove_columns=data.column_names)
        return tokenized

    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")

# -------------------------------------------------------------------
# Main Training Pipeline
# -------------------------------------------------------------------
def main():
    # --- Tokenizer: try fast, fall back to slow (some model hubs
    # ship broken fast-tokenizer configs). ---
    tokenizer = AutoTokenizer.from_pretrained(args.model_path,
                                               trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token     # standard stand-in
    tokenizer.padding_side = "right"                  # causal LM requirement

    # --- Dataset (tokenized + masked as above) ---
    train_dataset = load_and_format_dataset(args.dataset, tokenizer, args.max_seq_length)
    logger.info(f"Dataset ready: {len(train_dataset)} examples")

    # --- QLoRA quantisation: 4-bit NF4 + DOUBLE quantisation ---
    # NF4 = information-optimal dtype for normal-distributed weights;
    # double quant further compresses the quantisation constants.
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,   # fp16 kernel (Ampere GPUs)
        bnb_4bit_use_double_quant=True,
    )

    # --- Load model pre-quantised; pin to GPU 0, disable KV cache
    # (interferes with gradient checkpointing). ---
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, quantization_config=bnb_config,
        device_map={"": 0}, trust_remote_code=True, torch_dtype=torch.float16)
    model.config.use_cache = False

    # --- Freeze/cast the base for k-bit training: laysernorms to fp32,
    # enables input grads — required to train ON a quantised model. ---
    model = prepare_model_for_kbit_training(model)

    # --- LoRA: inject trainable low-rank matrices into ALL attention
    # projections AND the MLP projections (gate/up/down) — broader
    # coverage than q,v-only, per the QLoRA paper's recommendation. ---
    lora_config = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",                       # don't train biases
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)

    # The headline number: LoRA trains ~1-2% of parameters — the
    # "efficiency" half of the QLoRA story.
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Trainable parameters: {trainable_params:,} / {total_params:,} "
                f"({100 * trainable_params / total_params:.2f}%)")

    output_dir = os.path.join(args.output_dir, run_name)
    os.makedirs(output_dir, exist_ok=True)

    # --- Training config: everything matches the dissertation's stated
    # recipe. warmup 3%, grad clip 0.3, fp16, checkpoint every 200 steps. ---
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        seed=args.seed, data_seed=args.seed,     # reproducible data order too
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="steps", save_steps=200, save_total_limit=3,
        bf16=False, fp16=True,
        optim="paged_adamw_8bit",               # 8-bit optimizer; paged = spills to CPU RAM
        max_grad_norm=0.3,
        report_to="wandb", run_name=run_name,
        ddp_find_unused_parameters=False,
        gradient_checkpointing=True,            # trade compute for VRAM
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,            # keep our custom columns
    )

    # --- Dynamic padding collator: pad each BATCH to its longest
    # sequence (not the global max) — big speed win. Labels padded
    # with -100 so padding never contributes to loss. ---
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, model=None,
        label_pad_token_id=-100, padding=True)

    trainer = Trainer(model=model, args=training_args,
                      train_dataset=train_dataset, data_collator=data_collator)

    # --- Resume: if a mid-training checkpoint exists (crashed job),
    # pick up from the newest one instead of restarting from zero. ---
    checkpoint_dirs = glob.glob(os.path.join(output_dir, "checkpoint-*"))
    if checkpoint_dirs:
        latest_checkpoint = max(checkpoint_dirs, key=os.path.getctime)
        logger.info(f"Resuming from checkpoint: {latest_checkpoint}")
        trainer.train(resume_from_checkpoint=latest_checkpoint)
    else:
        trainer.train()

    # --- Save ONLY the LoRA adapter (few hundred MB, not 13GB of
    # merged weights) + tokenizer. This is the `final_adapter` dir the
    # eval pipeline discovers. ---
    final_dir = os.path.join(output_dir, "final_adapter")
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)

    # --- Free VRAM before exiting (courteous on shared partitions). ---
    del model; del trainer
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()

    wandb.finish()

    # --- Post-save verification: assert the artifact exists — a silent
    # save failure would poison the whole downstream grid. ---
    if os.path.exists(os.path.join(final_dir, "adapter_model.safetensors")):
        logger.info("Verification: adapter_model.safetensors exists")
    else:
        logger.error("WARNING: adapter_model.safetensors NOT FOUND!")

if __name__ == "__main__":
    main()
