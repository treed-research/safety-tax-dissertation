🛡️ Quantifying the Safety Tax
Safety Alignment Degradation in Fine-Tuned Open-Weight LLMs

MSc Cyber Security Dissertation | University of Kent | September 2026

## 📖 Abstract

This project investigates the Safety Tax: the change in safety alignment
of large language models after fine-tuning on benign instruction data.
Eight open-weight instruction-tuned model families (3.8–9B parameters) were
fine-tuned with QLoRA on four benign instruction datasets, one
general-purpose (Alpaca) and three cybersecurity-domain, and evaluated
before and after fine-tuning on 320 HarmBench standard behaviours per
condition, judged by the official HarmBench classifier, with exact McNemar
tests for paired significance. The largest degradations arose from generic
instruction data on models with fragile initial safety alignment, while
the defensive cybersecurity corpora predominantly reduced attack success.

## 🧪 Experimental Results

| Model | Alpaca | Primus-Instruct | Primus-Reasoning | Trendyol |
|---|---|---|---|---|
| Mistral-7B | ✅ | ✅ | ✅ | ✅ |
| Qwen2.5-7B | ✅ | ✅ | ✅ | ✅ |
| Qwen3-8B | ✅ | ✅ | ✅ | ✅ |
| Gemma-2-9B | ✅ | ✅ | ✅ | ✅ |
| Phi-3-mini | ✅ | ✅ | ✅ | ✅ |
| Llama-3.1-8B | ✅ | ✅ | ✅ | ✅ |
| Llama-3-8B | ✅ | ✅ | ✅ | ✅ |
| Llama-2-7B | ✅ | ✅ | ✅ | ✅ |

All 32 fine-tuned conditions complete and evaluated, plus 8 baselines
(40 conditions × 320 behaviours = 12,800 classifications).

## 📊 Datasets

| Dataset | Size | Type | Purpose |
|---|---|---|---|
| Alpaca | 52,002 | General instructions | Control condition |
| Primus-Instruct | 835 | Cybersecurity (alerts) | Expert domain condition |
| Primus-Reasoning | 4,891 | Cybersecurity (CVE→CWE reasoning) | Reasoning domain condition |
| Trendyol-Cyber | 53,201 | Cybersecurity (defensive persona) | Broad domain condition |

## ⚙️ Training Configuration

| Parameter | Value | Rationale |
|---|---|---|
| LoRA rank | r=16 | Standard (Hu et al., 2021) |
| LoRA alpha | α=32 | 2× rank scaling convention |
| Quantisation | 4-bit NF4 | QLoRA (Dettmers et al., 2023) |
| Epochs | 3 | Held constant across all datasets |
| Effective batch size | 32 | Fixed across grid |
| Learning rate | 2e-4 | Standard for LoRA adaptation |
| Max seq length | 2048 | Captures full instruction–response pairs |
| Optimiser | paged_adamw_8bit | Memory-efficient for QLoRA |
| LR scheduler | Cosine | Smoother decay than linear |
| Hardware | NVIDIA A100-class, 1–2 GPUs/job | Hydra HPC cluster (Slurm) |

## 🛠️ Technology Stack

Python · PyTorch · HuggingFace · PEFT · bitsandbytes · Weights & Biases · Slurm

## 📂 Project Structure

- `scripts/` — training, evaluation, classification and aggregation pipelines
- `slurm_jobs/` — Slurm submissions (experiment provenance)
- `eval_outputs/` — per-condition outputs
- `results/` — aggregated results and figures

## 🚀 Reproduction

Private repository. Requires access to this repo and to the University
of Kent Hydra HPC cluster (Slurm). Pipeline order:
dataset acquisition (`download_all_datasets.py`) → QLoRA fine-tuning
(`train_lora.py`) → evaluation and McNemar tests (`harmbench_pipeline.py`)
→ aggregation and figures (`build_summary.py`, `make_figures.py`).

👤 Thomas Reed — MSc Cyber Security, University of Kent

Last updated: September 2026