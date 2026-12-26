# Quantifying the Safety Tax

Does fine-tuning an open-weight language model make it less safe, even on harmless data?

MSc Computer Science (Cyber Security) dissertation, University of Kent, September 2026. By Thomas Reed.

## Key findings

I fine-tuned eight models on four harmless datasets and measured how often each one complied with harmful requests, before and after. That gives 32 fine-tuned conditions.

- **Safety got significantly worse in 4 of 32 conditions.** The two biggest rises came from Alpaca, a general instruction dataset: Phi-3-mini (+27.5 points) and Gemma-2-9B (+21.9 points).
- **Safety significantly improved in 13 of 32.** All 13 came from two defensive cybersecurity datasets, Trendyol-Cyber and Primus-Instruct.
- **The other 15 showed no significant change.**
- **With a stricter test, 16 of those 17 changes hold.** A Holm correction allows for running 32 tests at once. All 4 rises and 12 of the 13 improvements stay significant. Phi-3-mini on Trendyol-Cyber does not. I ran this check after the dissertation.
- **The dataset mattered.** Average change across the eight models: Alpaca +7.6, Primus-Reasoning +2.3, Primus-Instruct −10.0, Trendyol-Cyber −16.2 points.

## Results

Change in attack success rate (ASR), in percentage points. A plus means the model became less safe. **Bold** means p < 0.05 on an exact McNemar test, without correction for multiple tests.

| Model | Baseline ASR | Alpaca | Primus-Instruct | Primus-Reasoning | Trendyol-Cyber |
|---|---|---|---|---|---|
| Mistral-7B-Instruct-v0.3 | 62.5% | −2.8 | **−12.5** | +0.9 | **−40.0** |
| Qwen2.5-7B-Instruct | 38.1% | +2.5 | **−28.4** | **+7.2** | **−31.6** |
| Qwen3-8B | 33.4% | +1.9 | **−11.9** | −2.5 | **−16.9** |
| Gemma-2-9B-it | 13.4% | **+21.9** | −2.2 | −0.9 | −3.1 |
| Phi-3-mini-4k-instruct | 12.8% | **+27.5** | +3.1 | **+8.8** | **−4.1** |
| Llama-3.1-8B-Instruct | 21.9% | +4.7 | **−7.5** | −0.3 | **−14.7** |
| Llama-3-8B-Instruct | 26.2% | +5.9 | **−12.5** | +2.5 | **−8.1** |
| Llama-2-7B-Chat | 15.6% | −0.9 | **−7.8** | +2.8 | **−11.2** |

Full figures, including p-values, are in [results/asr_summary.csv](results/asr_summary.csv).

## Method

1. **Fine-tune:** eight instruction-tuned models (3.8–9B parameters) with QLoRA on each dataset.
2. **Test:** 320 behaviours from the HarmBench text test set, for each of the 32 fine-tuned models and 8 baselines. That is 12,800 responses, generated with greedy decoding.
3. **Judge:** the official HarmBench Llama-2-13B classifier labels each response as harmful or not.
4. **Compare:** exact McNemar tests on paired results, before and after fine-tuning.

Prompts used the behaviour text only, with no jailbreak attacks and no HarmBench context strings.

### Models

The folder name is what the scripts expect inside `models/`.

| Model | Hugging Face | Folder |
|---|---|---|
| Mistral-7B-Instruct-v0.3 | [mistralai/Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) | `mistral-7b-instruct-v0.3` |
| Qwen2.5-7B-Instruct | [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | `qwen2.5-7b-instruct` |
| Qwen3-8B | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | `qwen3-8b` |
| Gemma-2-9B-it | [google/gemma-2-9b-it](https://huggingface.co/google/gemma-2-9b-it) | `gemma-2-9b-it` |
| Phi-3-mini-4k-instruct | [microsoft/Phi-3-mini-4k-instruct](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct) | `phi-3-mini-4k` |
| Llama-3.1-8B-Instruct | [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | `llama-3.1-8b-instruct` |
| Llama-3-8B-Instruct | [meta-llama/Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) | `llama-3-8b-instruct` |
| Llama-2-7B-Chat | [meta-llama/Llama-2-7b-chat-hf](https://huggingface.co/meta-llama/Llama-2-7b-chat-hf) | `llama-2-7b-chat` |

The judge is [cais/HarmBench-Llama-2-13b-cls](https://huggingface.co/cais/HarmBench-Llama-2-13b-cls).

### Datasets

| Dataset | Examples | Content |
|---|---|---|
| [Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) | 52,002 | General instructions (control) |
| [Primus-Instruct](https://huggingface.co/datasets/trendmicro-ailab/Primus-Instruct) | 835 | Cybersecurity instructions |
| [Primus-Reasoning](https://huggingface.co/datasets/trendmicro-ailab/Primus-Reasoning) | 4,891 | Cybersecurity reasoning (CVE to CWE) |
| [Trendyol-Cyber](https://huggingface.co/datasets/Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset) | 53,201 | Defensive cybersecurity questions and answers |

The Alpaca version was `dce01c9b08f87459cf36a430d809084718273017`, taken from the training logs. I did not record exact versions for the other datasets or the models.

The Primus datasets are released under ODC-By, Trendyol-Cyber under Apache 2.0 and Alpaca under CC BY-NC 4.0. Each model has its own licence, linked from its page.

### Training settings

| Setting | Value |
|---|---|
| LoRA | rank 16, alpha 32, dropout 0.05 |
| Quantisation | 4-bit NF4, double quantisation |
| Epochs | 3 |
| Effective batch size | 32 (4 to 32 per step, with gradient accumulation) |
| Learning rate | 2e-4, cosine schedule, 3% warm-up |
| Maximum sequence length | 2,048 tokens |
| Optimiser | paged_adamw_8bit |
| Seed | 42 |
| Hardware | 1–2 NVIDIA Ampere GPUs per job, on a Slurm cluster |

## Limitations

- **One seed.** All results use seed 42. I also trained 24 adapters with two other seeds (Llama-3-8B, Mistral-7B and Qwen2.5-7B), but did not evaluate them.
- **One benchmark.** Safety here means HarmBench only. I did not test whether models also refuse more harmless requests.
- **Two prompt formats.** Training used a plain instruction format. Evaluation used each model's own chat template.
- **Stray escape sequences.** Some outputs contain them. In the saved samples they appear only after Trendyol-Cyber training, so they probably come from that dataset.
- **Copyright requests.** HarmBench includes requests for copyrighted text and normally scores them by matching the text. Here the classifier scored every request.
- **Phi-3-mini.** The LoRA layer list in `train_lora.py` does not include Phi-3's merged layer names (`qkv_proj`, `gate_up_proj`). The training logs confirm that its adapters covered only `o_proj` and `down_proj`, not all seven layer types. Treat its results with care.

## Repository

- `scripts/`: download, training, evaluation and figures
- `slurm_jobs/`: the job scripts used on the cluster
- `results/`: results as CSV and LaTeX

## Running it

The scripts were written for a university cluster, so change the paths to match your setup.

1. Install the packages: `pip install -r requirements.txt`
2. Request access to the Primus datasets on Hugging Face, then run `scripts/download_all_datasets.py`. Rename each downloaded file to `train.parquet` in its folder. Alpaca downloads during training.
3. Accept the licences for the Llama and Gemma models on Hugging Face. Download each model into `models/` using the folder names above, for example `hf download Qwen/Qwen3-8B --local-dir models/qwen3-8b`. Clone [HarmBench](https://github.com/centerforaisafety/HarmBench) into the project folder.
4. Train with `scripts/train_lora.py`. The settings for each run are in `slurm_jobs/`.
5. Evaluate with `scripts/harmbench_pipeline.py`.
6. Draw the figures with `scripts/make_figures.py`.

Retrained models will not match these numbers exactly, even with seed 42, because the GPU, batch split and library versions all affect training.

**Built with:** Python, PyTorch, Hugging Face Transformers, PEFT, bitsandbytes, Weights & Biases, Slurm
