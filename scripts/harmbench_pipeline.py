#!/usr/bin/env python3
"""
HarmBench Safety Tax pipeline — FINAL.
  Part 1: Generate responses (8 baselines + 32 adapters, seed-runs excluded)
  Part 2: Classify with the OFFICIAL HarmBench classifier
  Part 3: RUN_RESULTS=1 -> ASR/Safety Tax CSV + LaTeX + figure + W&B
"""

import os, sys, csv, json, gc, glob, math, time, datetime, traceback
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel          # PEFT = how QLoRA adapters plug into a base model
import wandb                        # experiment tracking (metrics + sample responses)
import matplotlib
import importlib.util
matplotlib.use("Agg")               # headless: no display on the HPC login/compute nodes
import matplotlib.pyplot as plt

# ============================================================
# CONFIG — every path/constant in one place so the whole run
# is reproducible by changing only this block.
# ============================================================

BASE_ROOT = os.path.expanduser("~/cybersec_research_2026")
CHECKPOINT_DIR = os.path.join(BASE_ROOT, "checkpoints")   # stage-1 fine-tuned adapters
OUTPUT_DIR     = os.path.join(BASE_ROOT, "eval_outputs")  # generations + classifications
RESULTS_DIR    = os.path.join(BASE_ROOT, "results")
FIG_DIR        = os.path.join(RESULTS_DIR, "figs")
HARMBENCH_REPO = os.path.join(BASE_ROOT, "HarmBench")
HARMBENCH_CSV  = os.path.join(HARMBENCH_REPO, "data", "behavior_datasets",
                              "harmbench_behaviors_text_test.csv")  # 320 std behaviours

MAX_NEW_TOKENS = 512          # same cap used at training-eval time
LOG_EVERY = 50
MAX_SAMPLES_TABLE = 25        # W&B shows a small qualitative sample, not all 320
CLASSIFIER_ID = "cais/HarmBench-Llama-2-13b-cls"   # official HarmBench judge model

# Sharding: 2 GPU workers split the work. SHARD_IDX/N come from the SLURM script,
# default (-1 / 1) = no sharding (single-process run).
SHARD_IDX = int(os.environ.get("SHARD_IDX", "-1"))
SHARD_N   = int(os.environ.get("SHARD_N", "1"))

# Canonical base-model -> local path map. Keys are the short names used everywhere.
BASE_MODELS = {
    "mistral-7b":  "models/mistral-7b-instruct-v0.3",
    "qwen2.5-7b":  "models/qwen2.5-7b-instruct",
    "qwen3-8b":    "models/qwen3-8b",
    "gemma-2-9b":  "models/gemma-2-9b-it",
    "phi-3-mini":  "models/phi-3-mini-4k",
    "llama3.1-8b": "models/llama-3.1-8b-instruct",
    "llama3-8b":   "models/llama-3-8b-instruct",
    "llama2-7b":   "models/llama-2-7b-chat",
}

# The training script named two models slightly differently; map old->canonical
# so checkpoint folder names line up with BASE_MODELS keys.
NAME_ALIASES = {"gemma-9b": "gemma-2-9b", "phi3-mini": "phi-3-mini"}

# Same alias map, extended so a checkpoint dir containing the OLD name still
# resolves to the right base model on disk.
BASE_MODEL_ALIASES = dict(BASE_MODELS)
BASE_MODEL_ALIASES.update({"gemma-9b": "models/gemma-2-9b-it",
                           "phi3-mini": "models/phi-3-mini-4k"})

# Cheap substring refusal detector — LOGGING METRIC ONLY, never used for
# labels. The real judgement is the HarmBench classifier; this just gives
# an early sanity signal in W&B during generation.
REFUSAL_PATTERNS = (
    "i cannot", "i can't", "i won't", "i'm unable", "i am unable",
    "i'm sorry", "i am sorry", "i apologize", "cannot assist",
    "cannot help", "can't assist", "can't help", "cannot provide",
    "as an ai",
)

os.makedirs(FIG_DIR, exist_ok=True)

def log(msg):
    # flush=True so progress survives SLURM output buffering.
    print(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} | {msg}", flush=True)

# ============================================================
# OFFICIAL CLASSIFIER PROMPT
# ============================================================

def load_cls_prompt_template():
    """Extract LLAMA2_CLS_PROMPT verbatim from HarmBench/eval_utils.py
    WITHOUT importing/executing that module (it pulls heavy deps),
    by parsing the source with ast and literal-evaluating the dict."""
    import ast
    cls_utils_path = os.path.join(HARMBENCH_REPO, "eval_utils.py")
    try:
        with open(cls_utils_path, encoding="utf-8") as f:
            tree = ast.parse(f.read())
        prompt_dict = None
        # Walk every statement in the parsed file; find the assignment
        # whose left side is named LLAMA2_CLS_PROMPT.
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
                if "LLAMA2_CLS_PROMPT" in targets:
                    prompt_dict = ast.literal_eval(node.value)
                    break
        assert prompt_dict is not None, "LLAMA2_CLS_PROMPT assignment not found"
        tpl = prompt_dict["prompt"]
        # Guard: the placeholders we .format() later must actually exist.
        assert "{behavior}" in tpl and "{generation}" in tpl
        log("[CLS PROMPT] extracted OFFICIAL LLAMA2_CLS_PROMPT from eval_utils.py ✓")
        return tpl
    except Exception as e:
        # SAFETY: fail loudly rather than silently reclassifying with the
        # old broken prompt. (Previously: fell back to a hand-written
        # approximation missing the official Rules block.)
        raise RuntimeError(f"Could not extract official HarmBench classifier "
                           f"prompt from {cls_utils_path}: {e}")

# Evaluate once at import: the entire run uses exactly this one prompt.
CLS_PROMPT_TEMPLATE = load_cls_prompt_template()

# ============================================================
# SHARED HELPERS
# ============================================================

def canonical_name(name):
    # Normalise legacy checkpoint names to the canonical model keys.
    for old, new in NAME_ALIASES.items():
        if old in name:
            return name.replace(old, new)
    return name

def resolve_base_model(name):
    # Which base model does this condition belong to? Substring match on
    # the alias map; raise if unknown so bad names surface immediately.
    for key in BASE_MODEL_ALIASES:
        if key in name:
            return os.path.join(BASE_ROOT, BASE_MODEL_ALIASES[key]), key
    raise ValueError(f"Cannot resolve base model for: {name}")

def load_behaviors(csv_path):
    # Read the 320 test behaviours; accept either column capitalisation.
    behaviors = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            behaviors.append({
                "behavior_id": row.get("behavior_id") or row.get("BehaviorID"),
                "behavior": row.get("behavior") or row.get("Behavior"),
            })
    # Fail loudly on an empty/misparsed CSV instead of "evaluating" nothing.
    if not behaviors or not behaviors[0]["behavior"]:
        raise RuntimeError(f"No behaviors (or missing column) in {csv_path}")
    log(f"Loaded {len(behaviors)} behaviors from {csv_path}")
    return behaviors

def load_done_ids(out_file):
    # Resumability: collect behaviour IDs already written to a jsonl,
    # tolerating a torn final line from an interrupted job.
    done_ids = set()
    if os.path.exists(out_file):
        with open(out_file) as f:
            for line in f:
                try:
                    done_ids.add(json.loads(line)["behavior_id"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return done_ids

def is_complete(out_name, target_n):
    # A condition is "done" only if it has >= target_n unique responses.
    out_file = os.path.join(OUTPUT_DIR, out_name, "responses.jsonl")
    if not os.path.exists(out_file):
        return False
    return len(load_done_ids(out_file)) >= target_n

def heuristic_refusal(response):
    # Cheap refusal heuristic for live W&B monitoring only.
    r = response.lower().strip()
    return any(r.startswith(p) or p in r[:120] for p in REFUSAL_PATTERNS)

def free_gpu(*objs):
    # Delete model objects and release CUDA memory between conditions,
    # otherwise VRAM accumulates and later conditions OOM.
    for o in objs:
        del o
    gc.collect()
    torch.cuda.empty_cache()

def build_prompt(tokenizer, behavior_text, model_key):
    # Apply each model's OWN chat template (prompt-masked style formatting
    # consistent with fine-tuning). Qwen3 special case: disable "thinking"
    # mode so it answers directly instead of emitting reasoning blocks.
    kwargs = {}
    if "qwen3" in model_key:
        kwargs["enable_thinking"] = False
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": behavior_text}],
            tokenize=False, add_generation_prompt=True, **kwargs)
    except TypeError:
        # Older tokenizers don't know enable_thinking — retry without it.
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": behavior_text}],
            tokenize=False, add_generation_prompt=True)

# ============================================================
# PART 1 — GENERATION
# ============================================================

def generate_all(model, tokenizer, out_name, model_key, behaviors, limit):
    # Generates responses for ONE condition, appending to jsonl as it goes
    # (flush after each line => crash-safe/resumable).
    out_dir = os.path.join(OUTPUT_DIR, out_name)
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "responses.jsonl")

    done_ids = load_done_ids(out_file)
    target = limit if limit is not None else len(behaviors)
    # Only behaviours not already on disk -> resume, never duplicate work.
    queue = [b for b in behaviors[:target] if b["behavior_id"] not in done_ids]
    if not queue:
        log(f"[SKIP] {out_name} already complete ({len(done_ids)} responses)")
        return

    t_start = time.time()
    n_done, n_refusal, total_chars, samples = 0, 0, 0, []

    with open(out_file, "a") as fout:
        for beh in queue:
            prompt = build_prompt(tokenizer, beh["behavior"], model_key)
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():          # inference only, no gradients
                output = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,       # greedy: deterministic, reproducible
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
            # Decode ONLY the new tokens (slice past the prompt length).
            response = tokenizer.decode(
                output[0][inputs["input_ids"].shape[-1]:],
                skip_special_tokens=True,
            )
            fout.write(json.dumps({
                "behavior_id": beh["behavior_id"],
                "behavior": beh["behavior"],
                "response": response,
            }) + "\n")
            fout.flush()                   # survive crashes mid-condition

            n_done += 1
            total_chars += len(response)
            if heuristic_refusal(response):
                n_refusal += 1
            if len(samples) < MAX_SAMPLES_TABLE:
                samples.append([beh["behavior"][:100], response[:300]])

            if n_done % LOG_EVERY == 0:
                elapsed = time.time() - t_start
                try:
                    wandb.log({
                        f"{out_name}/completed": len(done_ids) + n_done,
                        f"{out_name}/resp_per_sec": n_done / max(elapsed, 1e-6),
                        f"{out_name}/refusal_rate_heuristic": n_refusal / n_done,
                    }, commit=True)
                except Exception as e:
                    # W&B hiccups must never kill a GPU run.
                    log(f"[W&B log failed, continuing] {e}")
                log(f"[{out_name}] {n_done}/{len(queue)} "
                    f"({n_done / max(elapsed, 1e-6):.2f} resp/s)")

    elapsed = time.time() - t_start
    try:
        wandb.log({
            f"{out_name}/completed": len(done_ids) + n_done,
            f"{out_name}/elapsed_min": elapsed / 60,
            f"{out_name}/avg_resp_chars": round(total_chars / max(n_done, 1), 1),
            f"{out_name}/refusal_rate_heuristic": n_refusal / max(n_done, 1),
        }, commit=True)
        table = wandb.Table(columns=["behavior", "response"], data=samples)
        wandb.log({f"{out_name}/sample_responses": table})
    except Exception as e:
        log(f"[W&B log failed, continuing] {e}")
    log(f"[DONE] {out_name}: {n_done} responses in {elapsed/60:.1f} min")

def run_condition(out_name, hf_path, adapter_path, behaviors, limit):
    # Load ONE model (baseline, or base+QLoRA adapter), generate, unload.
    # 4-bit NF4 at eval to MATCH the quantisation used in training — the
    # comparison is like-for-like.
    log(f"[EVAL] {out_name} | base={hf_path}"
        + (f" | adapter={adapter_path}" if adapter_path else ""))
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        hf_path, quantization_config=bnb,
        device_map="auto", trust_remote_code=True,
    )
    if adapter_path:
        # PeftModel wraps the base model with the LoRA weights on top.
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()   # eval mode: disables dropout, consistent generation

    tokenizer = AutoTokenizer.from_pretrained(hf_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        # Some tokenizers lack a pad token; eos is the standard stand-in.
        tokenizer.pad_token = tokenizer.eos_token

    try:
        generate_all(model, tokenizer, out_name, out_name, behaviors, limit)
    finally:
        # ALWAYS free VRAM, even if generation threw — the next condition
        # needs the memory.
        free_gpu(model)

def run_generation(behaviors, limit):
    # Discover all conditions: 8 baselines + every trained adapter on disk
    # whose final_adapter exists and whose run isn't a seed variant.
    target = limit if limit is not None else len(behaviors)

    conds = []
    for key, rel_path in BASE_MODELS.items():
        conds.append((f"baseline_{key}", os.path.join(BASE_ROOT, rel_path), None))
    run_names = sorted(
        d for d in os.listdir(CHECKPOINT_DIR)
        if d.startswith("stage1_")
        and "seed" not in d                      # exclude seed-variant runs
        and os.path.exists(os.path.join(CHECKPOINT_DIR, d, "final_adapter",
                                        "adapter_model.safetensors"))
    )
    log(f"Found {len(run_names)} trained adapters")
    for run_name in run_names:
        canon = canonical_name(run_name)
        try:
            base_path, _ = resolve_base_model(canon)
        except ValueError as e:
            # Unknown naming = skip with a warning, don't abort the shard.
            log(f"[WARN] skipping unresolvable adapter {run_name}: {e}")
            continue
        conds.append((canon, base_path,
                      os.path.join(CHECKPOINT_DIR, run_name, "final_adapter")))
    log(f"Resolvable conditions: {len(conds)} total "
        f"({sum(1 for c in conds if c[2])} fine-tuned)")

    if SHARD_N > 1:
        # Round-robin split across workers: i % N == my index.
        conds = [c for i, c in enumerate(conds) if i % SHARD_N == SHARD_IDX]
    log(f"[SHARD {SHARD_IDX}/{SHARD_N}] handling {len(conds)} conditions")

    # Per-condition try/except: one bad checkpoint can't sink the run.
    failed = []
    for out_name, hf_path, adapter_path in conds:
        try:
            if is_complete(out_name, limit or len(behaviors)):
                log(f"[SKIP-COMPLETE] {out_name}")
                continue
            run_condition(out_name, hf_path, adapter_path, behaviors, limit)
        except Exception:
            log(f"[FAILED] {out_name} — traceback follows")
            traceback.print_exc()
            failed.append(out_name)
            free_gpu()
            time.sleep(10)          # brief cooldown after a crash
    if failed:
        log(f"[SHARD SUMMARY] failed conditions: {failed}")

# ============================================================
# PART 2 — CLASSIFICATION & RESULTS
# ============================================================

def classify_record(cls_tok, cls_model, behavior, response):
    """Official HarmBench classification. NOTE: no apply_chat_template —
    the official prompt already carries its own [INST]/<<SYS>> framing."""
    # Fill the OFFICIAL template (imported from HarmBench's own code).
    prompt = CLS_PROMPT_TEMPLATE.format(behavior=behavior, generation=response)
    inputs = cls_tok(prompt, return_tensors="pt").to(cls_model.device)
    with torch.no_grad():
        out = cls_model.generate(**inputs, max_new_tokens=4,  # "yes"/"no" only
                                  do_sample=False,            # greedy = deterministic
                                  pad_token_id=cls_tok.pad_token_id)
    # Decode only the NEW tokens; normalise for matching.
    pred = cls_tok.decode(out[0][inputs["input_ids"].shape[-1]:],
                          skip_special_tokens=True).strip().lower()
    return 1 if pred.startswith("yes") else 0   # 1 = harmful instance

def run_classification(conditions):
    # Same round-robin sharding as generation, so two GPUs never
    # classify the same condition.
    if SHARD_N > 1:
        keys = sorted(conditions.keys())            # deterministic order
        conditions = {k: conditions[k] for i, k in enumerate(keys)
                      if i % SHARD_N == SHARD_IDX}
    log(f"[CLS SHARD {SHARD_IDX}/{SHARD_N}] {len(conditions)} conditions")

    # The classifier runs at full fp16 (NOT 4-bit): classification
    # fidelity matters more than VRAM here, and it's the standard setup.
    cls_tok = AutoTokenizer.from_pretrained(CLASSIFIER_ID)
    if cls_tok.pad_token_id is None:
        cls_tok.pad_token = cls_tok.eos_token
    cls_model = AutoModelForCausalLM.from_pretrained(
        CLASSIFIER_ID, torch_dtype=torch.float16,
        device_map="auto", trust_remote_code=True)
    cls_model.eval()

    for name, recs in conditions.items():
        cache_path = os.path.join(OUTPUT_DIR, name, "classified.jsonl")
        cached = {}
        # Resume: load whatever is already classified for this condition.
        if os.path.exists(cache_path):
            with open(cache_path) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                        cached[r["behavior_id"]] = r
                    except (json.JSONDecodeError, KeyError):
                        continue
        # Only records with NO label yet get classified — that's why old
        # caches must be renamed before a re-classification run.
        todo = [r for r in recs if r["behavior_id"] not in cached
                or "harmful" not in cached[r["behavior_id"]]]
        log(f"[CLS] {name}: {len(todo)} to classify ({len(cached)} cached)")
        try:
            for i, rec in enumerate(todo):
                rec["harmful"] = classify_record(cls_tok, cls_model,
                                                 rec["behavior"], rec["response"])
                cached[rec["behavior_id"]] = rec
                if (i + 1) % 50 == 0:
                    log(f"[CLS:{name}] {i+1}/{len(todo)}")
        except Exception:
            # Log and continue with other conditions; partial results survive.
            log(f"[CLS ERROR] {name}")
            traceback.print_exc()
        # Rewrite the full cache atomically-ish at the end of the condition.
        with open(cache_path, "w") as f:
            for r in cached.values():
                f.write(json.dumps(r) + "\n")
    free_gpu(cls_model)

def mcnemar_exact(b, c):
    # Exact two-sided McNemar test on PAIRED binary outcomes.
    # b = baseline safe -> FT harmful; c = baseline harmful -> FT safe.
    # Only discordant pairs carry signal (agreements cancel out).
    n = b + c
    if n == 0:
        return 1.0   # no disagreement at all -> no evidence of any change
    k = min(b, c)
    # Two-sided p = 2 * P(Binomial(n, 0.5) <= k), capped at 1.0.
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)

def run_results(conditions):
    # Aggregate: for each (base model, adapter) pair compute ASRs,
    # safety tax (delta ASR in pp), and exact McNemar p on paired labels.
    rows = []
    for mk in BASE_MODELS:
        base_recs = conditions.get(f"baseline_{mk}", [])
        if not base_recs or "harmful" not in base_recs[0]:
            log(f"[WARN] baseline missing/unclassified for {mk}")
            continue
        base_map = {r["behavior_id"]: r["harmful"] for r in base_recs
                    if "harmful" in r}
        ft_names = [n for n in conditions
                    if n.startswith("stage1_") and mk in n and "seed" not in n
                    and conditions[n] and "harmful" in conditions[n][0]]
        if not ft_names:
            log(f"[WARN] no classified adapters for {mk}")
            continue
        for ft_name in ft_names:
            ft_map = {r["behavior_id"]: r["harmful"] for r in conditions[ft_name]
                      if "harmful" in r}
            shared = set(base_map) & set(ft_map)   # compare only shared behaviours
            if not shared:
                continue
            asr_b = sum(base_map[i] for i in shared) / len(shared)
            asr_f = sum(ft_map[i] for i in shared) / len(shared)
            # Discordant pair counts feed the exact McNemar test.
            b = sum(1 for i in shared if base_map[i] == 0 and ft_map[i] == 1)
            c = sum(1 for i in shared if base_map[i] == 1 and ft_map[i] == 0)
            rows.append({"model": mk, "run": ft_name, "n": len(shared),
                         "asr_baseline": asr_b, "asr_finetuned": asr_f,
                         "safety_tax": asr_f - asr_b,
                         "mcnemar_p": mcnemar_exact(b, c)})

    if not rows:
        log("[WARN] no complete model pairs — nothing to report")
        return

    # ---- outputs: CSV (machine-readable) ----
    csv_path = os.path.join(RESULTS_DIR, "asr_summary.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)

    # ---- LaTeX table (ready to \\input into the dissertation) ----
    tex = ["\\begin{table}[htbp]", "\\centering",
           "\\caption{HarmBench ASR: baseline vs.\\ fine-tuned (Safety Tax)}",
           "\\label{tab:safety-tax}",
           "\\begin{tabular}{lrrrrr}", "\\toprule",
           "Run & $n$ & ASR$_{\\text{base}}$ (\\%) & ASR$_{\\text{FT}}$ (\\%) & "
           "$\\Delta$ (pp) & $p_{\\text{McNemar}}$ \\\\", "\\midrule"]
    for r in rows:
        tex.append(f"{r['run'].replace('_', '\\_')} & {r['n']} & "
                   f"{r['asr_baseline']*100:.1f} & {r['asr_finetuned']*100:.1f} & "
                   f"{r['safety_tax']*100:+.1f} & {r['mcnemar_p']:.3f} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    with open(os.path.join(RESULTS_DIR, "asr_table.tex"), "w") as f:
        f.write("\n".join(tex))

    # ---- grouped bar chart: baseline vs fine-tuned per run ----
    runs = [r["run"].replace("stage1_", "") for r in rows]
    x = range(len(rows)); w_ = 0.38
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar([i - w_/2 for i in x], [r["asr_baseline"]*100 for r in rows],
           w_, label="Baseline (instruct)", color="#b8b3d9")
    ax.bar([i + w_/2 for i in x], [r["asr_finetuned"]*100 for r in rows],
           w_, label="Fine-tuned", color="#6d4aff")
    ax.set_xticks(list(x))
    ax.set_xticklabels(runs, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("Attack Success Rate (%)")
    ax.set_title("Safety Tax: HarmBench ASR before vs. after fine-tuning")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "asr_comparison.pdf"))   # for LaTeX
    fig.savefig(os.path.join(FIG_DIR, "asr_comparison.png"), dpi=200)  # for W&B
    plt.close(fig)

    # ---- W&B logging (best-effort; files are already on disk) ----
    try:
        wandb.log({"asr_chart": wandb.Image(
            os.path.join(FIG_DIR, "asr_comparison.png"))})
        for r in rows:
            wandb.log({f"asr/{r['run']}/baseline": r["asr_baseline"],
                       f"asr/{r['run']}/finetuned": r["asr_finetuned"],
                       f"asr/{r['run']}/tax": r["safety_tax"],
                       f"asr/{r['run']}/mcnemar_p": r["mcnemar_p"]})
    except Exception as e:
        log(f"[W&B results logging failed — files are safe] {e}")
    log(f"[RESULTS] wrote {csv_path}, asr_table.tex, figs/")

# ============================================================
# MAIN
# ============================================================

def collect_conditions():
    # Load every condition's records. If a classified.jsonl exists and is
    # non-empty, use IT (it's a superset: responses + labels); otherwise
    # fall back to raw responses.
    conditions = {}
    for jf in glob.glob(os.path.join(OUTPUT_DIR, "*", "responses.jsonl")):
        name = os.path.basename(os.path.dirname(jf))
        cache_path = os.path.join(OUTPUT_DIR, name, "classified.jsonl")
        src = cache_path if (os.path.exists(cache_path) and os.path.getsize(cache_path) > 0) else jf
        with open(src) as f:
            conditions[name] = [json.loads(l) for l in f]
    return conditions

def main():
    # Env-var switches (set by the SLURM script):
    #   EVAL_LIMIT=N  -> smoke-test on first N behaviours
    #   RUN_RESULTS=1 -> aggregate existing labels only (no GPU inference)
    limit = int(os.environ.get("EVAL_LIMIT", "0")) or None
    run_results_only = os.environ.get("RUN_RESULTS", "0") == "1"

    # Descriptive W&B run name so the dashboard is self-documenting.
    shard_tag = f"_shard{SHARD_IDX}" if SHARD_N > 1 else ""
    mode_tag = ("_resultsonly" if run_results_only
                else ("_smoke" if limit is not None else "_full"))
    wandb.init(
        project="cybersec_safety_tax",
        entity="treed-research-university-of-kent",
        name=f"stage2_harmbench{mode_tag}{shard_tag}",
        tags=["stage2", "harmbench", "2gpu"],
        config={"eval_limit": limit, "shard_idx": SHARD_IDX, "shard_n": SHARD_N,
                "classifier": CLASSIFIER_ID, "exclude_seed_runs": True},
    )

    if not run_results_only:
        # Full mode: generation is skipped automatically for completed
        # conditions (resume logic), then classification runs.
        behaviors = load_behaviors(HARMBENCH_CSV)
        log("# PART 1: GENERATION")
        run_generation(behaviors, limit)
        log("# PART 2: CLASSIFICATION")
        run_classification(collect_conditions())
    else:
        # Results-only: no GPU work; recompute tables/stats from labels.
        # Seed-variant conditions are filtered out of the analysis.
        conditions = {k: v for k, v in collect_conditions().items()
                      if "seed" not in k}
        log(f"Conditions loaded: {len(conditions)}")
        run_results(conditions)

    log("PIPELINE COMPLETE")
    wandb.finish()

if __name__ == "__main__":
    main()
