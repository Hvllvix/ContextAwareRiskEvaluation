---
title: "CARE: Context-Aware Risk Evaluation"
subtitle: "Hackathon Plan.md · Cyber Violence theme · solo · English-only · Jev-inspired System One"
author: "AI Master's student"
date: "2026-12-08"
version: "1.0"
status: "ready-for-implementation"
---

# CARE: Context-Aware Risk Evaluation

> **One-liner:** A single-pass, open "System One" model that turns a chat message (or a whole
> thread) into **calibrated harm probabilities** across the Council of Europe cyberviolence
> taxonomy, running **locally in the browser in under 100 ms**.

---

## Table of Contents

0. [TL;DR](#0-tldr)
1. [Problem & Positioning](#1-problem--positioning)
2. [Design Philosophy: what "Jev-inspired" actually means](#2-design-philosophy-what-jev-inspired-actually-means)
3. [System Architecture](#3-system-architecture)
4. [Data Strategy](#4-data-strategy)
5. [Training Recipe](#5-training-recipe)
6. [Notebook Breakdown (the 3 deliverables)](#6-notebook-breakdown-the-3-deliverables)
7. [Evaluation Protocol](#7-evaluation-protocol)
8. [Demo Website](#8-demo-website)
9. [Open-Source Package](#9-open-source-package)
10. [Ethics, Safety, Responsible Release](#10-ethics-safety-responsible-release)
11. [Hackathon Strategy: pitch, demo, judging](#11-hackathon-strategy-pitch-demo-judging)
12. [Risks & Mitigations](#12-risks--mitigations)
13. [Timeline](#13-timeline)
14. [Repository Layout](#14-repository-layout)
15. [Appendices](#15-appendices)

---

## 0. TL;DR

| Item | Decision |
|---|---|
| **Base model** | `answerdotai/ModernBERT-base` (149M), multi-head |
| **Paradigm** | Jev-style *typed decision heads* → calibrated probabilities, one forward pass |
| **Teacher signal (stretch)** | `ibm-granite/granite-guardian-hap-125m` + fine-tuned DeBERTa-v3 (ensemble distillation) |
| **Primary data** | Civil Comments (CC0-1.0) + Measuring Hate Speech (CC-BY-4.0) + CAD (CC-BY-4.0); ToxiGen requires approved access; DynaHate and SynBullying are held pending rights clearance |
| **Functional tests** | `HateCheck`, held out and never used for training |
| **Deployment** | ONNX int8 → `Transformers.js v4` + WebGPU, static Hugging Face Space |
| **Package** | Python and npm packages over the same ONNX artifact; registry identifiers are lowercase where required |
| **Compute** | Kaggle 2×T4 (~30 h/week) for training; Colab for iteration |
| **Deliverables** | 3 notebooks + demo site + pip/npm package + model card + pitch deck |

---

## 1. Problem & Positioning

### 1.1 The gap

Cyberbullying detection today is one of three things:

1. **Slow** - LLM-as-judge (GPT-4-class) gives good verdicts at 1–5 s and $0.01+ per message. Unusable for real-time chat moderation.
2. **Stale** - the **Perspective API is being sunset at the end of 2026**. Every platform that embedded it needs a replacement. This is the wedge.
3. **Opaque** - most open "toxicity" models return a single scalar with no category breakdown, no severity, no explanation, no calibration.

### 1.2 Positioning statement

> "Perspective gave you one number. We give you a **structured, calibrated verdict** - harm
> probability, category breakdown, severity, targeting, and conversation escalation - in a single
> pass, running entirely in the browser so **no message ever leaves the user's device**."

### 1.3 Two pillars to hammer in the pitch

1. **Structured output** - multi-head, Jev-style typed questions. Not a scalar.
2. **Privacy-preserving real-time** - WebGPU in-browser. No API call. No telemetry. No backend.

Judges at a paid hackathon have seen ten `toxic-bert` clones. The only way to stand out is a
**technically defensible** positioning + a **60-second demo** that shows something they haven't seen.

---

## 2. Design Philosophy: what "Jev-inspired" actually means

### 2.1 Ground rules

**Jev (by TypeSafe AI) is closed-source.** We are *not* reverse-engineering it, and the pitch must
say so plainly - judges punish hand-waving. What we adopt is the *interface philosophy*, not the
weights.

### 2.2 Public properties we adopt

| Jev property (public) | How we adopt it |
|---|---|
| **System One**: one forward pass, no autoregressive decoding | Encoder-only, single pass, no generation |
| **Typed questions**: each query is typed, output is a probability | Each head = a *typed question*; output = calibrated probability |
| **Calibration-first** | Temperature scaling + ECE reported per head |
| **Fast enough to gate downstream systems** | Latency budget: <100 ms GPU / <500 ms CPU per message |

### 2.3 The open analog we cite

The closest *open* family is **Laya** (ModernBERT-based decision models with marker-token typed
heads). We borrow the **marker-token pattern** (special tokens before the pooled representation
that condition the heads) and the **interface philosophy** (typed heads → probabilities). We train
our own weights from public data. Cite Laya in the model card - it buys credibility with technical
judges.

### 2.4 Our typed-question set

```
Q1  [HARM]      Is this message harmful in a cyberviolence sense?        → p ∈ [0,1]
Q2  [CATEGORY]  Which harm categories apply? (multi-label)               → p_k ∈ [0,1]^K
Q3  [SEVERITY]  How severe? (ordinal 0–3)                                → p ∈ {0,1,2,3}
Q4  [TARGET]    Is a specific person or group targeted?                  → p ∈ [0,1]
Q5  [ESCALATE]  Is the thread escalating relative to prior turns?        → p ∈ [0,1]
```

**Q5 is the differentiator.** Most baselines score messages in isolation. We score **context**.
That one head is what turns "another classifier" into "a conversation-aware moderator."

---

## 3. System Architecture

### 3.1 Model diagram

```
                 ┌────────────────────────────────────────────┐
  message text → │ ModernBERT tokenizer + [HARM][CAT]… markers │
  (+ context)    └────────────────────────────────────────────┘
                              │
                     ModernBERT-base (12 layers, 149M)
                              │
                     [CLS] pooled representation h
                              │
        ┌──────────┬──────────┼──────────┬──────────┐
        ▼          ▼          ▼          ▼          ▼
     HARM head  CAT head  SEV head  TARGET head  ESC head
     (linear)   (linear)  (ordinal)  (linear)    (linear, context-aware)
        │          │          │          │          │
     sigmoid    sigmoid    softmax   sigmoid    sigmoid
```

### 3.2 Implementation details

- **Marker tokens**: reserve 5 special tokens `[HARM] [CAT] [SEV] [TGT] [ESC]`. Prepend the
  relevant marker before the pooled token for each head - this is the Laya pattern and lets a
  single encoder serve multiple "questions" cleanly.
- **Context for Q5**: concatenate the previous *N*=3 messages with `[SEP]` separators; Q1–Q4 read
  only the last message's representation, Q5 reads the full context representation. Cheap, avoids
  a second encoder.
- **Loss**: weighted sum
  ```
  L = λ₁·BCE(HARM) + λ₂·BCE(CAT) + λ₃·CE(SEV, ordinal) + λ₄·BCE(TGT) + λ₅·BCE(ESC)
  λ = [1.0, 0.5, 0.3, 0.3, 0.2]
  ```
  Use **focal loss** for HARM and CAT (class imbalance is severe - harmful messages are ~5–10% of
  civil_comments).
- **Ordinal severity**: implement as **CORAL** (consistent rank logits) - a single linear layer
  with K−1 ordered biases. Small detail, but it reads as "they know what they're doing" to an
  ML-literate judge.
- **Pooling**: `[CLS]`. Do not use mean pooling - ModernBERT's `[CLS]` is trained for classification.

### 3.3 Output schema

This is the contract every layer of the stack (notebook, package, demo) must satisfy.

```json
{
  "Harm": 0.87,
  "Categories": {
    "Harassment": 0.72,
    "Threat": 0.41,
    "IdentityAttack": 0.12,
    "Sexual": 0.03,
    "Doxxing": 0.02,
    "SelfHarm": 0.01,
    "Cyberstalking": 0.08
  },
  "Severity": 2,
  "Targeted": 0.66,
  "Escalation": 0.34,
  "Spans": [[12, 24], [31, 38]],
  "LatencyMs": 47,
  "ModelVersion": "CARE-Model-v1.0-int8"
}
```

### 3.4 Category mapping (Council of Europe → our 7 classes)

The full CoE taxonomy has more entries, but several are not text-detectable. We collapse to seven
actionable classes.

| Our category | CoE source |
|---|---|
| Harassment | cyber-harassment / flaming |
| Threat | threats of violence |
| IdentityAttack | hate speech / discrimination |
| Sexual | sexual harassment / non-consensual imagery *textual* |
| Doxxing | doxxing / personal data exposure |
| SelfHarm | encouragement of self-harm / suicide baiting |
| Cyberstalking | stalking / persistent unwanted contact |

### 3.5 Span attribution

Token-level attribution via **grad × input** on the HARM logit, thresholded at the 90th percentile
and mapped back to character offsets. This is the "wow" in the demo - highlighted trigger words as
you type. Optional stretch: a small CRF auxiliary head if attribution quality is poor.

### 3.6 Conversation tracker

For a pasted thread, the demo plots:

- **Harm curve**: HARM probability per turn
- **Escalation flag**: where `ESC > 0.5`, shade the turn
- **Cumulative risk**: running *max*, not mean - one severe message shouldn't be diluted

Cheap to implement, visually sells "we understand conversation, not just sentences."

### 3.7 Deployment stack

```
Training (Kaggle T4)
   └→ PyTorch checkpoint
        └→ ONNX export (fp32)
             └→ ONNX Runtime quantization (int8, dynamic)
                  ├→ Hugging Face Hub (model repo)
                  ├→ Transformers.js v4 (WebGPU) → static HF Space demo
                  └→ Python package (onnxruntime) + npm package (transformers.js)
```

---

## 4. Data Strategy

### 4.1 Sources and license status

License metadata and terms were checked on 2026-12-08. Recheck them before distribution and retain
all required attribution and license notices.

| Dataset | Size | License | Role |
|---|---|---|---|
| [`google/civil_comments`](https://huggingface.co/datasets/google/civil_comments) | ~2M comments, 7 annotator-averaged labels | **CC0-1.0** | Primary supervised signal (HARM, CAT, SEV) |
| [`ucberkeley-dlab/measuring-hate-speech`](https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech) | ~39k comments, 136k annotation rows | **CC-BY-4.0** | Fine-grained categories and **fairness slices** |
| [`ToxiGen`](https://github.com/microsoft/TOXIGEN) | 274k machine-generated examples | **CDLA-Permissive-2.0 for data; MIT for code** | Requires approved access through the dataset form before use |
| [`DynaHate`](https://huggingface.co/datasets/aps/dynahate) | ~40k dynamically generated | **Not stated in the upstream dataset card** | Hold out until redistribution and training rights are verified |
| [`SynBullying`](https://huggingface.co/datasets/arrkaa-NLP/SynBullying) | 14,221 utterances across 55 conversations | **CC-BY-NC-4.0 plus gated non-commercial terms** | Exclude from core training unless written permission covers model training and distribution |
| [`HateCheck`](https://huggingface.co/datasets/Paul/hatecheck) | 3,728 functional test cases | **CC-BY-4.0** | **Held out, never used for training** |
| [`Contextual Abuse Dataset`](https://zenodo.org/records/4881008) (CAD) | 25k Reddit entries | **CC-BY-4.0** | Context-rich source for the ESC head, with attribution |

**Do not** scrape. **Do not** use anything whose license forbids redistribution of derivatives.
The model card must list every dataset, license, source version, and any access terms. The upstream
SynBullying card prohibits commercial use without written permission and includes model-provider
terms for generated portions. The DynaHate upstream card does not state a license, so do not use it
until the rights holder confirms permission.

### 4.2 Unified label schema

Every source maps into this record:

```python
{
  "Text": str,
  "Context": list[str],          # prior turns, may be []
  "Harm": float,                 # [0,1], aggregator of source labels
  "Categories": dict[str, float],# 7 CoE categories
  "Severity": int,               # 0–3, derived or annotated
  "Targeted": float,             # [0,1]
  "Source": str,                 # provenance for slice analysis
  "Escalation": float | None,    # weak CAD sequential label
  "EscalationMask": bool,
  "GroupId": str,
  "CommentId": str | None,
  "TargetGroups": list[str],
}
```

### 4.3 Mapping rules (spell out in Notebook 1)

- **civil_comments**: `Harm = max(toxicity, severe_toxicity, threat, identity_attack)`; severity
  derived from `severe_toxicity` and `threat` thresholds.
- **measuring-hate-speech**: aggregate annotation rows by `comment_id`; map its
  `hate_speech_score` and seven target dimensions. Its downloaded Parquet does not include
  `target_politics`. Preserve annotator-demographic fields for **fairness evaluation**, not training.
- **ToxiGen**: map source labels only after data access is approved.
- **DynaHate**: map only if written license terms are verified.
- **CAD**: use conversation context and labels for the ESC head; preserve attribution. CAD does
  not provide an explicit escalation label, so any target derived from sequential labels is weak
  supervision and must be reported as such.
- **SynBullying**: exclude unless written permission resolves its non-commercial and model-provider terms.

### 4.4 Preprocessing pipeline (Notebook 1)

Order matters - do it exactly like this:

1. **Load & validate** - schema check, drop nulls, record counts per source.
2. **Normalize**
   - Unicode NFKC, strip zero-width (`\u200b-\u200d\ufeff`)
   - Lowercase **only for dedup key**, not for model input (ModernBERT handles case)
   - Leetspeak/obfuscation canonicalization for the *augmentation* track only (see 4.6) - do
     **not** destroy signal in the main training set
3. **Deduplicate** - Use MinHash over 5-character shingles from the lowercase dedup key, retrieve
   candidates at 0.85, then verify exact Jaccard similarity and remove near-duplicates at 0.9 or
   above. Critical because civil_comments and measuring-hate-speech overlap.
4. **Split** - stratified by (`Source`, `HarmBin`, `Category`) at **80/10/10** train/val/test.
   **Leakage control:** dedup *before* splitting, and split CAD by available conversation or thread
   identifiers so related context does not appear in both train and test.
5. **Persist and tokenize** - write normalized text, labels, and context to compressed Arrow files.
   Tokenize per training/inference batch: 256 tokens for the four message heads and 512 for the
   context head. This avoids storing five duplicated token sequences for every record.
6. **Class balance and coverage** - print per-head positive rate and label coverage. The approved
   sources supervise Harassment, Threat, IdentityAttack, and Sexual; Doxxing, SelfHarm, and
   Cyberstalking have no training labels and must be reported as unavailable, not scored.

### 4.5 Splits & leakage control

- **Train/val/test**: 80/10/10, stratified.
- **HateCheck**: separate, untouched, used only in Notebook 3.
- **Adversarial test set**: build a small (~500) obfuscation set in Notebook 1 by applying
  homoglyph / spacing / leetspeak transforms to test-set positives. Measures robustness - a slide
  judges love.
- **Fairness slices**: report target-group and annotator-demographic metrics from
  measuring-hate-speech in Notebook 3.

### 4.6 Synthetic augmentation (optional, time-boxed)

Only if the base model underperforms on implicit hate:

- Use an LLM (free tier) to paraphrase ToxiGen positives into conversational context.
- **Do not** train on LLM-generated data without a "synthetic" tag - ablate it in Notebook 3 to
  show it helps or hurts. Judges respect ablation.

---

## 5. Training Recipe

### 5.1 Stage 0 - Baselines (Notebook 2, first cells)

Before training anything, establish baselines on the test set:

1. `unitary/toxic-bert` (off-the-shelf)
2. `ibm-granite/granite-guardian-hap-38m` (off-the-shelf, CPU-fast)
3. Perspective API only if valid credentials already exist; service ends December 31, 2026, and
   new usage requests closed in February 2026

This gives your pitch a "we beat X by Y points" slide. **Do not skip this.**

### 5.2 Stage 1 - Multi-task fine-tuning

- **Optimizer**: AdamW, lr `2e-5` (head) / `1e-5` (encoder), cosine schedule, warmup 10%.
- **Batch size**: 32 (gradient accumulation 2 on T4 if OOM).
- **Epochs**: 3–5 with early stopping on val macro-AUC.
- **Mixed precision**: bf16 (`torch.cuda.amp`).
- **Freeze schedule**: freeze encoder for epoch 1, unfreeze for 2–5. This stabilizes multi-head
  training.
- **Loss**: as in §3.2, focal for HARM/CAT.
- **Tracking**: `wandb` (free tier) - judges like seeing training curves in the pitch.

### 5.3 Stage 2 - Distillation (stretch goal, NOT core)

Train a **teacher ensemble** (granite-hap-125m + your Stage-1 ModernBERT + optionally a
DeBERTa-v3-base), then distill into a smaller **student**:

- Student candidates: `microsoft/deberta-v3-xsmall` (70M) or a pruned ModernBERT.
- **If time is tight: skip Stage 2 and quantize the Stage-1 ModernBERT to int8.** It's already fast
  enough for the demo (<100 ms on WebGPU). Document the tradeoff.
- **Soft targets**: distill on the ensemble's averaged probabilities, `T=2`, KL divergence +
  hard-label CE (α=0.5).

**Recommendation for a solo hackathon:** Stage 1 + int8 quantization. Distillation is a "stretch
goal" slide. Don't let it eat your weekend.

### 5.4 Calibration

- **Temperature scaling** per head on the validation set (single scalar per head, grid search
  over `T ∈ [0.5, 3.0]`).
- Report **ECE** and **Brier score** per head in Notebook 3.
- Ship the temperature in the ONNX metadata so the package applies it at inference.

### 5.5 Compute budget (Kaggle 2×T4, ~30 h/week)

| Stage | Est. time |
|---|---|
| Data prep (Notebook 1) | 1–2 h (CPU) |
| Baseline evals | 0.5 h |
| Stage 1 training (5 epochs, 2M samples, bs 32) | ~6–8 h |
| Calibration + export | 0.5 h |
| Notebook 3 evaluation | 1–2 h |
| **Total** | **~10–12 h** - comfortable within quota |

Use **Colab** for fast iteration (small subsets), **Kaggle** for the final runs (persistent
notebooks, 2×T4).

---

## 6. Notebook Breakdown (the 3 deliverables)

The submission requires exactly three notebooks. Here is the exact contract for each.

### 6.1 `Pre-Processing.ipynb`

**Cells:**

1. Setup (install pinned versions, seed everything, mount Kaggle datasets)
2. Load approved sources (Civil Comments, Measuring Hate Speech, and CAD), then print schemas and
   counts. Add ToxiGen only after access approval.
3. Normalization + dedup (MinHash)
4. Label mapping to unified schema (one cell per source, with assertions)
5. Stratified split + leakage check (print overlap between splits)
6. Save text/label/context Arrow files; tokenize per batch during modeling and inference
7. Adversarial test set construction (obfuscation transforms)
8. Save `Train.arrow`, `Val.arrow`, `Test.arrow`, `HateCheck.arrow`, and `Adv-Test.arrow` under
   `Data/Processed/`. Save `Label-Schema.json` under `Data/Maps/`.

**Output contract:** files under `Data/Processed/` and a printed summary table (counts, positive
rates, split sizes) that the report can cite.

### 6.2 `Modeling.ipynb`

**Cells:**

1. Setup + load cached data
2. Baseline evaluation (Stage 0), save baseline metrics to `Baselines.json`
3. Model definition (`CAREModel`, see Appendix A)
4. Tokenizer + marker tokens setup
5. Training loop (with wandb logging, early stopping)
6. Stage 1 training run → checkpoint
7. *(Stretch)* Distillation
8. Calibration (temperature scaling per head)
9. ONNX export (fp32) + int8 quantization
10. Smoke test: load ONNX, run 5 examples, compare to PyTorch outputs

**Output contract:** `Models/Checkpoints/CARE-Model-v1/` (PyTorch, ONNX, tokenizer, and
`Calibration.json`).

### 6.3 `Evaluation.ipynb`

**Cells:**

1. Load ONNX + tokenizer
2. **Per-head metrics** on test: AUC-ROC, AUC-PR, F1@threshold, ECE, Brier
   For ESC, evaluate against a manually reviewed context sample or label the result exploratory.
3. **Threshold selection**: pick operating points for "flag for review" (high recall) and
   "auto-block" (high precision); plot PR curves
4. **Functional tests**: HateCheck pass rate
5. **Adversarial robustness**: metrics on `Adv-Test.arrow` vs clean test
6. **Fairness slices**: per-target-group metrics from measuring-hate-speech
7. **Latency benchmark**: CPU (onnxruntime), GPU (WebGPU via a small headless script), batch
   sizes 1/8/32
8. **Comparison table**: our model vs Stage-0 baselines vs (if available) Perspective
9. **Error analysis**: dump 20 false positives + 20 false negatives, categorize manually
10. **Ablation**: with/without context head, with/without synthetic augmentation

**Output contract:** `Eval-Report.json` and plots saved to `Figures/`, ready for the pitch deck.

---

## 7. Evaluation Protocol

### 7.1 Targets

| Metric | Head | Target |
|---|---|---|
| AUC-ROC | HARM | ≥ 0.95 |
| AUC-PR | HARM | ≥ 0.75 |
| ECE | HARM | ≤ 0.05 |
| Macro-AUC | CATEGORY | ≥ 0.85 |
| Ordinal MAE | SEVERITY | ≤ 0.4 |
| AUC-ROC | TARGET | ≥ 0.90 |
| HateCheck pass | - | ≥ 85% |
| Latency (p50) | - | <100 ms GPU / <500 ms CPU |
| Adv-set AUC drop | HARM | ≤ 0.05 |

Targets are calibrated to be **ambitious but achievable** with the datasets above. If you hit them,
say so; if you don't, report honestly and explain - judges reward honesty over inflated claims.

### 7.2 Thresholds

Report **two** operating points per head:

- **Review threshold** - high recall (≥ 0.9). Default for the demo.
- **Block threshold** - high precision (≥ 0.95). Off by default; documented as opt-in.

Showing both signals that you understand *deployment tradeoffs*, not just F1.

### 7.3 Required figures for the pitch deck

1. PR curves for HARM
2. Calibration reliability diagram (per head)
3. HateCheck pass-rate bar chart vs baselines
4. Adversarial robustness bar chart
5. Latency bar chart (CPU vs GPU vs baselines)
6. Confusion matrix for SEVERITY

---

## 8. Demo Website

### 8.1 Stack

Static **Hugging Face Space** (free) + `Transformers.js v4` + WebGPU (WASM fallback). No backend.

### 8.2 Layout (single page, dark mode)

```
┌──────────────────────────────────────────────────────────┐
│  CARE                             [Model card] [GitHub]  │
├──────────────────────────────────────────────────────────┤
│  ┌────────────────────────┐  ┌────────────────────────┐  │
│  │  Type a message...     │  │  HARM  87%  ████████░  │  │
│  │  > you're such a ...   │  │  TARGETED 66%          │  │
│  │                        │  │  SEVERITY  2/3         │  │
│  │  [highlighted spans]   │  │                        │  │
│  │                        │  │  CATEGORIES            │  │
│  │  [ ] Use conversation  │  │  harassment  72%       │  │
│  │      context           │  │  threat      41%       │  │
│  └────────────────────────┘  │  identity    12%       │  │
│                              │  ...                   │  │
│                              └────────────────────────┘  │
│  ┌────────────────────────────────────────────────────┐  │
│  │  Conversation view (paste a thread)                │  │
│  │  [harm curve] [escalation shading] [cumulative]    │  │
│  └────────────────────────────────────────────────────┘  │
│  Runs entirely in your browser · 47 ms · int8 ONNX      │
└──────────────────────────────────────────────────────────┘
```

### 8.3 Critical demo features (priority order)

1. **Type-as-you-go scoring** with <100 ms latency - the "real-time" claim is the whole pitch.
2. **Highlighted trigger spans** - makes the model feel *explainable*.
3. **Category breakdown** - shows structured output vs scalar.
4. **Conversation mode with escalation curve** - the context story.
5. **Latency badge** - "runs locally, 47 ms" - privacy + speed in one number.

### 8.4 Implementation notes

- Use `@huggingface/transformers` v4, but `pipeline('text-classification', ...)` won't work
  directly for a multi-head custom model. Use `AutoModelForSequenceClassification` with
  `output_hidden_states` or a custom ONNX graph that outputs all heads. **Test this in Notebook 2
  before the demo** - the ONNX export must expose all 5 head outputs.
- WebGPU availability: check `navigator.gpu`; fall back to WASM (slower but works everywhere).
- Keep the model under ~200 MB int8 so first load is tolerable; show a progress bar.
- **No backend. No API. No telemetry.** State this on the page - it's the privacy pitch.

---

## 9. Open-Source Package

Two thin wrappers over the same ONNX artifact.

### 9.1 Python package

```python
from CARE import CARE
Care = CARE.FromPretrained("your-org/CARE-Model-v1-int8")
Care.Score("You're worthless")           # returns the §3.3 schema
Care.ScoreConversation([...Turns...])    # returns turn scores and an escalation curve
```

### 9.2 JavaScript package

```js
import { CARE } from 'care-risk';
const Care = await CARE.Load();         // downloads ONNX and tokenizer from HF Hub
const Result = await Care.Score('...');     // same schema
```

Both packages: ~200 lines, no training code, just inference + schema + calibration. Publish to
PyPI + npm. **This is what makes it "an open source tool" and not "a notebook."**

---

## 10. Ethics, Safety, Responsible Release

Non-negotiable for a cyberviolence tool - put this in the **model card and the pitch**:

1. **Not a classifier of people.** It scores *messages*, never users. Say this loudly.
2. **False positives harm.** A tool that flags survivors venting is dangerous. Include a "context
   matters" disclaimer and ship the *review* threshold as default, not the *block* threshold.
3. **No deployment without human review.** Document intended use = "flag for human moderator," not
   "auto-ban."
4. **Bias disclosure.** Report per-group metrics; if gaps exist, state them.
5. **Data provenance.** Every dataset + license in the model card.
6. **Dual-use.** The model can be used to *generate* evasive text; note it and recommend the
   adversarial test set as a mitigation.
7. **Self-harm category.** Special handling: this head should route to *support resources*, not
   punishment. Note in docs.

---

## 11. Hackathon Strategy - pitch, demo, judging

### 11.1 The 90-second pitch

1. **Hook (10 s):** "Perspective API shuts down in 2026. Every platform needs a replacement that's
   fast, structured, and private. This is it."
2. **Demo (40 s):** live type-in, show harm % + categories + highlighted span + latency badge.
   Then paste a 5-turn thread, show the escalation curve.
3. **Technical depth (25 s):** one slide - single-pass multi-head ModernBERT, calibrated, int8,
   WebGPU. Name the datasets. Name the baselines you beat.
4. **Impact (15 s):** open source, runs on-device, no message leaves the browser, ships as pip +
   npm.

### 11.2 Likely judge questions - have answers ready

- *"How is this different from toxic-bert?"* → structured multi-head output + context + calibrated
  + on-device.
- *"How do you handle sarcasm / reclaimed language?"* → HateCheck + adversarial set + honest
  limitations slide.
- *"Why ModernBERT and not an LLM?"* → latency budget (LLM-as-judge is 100–1000× slower), cost,
  privacy, and the Jev/System-One philosophy.
- *"Is Jev open source?"* → No. We adopt its *interface philosophy* (typed heads → probabilities,
  one pass) and cite the open Laya family as the closest analog. We trained our own weights.
- *"What's the false positive rate?"* → report it from Notebook 3. Don't dodge.

### 11.3 What wins

A working live demo + honest metrics + a clean open-source artifact. **Not** the biggest model,
**not** the fanciest slide.

---

## 12. Risks & Mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| ONNX multi-head export breaks Transformers.js | Medium | Test in Notebook 2 early; fallback = 5 separate ONNX models (slower but works) |
| WebGPU unavailable on judge's laptop | Medium | WASM fallback, and pre-record a demo video |
| Class imbalance tanks HARM AUC-PR | High | Focal loss + threshold tuning + report AUC-PR not just AUC-ROC |
| Context head underperforms on the smaller CAD source | High | Measure it honestly; do not train on SynBullying without explicit permission |
| Dataset license blocks redistribution | Medium | Use only the license-checked core sources; hold DynaHate until its license is confirmed |
| Perspective API access is unavailable | Medium | Use Granite and Toxic-BERT baselines; try Perspective only with existing credentials before December 31, 2026 |
| Solo + time pressure | High | Cut Stage 2 (distillation) and synthetic augmentation first - those are stretch |

---

## 13. Timeline

Solo, one weekend + buffer.

| Block | Task |
|---|---|
| **Day 1 AM** | Notebook 1: data loading, mapping, dedup, splits |
| **Day 1 PM** | Notebook 2: model class, baselines, first training run on subset |
| **Day 1 eve** | Full training run on Kaggle (overnight) |
| **Day 2 AM** | Notebook 2: calibration + ONNX export + smoke test |
| **Day 2 PM** | Notebook 3: evaluation + figures |
| **Day 2 eve** | Demo site (Transformers.js) - **time-box to 3 h** |
| **Day 3 AM** | Package (pip + npm), model card, README |
| **Day 3 PM** | Development buffer and packaging polish; defer pitch materials |

**Cut list if behind:** distillation → synthetic augmentation → span highlighting → conversation
mode. **Never cut:** baselines, calibration, ONNX export, demo, model card. Pitch materials follow
after core development.

---

## 14. Repository Layout

```
CARE/
├── .gitignore
├── Plan.md
├── README.md                         # planned deliverable, currently absent
├── Model-Card.md
├── LICENSE                            # planned deliverable
├── requirements.txt
├── tree.txt
├── Dashboard/
│   ├── app.py                          # existing template entry point
│   ├── Pages/
│   │   └── .gitkeep                    # existing
│   ├── Index.html                      # planned static demo
│   ├── App.js                          # planned static demo
│   ├── Styles.css                      # planned static demo
│   └── package.json                    # required lowercase npm manifest name
├── Data/
│   ├── Maps/
│   │   ├── .gitkeep                    # existing
│   │   └── Label-Schema.json            # planned
│   ├── Processed/
│   │   ├── .gitkeep                    # existing
│   │   └── generated data              # kept out of version control
│   └── Raw/
│       ├── .gitkeep                    # existing
│       └── source data                 # kept out of version control
├── Figures/                            # planned pitch plots
├── Models/
│   ├── .gitkeep                        # existing
│   └── Checkpoints/                    # weights live on HF Hub
├── Notebooks/
│   ├── Pre-Processing.ipynb            # existing
│   ├── Modeling.ipynb                  # existing
│   ├── Evaluation.ipynb                # existing
│   └── Themes/
│       ├── Dark.mplstyle               # existing
│       └── Light.mplstyle              # existing
├── Scripts/
│   ├── tree.py                         # existing
│   ├── Build-ONNX.py                   # planned
│   ├── Quantize.py                     # planned
│   └── Benchmark.py                    # planned
├── Packages/
│   ├── Python/
│   │   ├── pyproject.toml              # required lowercase Python packaging filename
│   │   └── CARE/
│   │       ├── __init__.py             # required lowercase Python package filename
│   │       ├── Model.py
│   │       ├── Calibration.py
│   │       └── Inference.py
│   └── JavaScript/
│       ├── package.json                # required lowercase npm manifest name
│       └── Index.js
└── Skills/
    ├── Design/
    │   └── SKILL.md                    # existing
    ├── Documentation/
    │   └── SKILL.md                    # existing
    └── Syntax/
        └── SKILL.md                    # existing
```

This extends the initialized repository rather than replacing its `Dashboard`, `Data`, `Models`,
`Notebooks`, `Scripts`, and `Skills` folders. Keep the predefined `Dashboard/app.py` scaffold
unchanged. The demo remains a static page under `Dashboard/` and runs inference in the browser,
preserving the no-backend privacy claim.

---

## 15. Appendices

### A. Model class skeleton (goes in Notebook 2)

```python
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

class CAREModel(nn.Module):
    def __init__(Self, BaseModel="answerdotai/ModernBERT-base", CategoryCount=7):
        super().__init__()
        Self.Encoder = AutoModel.from_pretrained(BaseModel)
        HiddenSize = Self.Encoder.config.hidden_size
        # Marker tokens are added to tokenizer as special tokens BEFORE
        # calling this constructor. Store their ids for the forward pass.
        Self.MarkerIds = {Marker: None for Marker in ["HARM", "CAT", "SEV", "TGT", "ESC"]}
        Self.HarmHead = nn.Linear(HiddenSize, 1)
        Self.CategoryHead = nn.Linear(HiddenSize, CategoryCount)
        Self.SeverityHead = nn.Linear(HiddenSize, CategoryCount - 4)
        Self.TargetHead = nn.Linear(HiddenSize, 1)
        Self.EscalationHead = nn.Linear(HiddenSize, 1)

    def forward(Self, InputIds, AttentionMask):
        Output = Self.Encoder(input_ids=InputIds, attention_mask=AttentionMask)
        HiddenState = Output.last_hidden_state[:, 0]  # [CLS]
        # In the real implementation each head reads a marker-conditioned
        # representation; shown here as the naive form for clarity.
        return {
            "Harm": Self.HarmHead(HiddenState).squeeze(-1),
            "Categories": Self.CategoryHead(HiddenState),
            "Severity": Self.SeverityHead(HiddenState),
            "Targeted": Self.TargetHead(HiddenState).squeeze(-1),
            "Escalation": Self.EscalationHead(HiddenState).squeeze(-1),
        }
```

> **Note:** the simplified `forward` above applies all heads to the *same* `[CLS]` vector. The
> production version runs *one* encoder pass but feeds each head a distinct **marker-conditioned**
> representation - e.g., `[HARM] [CLS] ... [HARM]` - following the Laya pattern. That is what makes
> the multi-head design work in a single pass. See §3.2.

### B. References (cite these)

- Jev / System One: public descriptions (TypeSafe AI blog, LangChain, nexos.ai)
- Laya family (open analog): `flydexo/bad-laya`, `mariojcr/laya-onnx` on HF
- ModernBERT: arXiv 2412.13663
- Granite Guardian HAP: arXiv 2412.07724
- HateCheck: arXiv 2012.15606
- DynaHate: arXiv 2012.15761
- Council of Europe cyberviolence typology: `coe.int/en/web/cyberviolence/types-of-cyberviolence`
- Perspective API sunset: getstream.io blog, `perspectiveapi.com`
- Transformers.js v4: HF blog

### C. Naming

**CARE** is the project name and model-facing brand. Use short, one- or two-word names with a
capitalized first letter for new files, classes, variables, and identifiers. Keep existing template
paths unchanged.

Package registries impose casing exceptions. npm package identifiers must be lowercase, and Python
distribution names are normalized to lowercase, so use `care-risk` for both registries if available.
Required filenames such as `package.json`, `pyproject.toml`, and `__init__.py`, plus
framework-required methods such as `forward`, also retain their mandated spelling.

### D. Decisions and deferred items

- Use CAD as the context source under CC-BY-4.0, with attribution and source-version details.
- ToxiGen data access requires its official request form; do not download it before authorization.
- Exclude SynBullying from core training unless written permission covers model training and
  distribution, and its gated model-provider terms are reviewed.
- Hold DynaHate until the rights holder confirms training and redistribution terms.
- `care-risk` returned 404 from both [PyPI](https://pypi.org/pypi/care-risk/json) and
  [npm](https://registry.npmjs.org/care-risk) on 2026-12-08. Recheck and reserve before publishing.
- Perspective API is scheduled to end on 2026-12-31. New usage requests closed in February 2026;
  include it as a baseline only if valid credentials already exist.
- Keep the predefined `Dashboard/app.py` scaffold unchanged. The client-side static demo is the
  deployment target.
- Defer pitch duration and pitch materials until the core development work is complete.

---

*End of Plan.md*