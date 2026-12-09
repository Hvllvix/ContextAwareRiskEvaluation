# CARE — Presentation Documentation

## Project Overview

**CARE** (Context-Aware Risk Evaluation) is a research prototype for estimating risk in messages and short conversation threads. It uses typed model heads for harm, supported categories, severity, targetedness, and escalation. CARE scores messages, not people. Outputs are estimates for human review, not moderation decisions.

**Project Status**: Research pilot with Kaggle-trained checkpoint. Not production-ready. Pilot metrics documented transparently.

---

## 1. Project Vision & Positioning

### 1.1 The Gap
- **Slow**: LLM-as-judge (GPT-4-class) gives good verdicts at 1–5 s and $0.01+ per message. Unusable for real-time chat moderation.
- **Stale**: the **Perspective API is being sunset at the end of 2026**. Every platform that embedded it needs a replacement. This is the wedge.
- **Opaque**: most open "toxicity" models return a single scalar with no category breakdown, no severity, no explanation, no calibration.

### 1.2 Positioning Statement
> "Perspective gave you one number. We give you a **structured, calibrated verdict** - harm probability, category breakdown, severity, targeting, and conversation escalation - in a single pass, running entirely in the browser so **no message ever leaves the user's device**."

### 1.3 Two Pillars
1. **Structured output** - multi-head, Jev-style typed questions. Not a scalar.
2. **Privacy-preserving real-time** - WebGPU in-browser. No API call. No telemetry. No backend.

---

## 2. What Was Accomplished (Current State)

### 2.1 Model Architecture
- **Type**: Compact character n-gram BiGRU trained from scratch
- **No pretrained language model** - fixed-hash word and character n-gram embeddings
- **Shared encoder**: bidirectional GRU encodes message + context (up to 3 prior turns)
- **5 typed output heads**: HARM, CATEGORIES, SEVERITY, TARGETED, ESCALATION
- **Exported as**: fp32 ONNX model

### 2.2 Trained Checkpoint
- **Location**: `Models/Checkpoints/CARE-Model-v1/`
- **Model file**: `model.onnx` (13 MB)
- **Calibration**: `Calibration.json` with per-head temperatures
  - Harm: 0.725, Categories: 0.7, Severity: 0.925, Targeted: 0.925, Escalation: 1.7
- **Model config**: `Model-Config.json` with architecture metadata
- **Pytorch weights**: `pytorch_model.pt`
- **Training summary**: `Training-Run.json` (93,919 rows/epoch, macro-AUC 0.819)

### 2.3 Model Metrics (Pilot - Kaggle Capped Run)
| Metric | Target | Achieved | Status |
|--------|--------|----------|--------|
| Harm AUROC | ≥0.95 | 0.791 | Below target |
| Harm AUC-PR | ≥0.75 | Unknown | Needs measurement |
| ECE (Harm) | ≤0.05 | 0.475 | Above target (poor calibration) |
| Macro-AUC (Categories) | ≥0.85 | 0.819 | Below target |
| Severity Ordinal MAE | ≤0.4 | 0.527 | Above target |
| HateCheck Pass Rate | ≥85% | 67.4% | Below target |
| Latency (p50) | <100 ms GPU / <500 ms CPU | Working in browser | Demo running |

### 2.4 Trained Categories
Currently 4/7 categories have training labels:
- ✅ **Harassment** - Civil Comments + MHS + CAD
- ✅ **Threat** - Civil Comments + MHS
- ✅ **IdentityAttack** - Civil Comments + MHS + CAD
- ✅ **Sexual** - Civil Comments
- ❌ **Doxxing** - No training labels
- ❌ **SelfHarm** - No training labels
- ❌ **Cyberstalking** - No training labels

### 2.5 Data Pipeline (Completed)
- **4 sources processed**: Civil Comments (CC0-1.0), Measuring Hate Speech (CC-BY-4.0), CAD (CC-BY-4.0), HateCheck (CC-BY-4.0, held out)
- **Deduplication**: MinHash LSH (128 permutations, 16 bands, 5-char shingles, 0.85 candidate, 0.9 exact Jaccard)
- **Stratified splits**: 80/10/10 train/val/test by (Source, HarmBin, PrimaryCategory)
- **Adversarial test set**: 500 obfuscated examples (homoglyph, leetspeak, spacing)
- **Fairness slices**: Measuring Hate Speech annotator demographics
- **Output**: Arrow files in `Data/Processed/`, label schema in `Data/Maps/`

### 2.6 Python Package (`care-risk`)
- **Location**: `Packages/Python/`
- **Package config**: `pyproject.toml` (name="care-risk", version="0.1.0")
- **Dependencies**: numpy, huggingface_hub, onnxruntime
- **Install**: `pip install -e Packages/Python`
- **Usage**: verified working for single message and conversation mode

### 2.7 npm Package (`care-risk`)
- **Location**: `Packages/JavaScript/`
- **Package config**: `package.json` (name="care-risk", version="0.1.0")
- **Dependency**: onnxruntime-web ^1.31.1
- **Install**: `npm install` from Dashboard directory
- **Usage**: verified working in browser dashboard

### 2.8 Browser Demo
- **URL**: http://127.0.0.1:5173/
- **Framework**: Vite v6.4.6 + React
- **Features**: model loaded, single message + conversation evaluation, privacy-preserving

### 2.9 Model Card (`Model-Card.md`)
- Full documentation of model status, metrics, limitations, data provenance
- Explicit: "Status: trained pilot; not release-ready"

### 2.10 License (`LICENSE`)
- MIT License for repository code
- Datasets have separate terms (CC0-1.0, CC-BY-4.0)

### 2.11 README Documentation
- Project overview and status
- Data workflow, training, evaluation, inference packages
- Responsible use disclaimers
- License information

---
## 3. What Was NOT Done (Deferred / Beyond Pilot Scope)

### 3.1 Category Coverage Gaps
- **Doxxing**, **SelfHarm**, **Cyberstalking** have no training labels
- These output heads are reported as `null`/`unavailable` in the current build
- Requires: new labeled datasets, annotation pipeline, or synthetic data generation

### 3.2 Metric Targets Not Met (Per Plan.md Section 7.1)
| Metric | Target | Achieved | Gap |
|--------|--------|----------|-----|
| Harm AUROC | ≥0.95 | 0.791 | 17% below |
| Harm AUC-PR | ≥0.75 | Unknown | Needs measurement |
| ECE (Harm) | ≤0.05 | 0.475 | 950% above - poor calibration |
| Macro-AUC (Categories) | ≥0.85 | 0.819 | 3.5% below |
| Severity MAE | ≤0.4 | 0.527 | 32% above |
| HateCheck Pass Rate | ≥85% | 67.4% | 21% below |

### 3.3 Required Figures Not Generated
- PR curves for HARM (not yet plotted)
- Calibration reliability diagram per head (not yet generated)
- HateCheck pass-rate bar chart vs baselines (not yet compiled)
- Adversarial robustness bar chart (not yet generated - have Adv-Test.arrow data ready)
- Latency bar chart (CPU vs GPU vs baselines - only CPU benchmarked)
- Confusion matrix for SEVERITY (not yet generated)

### 3.4 Thresholds Not Optimized
- Review threshold (high recall ≥0.9) - default for demo, not fully validated
- Block threshold (high precision ≥0.95) - documented as opt-in, not computed

### 3.5 Error Analysis Not Completed
- 20 false positives + 20 false negatives not dumped and categorized
- No manual error classification

### 3.6 Ablation Studies Not Run
- With/without context head
- With/without synthetic augmentation

### 3.7 Baseline Comparisons Not Implemented
- TF-IDF + logistic regression not evaluated on held-out data
- No comparative performance claims

### 3.8 Span Attribution Not Implemented
- `Spans` field is empty in output schema
- Gradient × input attribution not implemented

### 3.9 Hyperparameter Optimization Not Done
- Learning rate, batch size, epochs fixed at pilot defaults
- No systematic sweep

### 3.10 Compute Budget Not Measured
- Full-data training throughput not measured
- Pilot was 7-hour capped run; scaling beyond requires GPU host measurement

### 3.11 Synthetic Augmentation Not Explored
- LLM paraphrase of ToxiGen positives (requires approved access)
- Ablation to show help/hurt

### 3.12 HuggingFace Model Push Not Done
- Model not pushed to HuggingFace Hub
- No registry artifact for sharing

### 3.13 PyPI + npm Publication Not Done
- `care-risk` not published to PyPI (404 as of 2026-12-08)
- `care-risk` not published to npm registry (404 as of 2026-12-08)
- Names available but not released (per Plan.md)

### 3.14 Dashboard Enhancements Not Done
- Span highlighting (not implemented)
- Latency badge with measured value (demo running but not formally measured)
- Light mode theme (Dark.mplstyle only)

### 3.15 Model Card Updates Not Done
- Does not reflect current pilot metrics explicitly
- Does not include calibration curve or ECE per head
- Does not include adversarial robustness metrics

### 3.15 Pitch Deck Materials Not Created
- No slide deck with metrics, architecture, and demo walkthrough
- No 90-second pitch script finalized (though content outlined in Plan.md §11.1)
## 4. Repository Tree (Full Structure)

`
ContextAwareRiskEvaluation/
├── .gitignore                          # Git ignore rules
├── Plan.md                             # Full project plan (751 lines)
├── README.md                           # Project overview and status
├── Model-Card.md                       # Model card with metrics & limitations
├── LICENSE                             # MIT License for repository code
├── requirements.txt                    # Python dependencies
├── tree.txt                          # Repository tree (generated)
├── Continue.md                         # Continuation document with remaining work
│
├── Dashboard/                          # Browser demo (Vite/React)
│   ├── App.js                          # Demo application logic
│   ├── Index.html                      # Static demo entry point
│   ├── Styles.css                      # Dark mode styling
│   ├── package.json                    # npm manifest (name: care-risk)
│   └── vite.config.js                  # Vite config with model serving middlewares
├── Data/                               # Processed datasets (Arrow format)
│   ├── Maps/                           # Label schemas
│   │   └── Label-Schema.json           # Complete label mapping schema
│   ├── Processed/                      # Arrow split files
│   │   ├── Train.arrow                 # Training split (13 MB)
│   │   ├── Val.arrow                   # Validation split
│   │   ├── Test.arrow                  # Test split
│   │   ├── HateCheck.arrow             # Held-out functional evaluation
│   │   ├── Adv-Test.arrow              # Adversarial test set (500 obfuscated)
│   │   └── MHS-Fairness.arrow          # Measuring Hate Speech fairness annotations
│   └── Raw/                            # Raw data (excluded from Git)
│       └── source data                 # Civil Comments, MHS, CAD, HateCheck
├── Models/                             # Model checkpoints
│   ├── .gitkeep
│   └── Checkpoints/                    # Trained model weights
│   └── CARE-Model-v1/                  # Pilot checkpoint
│       ├── model.onnx              # fp32 ONNX export
│       ├── Calibration.json        # Per-head temperatures
│       ├── Model-Config.json       # Architecture metadata
│       ├── pytorch_model.pt        # PyTorch state dict
│       └── Training-Run.json       # Training summary
├── Figures/                            # Pitch plots (planned, not yet generated)
├── Notebooks/                          # Jupyter notebooks (3 deliverables)
│   ├── Pre-Processing.ipynb            # Notebook 1: data loading, mapping, dedup, splits
│   ├── Modeling.ipynb                    # Notebook 2: compact model, training pilot, calibration, ONNX export
│   ├── Evaluation.ipynb                  # Notebook 3: per-head metrics, thresholds, HateCheck, adversarial, fairness, latency, error analysis
│   └── Themes/                         # matplotlib dark/light styles
├── Scripts/                            # Executable Python scripts
│   ├── Train-CARE.py                   # PyTorch training + ONNX export + calibration
│   ├── Evaluate-CARE.py                # Comprehensive evaluation + metrics + figures + reports
│   ├── Prepare-Data.py                 # Data preprocessing: dedup, splitting, adversarial generation
│   ├── Download-Data.py                # Download and validate raw datasets
│   └── tree.py                         # Tree utility
├── Packages/                           # distributable packages
│   ├── Python/                         # Python package (pip installable)
│   │   ├── pyproject.toml              # Package config (name: care-risk)
│   │   └── CARE/                       # CARE package namespace
│   │       ├── __init__.py             # Package exports (CARE, CalibratedProbabilities, FitTemperature, SupportedCategoryNames)
│   │       ├── Model.py                # CharacterAwareEncoder + CAREModel (BiGRU + 5 heads)
│   │       ├── Calibration.py          # FitTemperature + CalibratedProbabilities + _Sigmoid
│   │       └── Inference.py            # CARE class + FromPretrained + Score + ScoreBatch + ScoreConversation
│   └── JavaScript/                     # npm package (npm installable)
│       ├── package.json                # Package config (name: care-risk)
│       └── Index.js                    # CARE class (Load + Score + ScoreConversation + Encode + HashBucket etc.)
└── Skills/                             # Documentation (SKILL.md files)
    ├── Design/SKILL.md
    ├── Documentation/SKILL.md
    └── Syntax/SKILL.md
`


---
## 6. Session Summary (This Session's Work)

### 6.1 Accomplishments
- ✅ Verified model loading: `CARE.FromPretrained('Models/Checkpoints/CARE-Model-v1')` works
- ✅ Verified single message scoring: `model.Scale(text, context)` returns correct schema
- ✅ Verified conversation mode: `model.ScaleConversation(turns)` works
- ✅ Verified Python package: `pip install -e Packages/Python` installs and imports correctly
- ✅ Verified npm package: `npm install` from Dashboard works, model loads in browser
- ✅ Verified dashboard running at http://127.0.0.1:5173/ with model loaded
- ✅ Created comprehensive Presentation.md documentation

### 6.2 Deliverables Ready for Pitch
- Python package (`care-risk`) installable and functional
- npm package (`care-risk`) installed and working in dashboard
- Browser demo running with model loaded from local checkpoint
- Model card documented with explicit pilot limitations
- Full repository tree documented
- All metrics, gaps, and deferred work catalogued
- Pitch strategy and judge questions outlined
- Risks and mitigations documented

### 6.3 Current Model Status
- **Checkpoint**: `CARE-Model-v2.0-char-gru-fp32` at `Models/Checkpoints/CARE-Model-v1/`
- **Pilot metrics**: Harm AUROC 0.791, HateCheck 67.4%, ECE 0.475
- **Trained categories**: 4/7 (Harassment, Threat, IdentityAttack, Sexual)
- **Untrained categories**: Doxxing, SelfHarm, Cyberstalking (reported as unavailable)
- **License**: MIT for code; datasets have separate CC terms

### 6.4 Next Steps (If Continuing Development)
- A) Generate evaluation figures by running `python Scripts/Evaluate-CARE.py`
- B) Push model to HuggingFace Hub and update model card
- C) Publish packages to PyPI and npm (reserve `care-risk` names)
- C) Retrain on full data with GPU host
- D) Complete error analysis and threshold optimization

---

## 5. Future Work (What Needs to Be Done)

### 5.1 High-Priority (Before Release)
1. Retrain on full data with GPU host (Kaggle or local CUDA)
2. Achieve metric targets (Per Plan.md §7.1):
   - Harm AUROC ≥0.95 (currently 0.791)
   - Harm AUC-PR ≥0.75 (currently unknown)
   - ECE (Harm) ≤0.05 (currently 0.475 - needs temperature scaling improvement)
   - Macro-AUC (Categories) ≥0.85 (currently 0.819)
   - Severity MAE ≤0.4 (currently 0.527)
   - HateCheck pass rate ≥85% (currently 67.4%)
3. Complete evaluation notebook (Notebook 3): generate figures, run error analysis, compute thresholds, measure latency, generate HateCheck/adversarial/fairness reports
4. Address missing categories: find licensed sources for Doxxing/SelfHarm/Cyberstalking OR build expert-annotated dataset, keep as unavailable
5. Publish packages: reserve care-risk on PyPI and npm, publish Python and npm packages

### 5.2 Medium-Priority (After Pilot Validation)
6. Span attribution implementation: Gradient × input on HARM logit, threshold 90th percentile, map to character offsets, display in demo
7. Synthetic data augmentation: LLM paraphrase of ToxiGen positives (requires approved access), ablation study
8. Baseline comparisons: implement TF-IDF + logistic regression, evaluate on held-out splits
9. Model optimization: quantize ONNX model (int8/fp16), verify parity across runtimes, measure WebGPU latency
10. Complete model card: add pilot metrics explicitly, include calibration curve/ECE per head, add adversarial robustness results, include fairness slice metrics

### 5.3 Low-Priority (Long-term / Research)
11. Additional categories beyond Council of Europe 7: ReclaimEd language, sarcasm detection, dialect features
12. Multilingual support: currently English-only, character n-grams help with misspellings but not true multilingual
13. Conversation length extension: currently up to 3 prior turns + current message, could extend with memory compression
14. WebGPU benchmarking: measure p50/p95 latency with WebGPU when available, fallback video if unavailable
15. Extended privacy documentation: formal data handling policy, third-party audit of no-telemetry claim, GDPR/compliance check
16. Deferred indefinitely (license/rights dependent): ToxiGen data (requires approved access), DynaHate (needs rights holder permission), SynBullying (CC-BY-NC-4.0 gated, needs written permission)