# CARE Model Card

## Model status

**Status: not trained or released.** This repository contains the training and inference pipeline,
but no CARE checkpoint, ONNX model, calibrated thresholds, or measured evaluation results. The
development machine has no CUDA GPU. Do not cite this document as evidence of model performance.

The planned identifier is `CARE-Model-v2.0-char-gru-fp32`; it must not be used as a model release identifier
until training, evaluation, licensing, and model-hosting reviews are complete.

## Model details

- **Name:** CARE — Context-Aware Risk Evaluation
- **Task:** message-level and context-aware risk estimation for human review
- **Architecture:** compact character n-gram BiGRU trained from scratch, with shared message and
  context representations and multi-task heads for harm, categories, ordinal severity, targetedness,
  and escalation
- **Context:** up to three preceding turns plus the current message; the escalation head combines
  the message and context representations
- **Input lengths:** up to 128 whitespace-delimited tokens for a message and 256 for context
- **Pretraining:** none; the model does not download or fine-tune a pretrained language model
- **Outputs:** probabilities or ordinal severity estimates, model version, and inference latency
- **Span attribution:** not implemented; `Spans` is empty

The architecture uses shared learned features with task-specific output heads. No third-party model
weights are included.

## Intended use

If trained and validated, CARE is intended to help trained moderators prioritize messages for
human review. Scores describe message content and limited thread context, not a user's identity,
intent, character, or future behavior.

Do not use CARE for automatic bans, account ranking, employment or education decisions, law
enforcement, clinical decisions, or emergency triage. A high score is not a finding of wrongdoing.
Human reviewers must consider context and must be able to override the model.

## Training data and provenance

The current approved pipeline uses:

| Dataset | License | Role and mapping |
|---|---|---|
| Civil Comments | CC0-1.0 | Harm, harassment, threat, identity attack, sexual-content, and derived severity labels |
| Measuring Hate Speech | CC-BY-4.0 | Aggregated harm, harassment, threat, identity-attack, severity, and targetedness labels; annotator metadata is reserved for fairness analysis |
| Contextual Abuse Dataset (CAD) | CC-BY-4.0 | Thread context, known abuse categories, target labels, and weak escalation supervision |
| HateCheck | CC-BY-4.0 | Held-out functional evaluation only; never used for training or validation |

Raw dataset files are downloaded separately and are not licensed by this repository's MIT code
license. Preserve upstream attribution and recheck terms before distribution. ToxiGen requires
approved access and is not included. DynaHate and SynBullying are excluded pending rights review.

The downloaded Measuring Hate Speech Parquet contains seven target dimensions and does not contain
`target_politics`. MHS annotation-level demographics are preserved for fairness analysis, not used
as model inputs. CAD escalation labels are weakly derived from thread order and are not human
escalation annotations.

## Label coverage

The currently approved training sources provide labels for:

- `Harassment`
- `Threat`
- `IdentityAttack`
- `Sexual`

They provide no training labels for `Doxxing`, `SelfHarm`, or `Cyberstalking`. Those category
outputs are therefore reported as unavailable rather than exposing untrained head values. Their
presence in the output schema does not imply capability.

`Targeted` can be a source-dependent proxy. Severity is derived from source-specific labels, and
the escalation target is weak supervision from CAD. These targets are not interchangeable with
expert-adjudicated labels.

## Preprocessing and evaluation

Text is NFKC-normalized, zero-width characters are removed, original casing is retained, and
lowercase five-character shingles are used for near-duplicate detection. Candidate pairs are
retrieved with MinHash and verified using exact Jaccard similarity before removal. Data are split
80/10/10 by source, harm bin, and primary category; CAD threads are kept within a single split.
Tokenization occurs per batch rather than persisting duplicated token arrays.

No full dataset preprocessing, model training, calibration, ONNX export, or trained-model
evaluation has completed. The notebooks have only been exercised in controlled smoke mode. The
evaluation workflow reports classification, calibration, fairness, held-out functional,
adversarial, and latency measures when artifacts exist; none are claimed here.

## Limitations and risks

- No trained weights or empirical performance results are available.
- The source datasets have different collection settings, populations, and labeling conventions.
- The currently supported categories are incompletely covered and source-dependent.
- Doxxing, self-harm, and cyberstalking are not trained or scored.
- Sarcasm, reclaimed language, dialect, quotation, counterspeech, and evolving slang can cause errors.
- The data are primarily English; multilingual performance has not been evaluated.
- CAD escalation labels are weakly derived and may not reflect human judgments.
- Fairness slices do not establish fairness; small or imbalanced groups can make estimates unstable.
- Obfuscation and context can change model behavior; robustness is unmeasured.
- The model could be misused to probe moderation boundaries. Do not expose it as an automated
  punishment or evasion-optimization service.

False positives can silence people discussing abuse or seeking help. Human review, appeal, privacy
controls, and ongoing monitoring are required before any operational deployment. The self-harm
category is untrained and must not be relied on for support or crisis routing.

## Model architecture and release terms

Word features and character 3–5-gram features are mapped into fixed hash buckets and learned as
embedding tables. A shared bidirectional GRU encodes the message and recent thread context; no
external tokenizer vocabulary or pretrained weights are required. The model is exported as fp32
ONNX. Confirm compatibility of all training sources before distributing derived weights. The MIT
license in this repository applies to repository code only, not datasets or future model weights. A
model-weight license and complete attribution record remain release blockers.

## References

- Civil Comments: <https://huggingface.co/datasets/google/civil_comments>
- Measuring Hate Speech: <https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech>
- Contextual Abuse Dataset: <https://doi.org/10.5281/zenodo.4881008>
- HateCheck: <https://huggingface.co/datasets/Paul/hatecheck>
- CARE plan and source-level mappings: [Plan.md](Plan.md)
