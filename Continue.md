# CARE — Continue

## Current state

- The local browser demo loads the restored Kaggle checkpoint and scores single messages and
  conversation threads in-browser.
- The available model is `CARE-Model-v2.0-char-gru-fp32`, stored under
  `Models/Checkpoints/CARE-Model-v1`. It is a capped research pilot, not a release model.
- The pilot used 93,919 training rows per epoch. Validation macro-AUC was 0.819.
- Held-out test Harm AUROC was 0.791. At the selected high-recall review threshold, precision was
  23.3% and recall was 90.6%. HateCheck pass rate was 67.4%, with Harm AUROC 0.604 and ECE 0.475.
  These results help explain its weak and inconsistent predictions; they do not justify automated
  moderation.
- Only Harassment, Threat, IdentityAttack, and Sexual have training labels. Doxxing, SelfHarm, and
  Cyberstalking must remain unavailable until suitable labels and validation exist.
- The README, Model Card, and Workflow guide were updated to reflect the actual pilot and demo.

## Remaining work, in recommended order

1. **Review the pilot evaluation before using its thresholds.** Inspect the error analysis, label
   coverage, split sizes, calibration, fairness slices, and threshold calculations. Set explicit
   quality and release criteria. Do not enable automatic blocking; the current review threshold
   produces many false positives.
2. **Diagnose model errors and compare simple baselines.** Review representative false positives
   and false negatives, especially HateCheck failures; compare against a TF-IDF/logistic-regression
   baseline on the same splits. Test whether conversation context improves results.
3. **Improve and retrain the model.** Decide whether to improve labels/features or change the model
   after the error analysis. Then measure a full-data training run on a GPU host; the existing
   checkpoint was trained from scratch on a capped pilot.
4. **Address missing categories responsibly.** Find suitable, licensed, annotated sources or build
   an expert-reviewed annotation set for Doxxing, SelfHarm, and Cyberstalking. Keep each output
   unavailable until it has enough representative labels and passes category-specific validation.
   Any SelfHarm capability needs a separate safety plan and must not be used for punishment,
   diagnosis, or emergency triage.
5. **Complete validation.** Reassess calibration and operating points; run held-out functional,
   adversarial, subgroup/fairness, and context tests with adequate sample sizes. Document uncertainty
   and failure cases. Keep human review mandatory.
6. **Finish the demo and packages.** Add only evidence-backed explanations (span attribution is not
   implemented), verify clean-install instructions on a fresh checkout, and test the Python and npm
   packages against the same ONNX outputs.
7. **Prepare any release only after gates pass.** Recheck dataset terms and attribution, resolve
   model-weight licensing, version the artifacts, and publish an updated Model Card with measured
   limitations. Do not publish the current pilot as production-ready.

## Previously deferred

The detailed threshold/evaluation audit was deferred while the demo was being built. It remains
the first recommended next task; no new threshold policy is approved by this checklist.
