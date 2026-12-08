# CARE — Context-Aware Risk Evaluation

CARE is a research prototype for estimating risk in messages and short conversation threads. It
uses typed model heads for harm, supported categories, severity, targetedness, and escalation.
CARE scores messages, not people. Outputs are estimates for human review, not moderation decisions.

## Project status

The ingestion, preprocessing, model, inference, evaluation, and browser-demo workflows are in place.
No trained CARE weights or performance results are available yet. The local machine used for
development has no CUDA GPU, so the training script exits without creating weights. Do not treat
the demo or package as production-ready until training, evaluation, and release review are complete.

Only four category heads have labels in the currently approved training sources:
`Harassment`, `Threat`, `IdentityAttack`, and `Sexual`. `Doxxing`, `SelfHarm`, and `Cyberstalking`
are reported as unavailable; they must not be interpreted as negative predictions. Span attribution
is also unavailable in this build.

## Requirements

- Python 3.10 or newer
- For training: a CUDA-enabled PyTorch environment and a compatible GPU
- For the browser demo: Node.js and npm
- Internet access for the pinned dataset downloads and pretrained model/tokenizer downloads

Install the Python dependencies from the repository root:

```powershell
python -m pip install -r requirements.txt
```

## Data workflow

Download the approved datasets and held-out HateCheck set. Each downloaded asset is checked against
its pinned size and checksum before it is accepted:

```powershell
python Scripts\Download-Data.py
```

Run a bounded preprocessing smoke test:

```powershell
python Scripts\Prepare-Data.py --max-records-per-source 100 `
  --output-root "$env:TEMP\care-smoke\Processed" `
  --maps-root "$env:TEMP\care-smoke\Maps"
```

For a complete local preprocessing run, omit the record limit:

```powershell
python Scripts\Prepare-Data.py
```

Full preprocessing can be CPU- and memory-intensive. It writes `Train.arrow`, `Val.arrow`,
`Test.arrow`, `HateCheck.arrow`, `Adv-Test.arrow`, `MHS-Fairness.arrow`, and a processing summary
under `Data\Processed`; the label schema is written under `Data\Maps`. Raw and processed datasets
are excluded from Git. HateCheck is held out from training and validation.

The preprocessing notebook is [Notebooks/Pre-Processing.ipynb](Notebooks/Pre-Processing.ipynb).
It delegates to the same script and accepts `CARE_MAX_RECORDS_PER_SOURCE`, `CARE_OUTPUT_ROOT`, and
`CARE_MAPS_ROOT` for isolated smoke runs.

## Training and evaluation

The training notebook is [Notebooks/Modeling.ipynb](Notebooks/Modeling.ipynb); the evaluation
notebook is [Notebooks/Evaluation.ipynb](Notebooks/Evaluation.ipynb). The corresponding scripts can
also be run directly:

```powershell
python Scripts\Train-CARE.py --run-baselines
python Scripts\Evaluate-CARE.py
```

Run training on a CUDA host after preprocessing. It creates a checkpoint, calibrated ONNX export,
tokenizer, model configuration, and baseline status under
`Models\Checkpoints\CARE-Model-v1`. The evaluation script writes `Eval-Report.json`,
`Error-Analysis.json`, and figures to the selected output directory. If no trained model is present,
it writes an explicit `not_run` report rather than placeholder metrics.

## Inference packages and demo

Install the Python package in editable mode:

```powershell
python -m pip install -e Packages\Python
```

After publishing a trained model repository containing the ONNX model, tokenizer, calibration, and
model configuration:

```python
from CARE import CARE

model = CARE.FromPretrained("owner/CARE-Model-v1-int8")
result = model.Score("A message to review", context=["An earlier turn"])
```

The static browser demo is in [Dashboard/](Dashboard/). Configure its Vite package and run:

```powershell
cd Dashboard
npm install
npm run dev
```

The demo requires a public Hugging Face model repository selected in its UI. Loading the model
downloads model assets; message text is tokenized and scored locally in the browser after loading.
No default repository is configured because trained artifacts do not exist yet.

The JavaScript package source is in [Packages/JavaScript/Index.js](Packages/JavaScript/Index.js).
Its tests can be run with `npm test` from that directory.

## Data provenance and responsible use

The downloader includes Civil Comments (CC0-1.0), Measuring Hate Speech (CC-BY-4.0), CAD
(CC-BY-4.0), and held-out HateCheck (CC-BY-4.0). Their raw files are not included in this repository.
The label mappings, attribution details, limitations, and release cautions are documented in
[Model-Card.md](Model-Card.md) and [Plan.md](Plan.md). Recheck upstream terms and include required
attribution before any redistribution.

Use CARE only as a decision-support signal for trained human reviewers. Do not use it to identify,
rank, punish, or automatically ban people. False positives can harm people discussing abuse,
reclaiming language, or seeking help. No self-harm intervention is provided by this untrained model
head. The scores are not clinical advice and should not be used for emergency response.

## License

Repository code is licensed under the MIT License in [LICENSE](LICENSE). Dataset files and any
future model weights have separate terms; the code license does not grant rights to redistribute
those assets.
