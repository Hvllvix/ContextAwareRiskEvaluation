# CARE — Context-Aware Risk Evaluation

CARE is a research prototype for estimating risk in messages and short conversation threads. It
uses typed model heads for harm, supported categories, severity, targetedness, and escalation.
CARE scores messages, not people. Outputs are estimates for human review, not moderation decisions.

## Project status

The ingestion, preprocessing, model, inference, evaluation, and browser-demo workflows are in place.
A Kaggle-trained, capped pilot checkpoint and its evaluation artifacts are restored locally. This
is a research/demo checkpoint, not a production-ready model. Pilot results include a 0.791 test
Harm AUROC and a 67.4% HateCheck pass rate (Harm AUROC 0.604); its quality and calibration require
substantial follow-up before any operational use. The local development machine has no CUDA GPU, so
new training runs need a compatible GPU host such as Kaggle.

Only four category heads have labels in the currently approved training sources:
`Harassment`, `Threat`, `IdentityAttack`, and `Sexual`. `Doxxing`, `SelfHarm`, and `Cyberstalking`
are reported as unavailable; they must not be interpreted as negative predictions. Span attribution
is also unavailable in this build.

## Requirements

- Python 3.10 or newer
- For training: a CUDA-enabled PyTorch environment and a compatible GPU
- For the browser demo: Node.js and npm
- Internet access for the pinned dataset downloads and (if publishing) the model artifact host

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
python Scripts\Train-CARE.py --epochs 3 --batch-size 64 `
  --max-train-rows 100000 --max-validation-rows 20000 `
  --max-training-minutes 420
python Scripts\Evaluate-CARE.py
```

Run training on a CUDA host after preprocessing. It trains a compact character n-gram BiGRU from
scratch, with no pretrained language model download. It creates a checkpoint, calibrated fp32 ONNX
export, model configuration, and baseline status under `Models\Checkpoints\CARE-Model-v1`. The
training script accepts `--max-train-rows`, `--max-validation-rows`, and `--max-training-minutes`
for a bounded pilot; the example limits the training loop to seven hours, but preprocessing,
validation, export, and evaluation add time. Scale beyond the pilot only after measuring throughput.
The evaluation script writes `Eval-Report.json`,
`Error-Analysis.json`, and figures to the selected output directory. If no trained model is present,
it writes an explicit `not_run` report rather than placeholder metrics.

### Kaggle GPU run

Open [Scripts/Kaggle.ipynb](Scripts/Kaggle.ipynb) in a Kaggle notebook with a GPU accelerator and
Internet enabled, then run its cells in order. It downloads and prepares the data, trains and
evaluates CARE, and creates destination-preserving archives under
`/kaggle/working/CARE-Exports`: `Data-Processed.zip`, `Data-Maps.zip`,
`Models-Checkpoints-CARE-Model-v1.zip`, and `Evaluation.zip`. Extract these at the root of a CARE
checkout to restore their respective folders. A `Data-Raw.zip` can be enabled in the notebook when
a separate copy of the downloaded data is needed. The notebook defaults to a capped runtime pilot
of 50,000 records per training source; set `MaxRecordsPerSource = None` in its setup cell to process
the full training sources. Pilot outputs are for runtime/model checks, not final evaluation claims.

The raw datasets are intentionally not stored in Git. They are hundreds of megabytes, have
dataset-specific attribution and redistribution terms, and can be retrieved reproducibly with the
downloader and pinned manifest. If you need a shared copy, use an appropriate dataset or artifact
host and follow each source's terms rather than adding the files to the Git history.

## Inference packages and demo

Install the Python package in editable mode:

```powershell
python -m pip install -e Packages\Python
```

After publishing a trained model repository containing the ONNX model, calibration, and model
configuration:

```python
from CARE import CARE

model = CARE.FromPretrained("owner/CARE-Model-v2.0-char-gru-fp32")
result = model.Score("A message to review", context=["An earlier turn"])
```

The browser demo is in [Dashboard/](Dashboard/). It loads the checkpoint from
`Models\Checkpoints\CARE-Model-v1` through the local Vite server; keep model files on this machine
and do not add them to Git. Message text is scored in the browser and is not sent to the server.
Start the demo with:

```powershell
cd Dashboard
npm install
npm run dev
```

Install Node.js first if `npm` is not recognized in PowerShell, and run these commands from the
`Dashboard` directory. The Vite server binds to `127.0.0.1`; open the Local URL it prints.

The checkpoint must contain `model.onnx`, `Calibration.json`, and `Model-Config.json`. The local
demo is for research and demonstration only; the current Kaggle artifacts are from a capped pilot,
not a production-ready model.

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
