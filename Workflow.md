# CARE Repository Workflow

CARE means **Context-Aware Risk Evaluation**. This guide shows the files currently in the
repository and describes their purpose in plain language.

> `tree.txt` is an earlier snapshot and may not match the current file names. `Scripts/Tree.py` can
> regenerate that snapshot.

## Repository tree

```text
ContextAwareRiskEvaluation/
├── Dashboard/                         Browser-based demo
│   ├── App.js                         Connects the demo controls to CARE inference
│   ├── Index.html                     The demo page and its input/output elements
│   ├── Pages/
│   │   └── .gitkeep                   Keeps the empty pages folder in Git
│   ├── Styles.css                     Layout, colors, and responsive styling
│   ├── package.json                   Demo dependencies and Vite commands
│   └── vite.config.js                 Serves the local checkpoint and ONNX Runtime assets
├── Data/                              Downloaded data and generated data outputs
│   ├── Maps/                          Label definitions and mappings
│   │   └── .gitkeep                   Keeps the empty maps folder in Git
│   ├── Processed/                     Arrow files created by preprocessing
│   │   └── .gitkeep                   Keeps the empty processed-data folder in Git
│   └── Raw/                           Original downloaded datasets
│       ├── CAD/
│       │   └── data.zip               Contextual Abuse Dataset archive
│       ├── Civil-Comments/
│       │   ├── test-00000-of-00001.parquet       Civil Comments test split
│       │   ├── train-00000-of-00002.parquet      First Civil Comments training part
│       │   ├── train-00001-of-00002.parquet      Second Civil Comments training part
│       │   └── validation-00000-of-00001.parquet Civil Comments validation split
│       ├── HateCheck/
│       │   └── test.csv               Held-out functional test examples
│       ├── Measuring-Hate-Speech/
│       │   └── measuring-hate-speech.parquet  Comments and annotation rows
│       ├── .gitkeep                   Keeps the raw-data folder in Git
│       └── Download-Manifest.json     Download sources, licenses, sizes, and checksums
├── Models/                            Location for trained checkpoints and model exports
│   └── .gitkeep                       Keeps the empty models folder in Git
├── Notebooks/                         Notebook entry points for the workflow
│   ├── Themes/
│   │   ├── Dark.mplstyle              Dark Matplotlib chart theme
│   │   └── Light.mplstyle             Light Matplotlib chart theme
│   ├── Evaluation.ipynb               Runs model evaluation and displays its report
│   ├── Modeling.ipynb                 Runs training, calibration, and ONNX export
│   └── Pre-Processing.ipynb           Validates and prepares dataset artifacts
├── Packages/                          Reusable Python and JavaScript CARE code
│   ├── JavaScript/
│   │   ├── Index.js                   Browser/Node ONNX loading and scoring API
│   │   ├── Index.test.js              JavaScript inference tests
│   │   └── package.json                JavaScript package metadata and dependencies
│   └── Python/
│       ├── CARE/
│       │   ├── __init__.py            Public Python package exports
│       │   ├── Calibration.py         Fits temperatures and converts logits to probabilities
│       │   ├── Inference.py            Loads an ONNX model and scores messages or threads
│       │   ├── Model.py                Defines the compact character-aware BiGRU and task heads
│       │   └── Tokenizer.py            Builds deterministic word and character n-gram features
│       └── pyproject.toml               Python package build and dependency settings
├── Scripts/                           Data, training, evaluation, and cloud-run tools
│   ├── Download-Data.py                Downloads datasets and verifies their checksums
│   ├── Evaluate-CARE.py                Scores model artifacts and writes metrics and figures
│   ├── Kaggle.ipynb                    Runs cloud setup, the full pipeline, and output ZIP exports
│   ├── Prepare-Data.py                 Normalizes, deduplicates, labels, and splits the data
│   ├── Train-CARE.py                   Trains CARE and exports calibrated ONNX files
│   └── Tree.py                         Writes a plain directory listing to tree.txt
├── Skills/                            Project-specific coding and documentation guidance
│   ├── Design/
│   │   └── SKILL.md                   Dashboard and chart design conventions
│   ├── Documentation/
│   │   └── SKILL.md                   Documentation and notebook writing conventions
│   └── Syntax/
│       └── SKILL.md                   Python style conventions
├── Tests/                             Automated checks for model and evaluation behavior
│   ├── Evaluation.py                  Evaluation metric and threshold tests
│   └── Model.py                       Model and Python inference tests
├── .gitignore                        Excludes downloaded data, generated outputs, and caches
├── LICENSE                           License for repository code (not the datasets or future weights)
├── Model-Card.md                     Intended use, data provenance, limitations, and release status
├── Plan.md                           Detailed project goals, methods, and requirements
├── README.md                         Setup, commands, and quick project overview
├── requirements.txt                  Python dependencies for data and model workflows
├── tree.txt                          Earlier generated directory listing; may be out of date
└── Workflow.md                       This repository map and workflow guide
```

Raw and processed datasets, model weights, and evaluation outputs are local artifacts and are
ignored by Git. This worktree currently has restored processed data, a pilot checkpoint, and
evaluation outputs; these are not part of a clean clone and must be generated or restored separately.
The checkpoint is a capped pilot, not a release model.

## How the pieces fit together

1. **Download data:** run `python Scripts\Download-Data.py`. It downloads the approved training
   sources and held-out HateCheck data, then checks each file against the pinned size and checksum.
2. **Prepare data:** run `python Scripts\Prepare-Data.py`. It normalizes text, removes near-duplicates,
   maps source labels, assigns train/validation/test splits, and writes Arrow data files and a label
   schema.
3. **Train and export:** run `python Scripts\Train-CARE.py` on a machine with a compatible NVIDIA
   GPU and CUDA-enabled PyTorch. It trains the compact model from scratch, calibrates its outputs,
   and exports an ONNX model without downloading a pretrained language model. Without CUDA, the
   script deliberately skips training.
4. **Evaluate:** run `python Scripts\Evaluate-CARE.py` after model artifacts exist. It writes metrics,
   error summaries, and figures. Without trained weights, it records that evaluation was not run
   instead of inventing results.
5. **Demonstrate the model:** the Python and JavaScript packages provide inference APIs. The
   dashboard uses the JavaScript package to run the local ONNX checkpoint in the browser. The Vite
   server serves only the ONNX model, calibration, and configuration from the checkpoint directory;
   message text stays in the browser.

The notebooks are convenient entry points for the same data preparation, training, and evaluation
steps. Their corresponding scripts contain the reusable implementation.

For a cloud GPU workflow, open `Scripts/Kaggle.ipynb` in Kaggle, enable GPU and Internet, and run the
cells in order. It saves separate ZIPs under `/kaggle/working/CARE-Exports`. Archive contents retain
their repository-relative paths, so extracting at the repository root restores the intended output
folder. Raw data export is optional; the normal workflow retrieves it from the pinned sources.

## Useful commands

Run Python tests from the repository root:

```powershell
python -m unittest discover -s Tests -p "*.py"
```

Start the browser demo after installing Node.js and npm dependencies:

```powershell
cd Dashboard
npm install
npm run dev
```

To refresh `tree.txt`, run `python Scripts\Tree.py` from the repository root. This overwrites
`tree.txt`; the command does not create the explanatory descriptions in this file.
