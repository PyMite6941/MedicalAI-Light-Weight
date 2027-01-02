Medical AI - Light Weight: chest X-ray analysis tool that runs on consumer hardware.

## Quick Start

**Windows:** Double-click `launch.ps1` — it handles everything (Python check, venv, install, default model, launch).

**Linux/Mac:** `bash launch.sh`

**Manual:**
```powershell
pip install -r requirements.txt
python setup_default.py    # generates default ONNX model (5 KB, random weights)
python web_ui.py           # browser at localhost:7860
```

The app works immediately with default models. Results improve after training.

## Usage

### Browser UI (easiest for non-technical users)

```powershell
pip install gradio   # first time only
python web_ui.py
# → Opens http://127.0.0.1:7860
```

Upload an X-ray and optionally enter symptoms. Tabs:
- **Vision** — generates a radiology caption/report from the image
- **Symptom Check** — enter symptoms + image → diagnosis with confidence score, plus a plain-language
  explanation of the finding, its typical urgency, and a suggested next step (see `knowledge.py`).
- **Bone X-ray (experimental)** — separate model path for extremity X-rays (hand/leg/hip/shoulder);
  screens for fracture or surgical hardware. Needs its own training run — see
  [Bone X-ray (experimental)](#bone-x-ray-experimental) below.
- **Medication Check** — screen a list of current medications for known drug-drug interactions,
  fully offline. See [Medication Interaction Checking](#medication-interaction-checking) below.

All of the above are general education content, not a diagnosis — always confirm with a clinician.

### CLI (interactive)

```powershell
python run.py
```

Menu-driven: pick an image, run Vision, Symptom Check, or Bone X-ray; or run a Medication Interaction Check (no image needed).

### Batch (process many images at once)

```powershell
python batch_predict.py ./data/images/ -o results.csv --symptoms "Cough and fever" --vision
python batch_predict.py single_image.jpg --onnx
```

Output is a CSV with columns: image, symptoms, caption, diagnosis, confidence.

## Training

```powershell
# 1. Download IU-Xray + NIH Chest X-ray datasets (~10 GB)
python training_fusion.py --mode prepare-data

# 2. Train the fusion model (Symptom Check)
python training_fusion.py --mode train --epochs 10 --batch_size 16

# 3. (Optional) Expand dataset with 160 rare diagnosis entries
python expand_dataset.py

# 4. (Optional) Fine-tune BLIP for better Vision captions
python xray_training.py --mode train --epochs 3 --batch_size 4 --max_samples 500
```

`training_fusion.py` is the current trainer (multi-label, 62 canonical findings).
`training.py` is the older single-label trainer, kept for its data-prep helpers.

### Why training is fast now

CLIP and Bio_ClinicalBERT are **frozen** — only the small classifier head is
trained. Their outputs therefore never change between epochs, so they are run
**once** and the resulting vectors are cached (`.cache/features/`, keyed by a
fingerprint of the dataset and encoder). Each epoch is then a handful of matrix
multiplies over cached tensors instead of ~10,000 CLIP + BERT forward passes.

On a 12-core CPU laptop that turns a ~10-epoch run from roughly a day into one
encode pass (~1–2 h, cached to disk) plus seconds per epoch. Re-training with
different epochs, learning rate, or head width **reuses the cache** and finishes
in seconds.

Symptom-text augmentation is preserved exactly: rows with no recorded symptoms
still draw a random template every epoch. The template vocabulary is closed and
small (~59 strings), so all of it is encoded once into a lookup table and the
sampling happens against that.

## Deployment Options

### Option A: PyTorch (default)
Works immediately after `pip install -r requirements.txt`. Full flexibility.

### Option B: ONNX (no PyTorch at inference)

```powershell
# Export the entire image+symptom→diagnosis pipeline to ONNX
python quantization.py --mode export-full
```

This creates `./checkpoints/onnx_full/fusion_full.onnx` — a standalone model that runs with just `onnxruntime`:
- No `torch` needed at inference time
- ~50% faster on CPU
- ~60% less memory

Every export is automatically followed by **INT8 dynamic quantization**, producing a
`fusion_full.int8.onnx` alongside it (roughly a further 4x smaller, faster on CPU).
Inference always prefers the quantized file when one exists — nothing extra to run.

Run with: `python batch_predict.py image.jpg --onnx` or check "Use ONNX" in the web UI.

### Option C: Standalone .exe (no Python needed on target machine)

```powershell
pip install pyinstaller
python build_exe.py          # builds web_ui.exe
python build_exe.py --cli    # builds run.exe (CLI)
python build_exe.py --all    # builds both + batch_predict.exe
```

Copy the `dist/` folder + `checkpoints/` to any Windows machine — no Python install needed.

### Option D: Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt && pip install gradio
CMD ["python", "web_ui.py"]
```

Build & run: `docker build -t medicalai . && docker run -p 7860:7860 medicalai`

## Optimization

```powershell
python quantization.py --mode export-full       # Full ONNX pipeline (+ INT8 quantization)
python quantization.py --mode quantize-fusion    # Classifier head only (+ INT8 quantization)
python quantization.py --mode quantize-blip      # Export + quantize the BLIP vision model to ONNX
python quantization.py --mode quantize-int8      # INT8-quantize any ONNX models that exist but aren't yet
python quantization.py --mode optimize-all       # Everything above, end to end
python quantization.py --mode set-threads        # Limit CPU usage
python quantization.py --mode status             # Current state (device, providers, quantized models)
python quantization.py --mode explain            # Detailed explanation
```

The system already auto-tunes:
- **Device**: auto-detects in priority order — TPU (via `torch_xla`, if installed and a TPU runtime
  is present) → CUDA (NVIDIA GPU) → MPS (Apple Silicon GPU) → CPU. Same priority applies to ONNX
  Runtime execution providers.
- **Quantization**: every ONNX export (fusion classifier, full pipeline, BLIP vision model) is
  automatically followed by INT8 dynamic quantization. Inference always prefers the quantized
  (`*.int8.onnx`) file when one is present.
- CPU threads limited to half the logical cores, applied consistently to PyTorch, ONNX Runtime,
  and MKL/OpenMP — training scripts included
- GPU/MPS FP16 auto-detected
- Model, ONNX session, and preprocessor caching (load once, reuse — no more re-loading tokenizers
  or rebuilding inference sessions on every request)
- Memory cleanup after each inference

## Medication Interaction Checking

Screen a patient's current medications for known drug-drug interactions — offline-first, with an
optional one-time download for much broader coverage.

```powershell
# Works immediately, zero download: ~35 classic, well-established interactions
# (warfarin+NSAIDs, MAOIs+SSRIs, ACE inhibitors+potassium-sparing diuretics, etc.)
python drug_interactions.py --check "Warfarin" "Ibuprofen" "Metoprolol"

# One-time download (needs network) for the full offline database:
# DDInter 2.0 — ~160,000 deduplicated interaction pairs across ~1,900 drugs, ~5.7 MB on disk
python drug_interactions.py --download
# (or: python update.py --drug-db)
```

After downloading, every lookup runs fully offline against the local SQLite file
(`./data/drug_interactions.db`) — nothing is fetched at check time. Available in the CLI
("Medication Interaction Check"), the web UI ("Medication Check" tab), and the REST API
(`POST /api/check-interactions`).

Interaction data source: [DDInter 2.0](http://ddinter.scbdd.com) (Zhao et al.), CC BY-NC-SA 4.0 —
non-commercial use only, downloaded on demand rather than bundled in this repository. Every result
carries a disclaimer: this is a screening aid, not a substitute for a pharmacist or clinician.

## Patient Context: Profiles, Allergies, Geography, Formulary

The X-ray model is trained on the *stable* task - what a radiograph looks like.
Everything volatile (drug interactions, allergy cross-reactivity, disease
prevalence, what a clinic has in stock) is **runtime lookup data, never baked
into weights**, so it can be corrected without retraining.

This is wired into every surface, not just scripts: the web UI's **Patient
Profiles**, **Allergy & Drug Safety Screen**, and **Clinic Formulary** tabs;
the CLI's matching menu items; and the REST API (`/api/profiles`,
`/api/allergy-screen`, `/api/formulary`). **Symptom Check** itself takes an
optional profile ID and, when one is given, shows the diagnosis's geographic
context and a formulary/safety screen for it alongside the usual result - the
diagnosis shown never changes because of this, only what's displayed next to
it (see "never silently rewrite a prediction" below).

The modules are equally usable standalone, e.g. for scripting or a quick check
without opening the UI:

```bash
# Create a profile. Stored as plain CSV in data/profiles.csv so a clinic can
# read and edit it in a spreadsheet. Never uploaded anywhere; gitignored.
python profiles.py --add --name "A. Patient" --age 54 --sex F     --continent Europe --country Portugal     --allergies "penicillin, sulfa" --medications "warfarin|lisinopril"

# Screen proposed drugs against that profile's allergies AND current meds.
python allergies.py --profile p1 --drugs amoxicillin ibuprofen
```

Allergy screening separates **direct** hits (the drug is the allergen, or in its
class) from **cross-reactive** ones (a different class that shares enough
structure), because the risks differ by an order of magnitude.

### Geographic context

Disease probability is not uniform worldwide. The model inherits its training
population's prior - "tuberculosis is rare" - which is wrong, and wrong in the
dangerous direction, wherever TB is endemic.

```bash
python epidemiology.py --profile p1          # adjust predictions for the profile's region
python epidemiology.py --country Kenya --continent Africa --endemic
```

Prior correction is applied to the logits and **damped** (default `DAMPING=0.5`):
the untempered correction can turn an 8% finding into 80% on geography alone,
which is mathematically right and clinically reckless. Original and adjusted
probabilities are always shown side by side - geography never silently rewrites
a prediction.

### Clinic formulary

A remote clinic has whatever is on the shelf. This narrows that shelf and flags
what would harm this specific patient. It deliberately outputs **no doses,
routes, or durations** - it is a screen, not a prescriber.

```bash
python formulary.py --init                                  # example stock list
python formulary.py --condition Pneumonia --profile p1
```

### Data provenance and freshness

Every downloaded dataset records where it came from, when, and its sha256.
Sources are restricted to a hard-coded allowlist (DDInter, NLM RxNorm/DailyMed,
WHO, EMBL-EBI, Disease Ontology); anything else is refused *before* a request is
made. Each dataset has a staleness window, and the app always states how old its
data is rather than presenting it as current. The web UI's System Info tab and
the CLI's System Status screen both show this freshness/licensing report.

```bash
python provenance.py        # freshness + licence report for every dataset
```

Licences are tracked because they constrain the project: DDInter is
**CC BY-NC-SA (non-commercial)**, while the NLM sources are US-government public
domain.

`csv_safety.py` guards every user-supplied value written to CSV. Spreadsheets
execute cells beginning `=`, `+`, `-`, or `@`, so those are prefixed on write and
unprefixed on read - inert in Excel, unchanged inside the app.

## Bone X-ray (experimental)

A second, separate model path for extremity X-rays (hand/leg/hip/shoulder), screening for fracture
or surgical hardware. Kept intentionally isolated from the chest X-ray pipeline — its own data
directory, checkpoint, and label space (`Fracture`, `Hardware`).

```powershell
python bone_xray_training.py --mode prepare-data   # downloads FracAtlas (CC-BY-2.5, ~4K images)
python bone_xray_training.py --mode train
```

No pretrained weights ship with this repo — the CLI and web UI both detect whether
`checkpoints/bone_fracture/bone_fracture_model.pth` exists and clearly label the feature as
unavailable until you train it. Dataset: [FracAtlas](https://huggingface.co/datasets/yh0701/FracAtlas_dataset)
(Abedeen et al., *Scientific Data* 2023).

## Go TUI / GUI Clients

A terminal UI and a native desktop GUI, in `client-go/`, for anyone who wants a lightweight client
without a Python/torch runtime — e.g. a front-desk machine talking to a server running elsewhere.
Both are thin HTTP clients over the REST API (`python quantization.py --mode serve-api`); all
inference still happens in the Python server.

```powershell
python quantization.py --mode serve-api   # start the server first

cd client-go
go run ./cmd/tui     # terminal UI
go run ./cmd/gui     # desktop GUI
```

See [`client-go/README.md`](client-go/README.md) for build instructions (the GUI needs standard
Linux graphics dev packages to compile; the TUI is pure Go and builds anywhere).

## Testing & CI

```bash
pip install pytest
python -m pytest tests/ -v
```

`tests/` covers the safety-critical, patient-facing logic — `csv_safety`, `profiles`,
`allergies`, `drug_interactions`, `epidemiology`, `formulary`, `provenance`, `knowledge` —
with no ML dependencies: every one of those modules is deliberately pure-stdlib, so the suite
runs in well under a second and needs no GPU, no torch, no network. Each test runs from an
isolated temp directory (see `tests/conftest.py`) so it never touches your real `data/`.

`.github/workflows/ci.yml` runs this suite plus a `py_compile` pass over every Python file
(catching syntax errors in the torch-dependent modules without installing the full ML stack)
and `go vet` / `go build` / `go test` for `client-go/`, on every push and pull request.

## Default Models

`python setup_default.py` generates `models/default/fusion_classifier.onnx` — a 1.3 MB ONNX model with 15 standard NIH chest X-ray classes and random weights. This lets the app run immediately after install:

- **Symptom Check** runs with default ONNX model + PyTorch encoders (CLIP + BERT)
- **Vision** uses stock BLIP from Hugging Face (always works)
- Replace with a trained model for real accuracy

## Updating

```powershell
# Interactive menu
python update.py

# Download latest models from Hugging Face (set your repo first)
python update.py --set-url your-org/your-models
python update.py --models

# Pull latest code from git
python update.py --code

# Upgrade pip packages
python update.py --deps

# Download the full offline drug-interaction database (one-time, needs network)
python update.py --drug-db

# Everything at once
python update.py --all
```

Config is saved in `update_config.json`.

## Project Structure

| File | Purpose |
|------|---------|
| `web_ui.py` | **Browser UI** — `python web_ui.py`, opens at localhost:7860 |
| `run.py` | Interactive CLI |
| `training.py` | Download data + train fusion model |
| `optimize.py` | Device detection, inference, memory, ONNX export/quantization, CPU control |
| `quantization.py` | CLI wrapper for optimization commands + REST API server |
| `knowledge.py` | Per-condition descriptions, symptoms, urgency, and follow-up guidance |
| `drug_interactions.py` | Offline drug-drug interaction checker (built-in set + downloadable DDInter DB) |
| `profiles.py` | Local patient profiles (CSV) - age, sex, allergies, medications, location |
| `allergies.py` | Allergy screening (direct + cross-reactive) and combined allergy/interaction reports |
| `epidemiology.py` | Damped regional prevalence adjustment for predictions |
| `formulary.py` | Clinic stock screening against a condition + patient (not a prescriber) |
| `provenance.py` | Source allowlist, licence tracking, and staleness reporting for downloaded data |
| `csv_safety.py` | CSV-injection defence for every user-supplied value written to disk |
| `bone_xray_training.py` / `bone_fracture.py` | Experimental bone X-ray fracture model (train / infer) |
| `expand_dataset.py` | Downloads large public datasets + ~200 rare/obscure diagnosis entries |
| `batch_predict.py` | Non-interactive batch prediction → CSV |
| `capture.py` | Image input: file picker, camera, DICOM |
| `download_model.py` | Download pre-trained checkpoints (future) |
| `build_exe.py` | Build standalone .exe with PyInstaller |
| `client-go/` | Go TUI + GUI clients for the REST API (see `client-go/README.md`) |
| `tests/` | pytest suite for the torch-free safety-critical modules |
| `.github/workflows/ci.yml` | CI: pytest, Python syntax check, Go build/vet/test |
| `launch.ps1` | One-click Windows launcher |
| `launch.sh` | One-click Linux/Mac launcher |
| `config.json` | Settings file (edit instead of Python code) |

## Dataset

| Source | Rows |
|--------|------|
| IU-Xray | 6,687 |
| NIH Chest X-ray | 3,000 |
| Augmented (rare findings) | ~200 |
| **Total** | **~9,887** |

Covers 50+ finding combinations: normal, cardiomegaly, CHF, pneumonia (lobar/round/cavitary/viral), atelectasis, pleural effusion, pneumothorax, COPD/emphysema, nodules/masses, ILD/fibrosis, TB, bronchiectasis, fractures, hiatal hernia, pneumoperitoneum, aortic aneurysm/dissection, pericardial effusion, PE signs, congenital anomalies, pneumoconiosis (silicosis/asbestosis/CWP), LAM, LCH, alveolar proteinosis, Swyer-James, ABPA, scimitar syndrome, and more.

## Requirements

- Python 3.10+
- 4 GB RAM minimum (8 GB recommended)
- ~3 GB free disk for model downloads
- Runs fully on CPU; TPU, NVIDIA GPU (CUDA), and Apple Silicon GPU (MPS) are all auto-detected and
  used automatically when available, in that priority order — no configuration needed

## Lower-tech / Small Company Guide

This tool is designed for a single laptop or workstation. No cloud, no GPU farm, no IT team.

### Best setup for a non-technical clinic

1. Install Python 3.10+ (check "Add to PATH" during install)
2. Double-click `launch.ps1` — it installs everything, trains the model, and opens the browser
3. Bookmark `http://127.0.0.1:7860`
4. That's it — upload X-rays, type symptoms, get results

### To avoid training entirely (no dataset download)

Use the ONNX export path:
1. Get a pre-trained `fusion_full.onnx` + `labels.json` from a colleague who already trained
2. Place them in `./checkpoints/onnx_full/`
3. Run `python web_ui.py` — check "Use ONNX" in the web UI
4. No PyTorch, no training, no dataset download needed

### To distribute to multiple computers without Python

1. Run `python build_exe.py --all` on the machine that has everything installed
2. Copy `dist/web_ui.exe` + `checkpoints/` folder to target machines
3. Double-click the .exe — no Python install needed

### Tips for older / low-spec hardware

- `python quantization.py --mode set-threads` — limits CPU usage
- Use ONNX mode — ~50% faster, less memory
- Disable Vision (BLIP) if not needed — it's the heavier model
- Run on a laptop with 8 GB RAM works fine for single-user use
