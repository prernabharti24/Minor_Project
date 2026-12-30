# Floor Plan Model Training (YOLO26 + Qwen2.5-VL)

Training pipeline for the two AI models used by the floor plan layer. Both
models are trained from the same rendered plans with exact ground truth.

## Dataset

```powershell
# from the repository root (Aashray/)
python backend/training/generate_floorplan_dataset.py --train 400 --val 60 --test 40
```

Outputs under `backend/training/datasets/floorplan/`:

| Path | Contents |
|---|---|
| `yolo/` | Ultralytics detection dataset — `images/{train,val,test}`, `labels/{train,val,test}`, `dataset.yaml` |
| `vlm/` | Qwen2.5-VL SFT dataset — `images/`, `annotations/{split}/*.json`, `train.jsonl`, `val.jsonl` |
| `manifest.json` | Split sizes, class names, instance counts |

### YOLO26 classes (fixed order expected by `backend/floorplan_ai.py`)

`0 wall, 1 door, 2 window, 3 room, 4 dimension, 5 stair`

Current generated set (500 plans, seed 2026): 6,448 walls, 1,376 doors,
2,247 windows, 1,628 rooms, 1,000 dimension lines, 183 stairs.

Each plan varies room grid (1–6 rooms), wall thickness/colour, window/door
styles, door swing directions, entrance side, dimension labels, north arrow
position, stairs, furniture, paper tint, scan noise and blur.

> The dataset is **synthetic** (drawn with OpenCV). It teaches the exact
> architectural symbology and label schema the backend expects. For best
> accuracy on real scanned/architect's drawings, mix in labelled real plans
> and re-run the YOLO26/Qwen scripts on the same directory layout.

Current verified model metrics, installed checkpoint details and limitations
are generated from the artefacts in [`MODEL_STATUS.md`](MODEL_STATUS.md) by
`backend/training/write_model_status.py`.

## Real floor plans: CubiCasa5K hybrid dataset

The synthetic generator above produces the 500-plan baseline. To train on **real**
annotated architectural drawings, AASHRAY converts [CubiCasa5K](https://zenodo.org/records/2613548)
(5,000 plans, three drawing styles) and mixes it with the synthetic set:

| Source | Train / Val / Test | Adds |
|---|---|---|
| CubiCasa5K (real) | 4,200 / 400 / 400 | wall, door, window, room, stair (no `dimension` class) |
| Synthetic AASHRAY (seed 2026) | 400 / 60 / 40 | `dimension` lines + Indian shelter layouts |
| **Hybrid** | **4,600 / 460 / 440** | all six classes |

> **Licence:** CubiCasa5K is released for **non-commercial** use (CC BY-NC-SA 4.0 / CC BY-NC 4.0; Kaggle lists CC BY-NC-SA 3.0 IGO). Attribution: Kalervo, Lahtinen, Oksanen and Hämäläinen, *CubiCasa5K: A Dataset and an Improved Multi-Task Model for Floorplan Image Analysis* (2019). Any checkpoint trained on it inherits these non-commercial terms; keep the attribution with the weights and do not redistribute them commercially.

### Download and convert

Keep the raw dataset outside OneDrive (≈11 GB extracted):

```powershell
$env:PYTHONPATH="."
python backend/training/download_cubicasa5k.py --dest D:/datasets/cubicasa5k
# -> D:\datasets\cubicasa5k\cubicasa5k\{train,val,test}.txt + <category>/<id>/{F1_scaled.png,model.svg}
```

`download_cubicasa5k.py` uses the official Zenodo archive (5.16 GB, MD5 verified), supports parallel HTTP range resume and skips an already-complete download. The Kaggle mirror `qmarva/cubicasa5k` contains the same raw data if you have a Kaggle API token (`kaggle datasets download -d qmarva/cubicasa5k`).

Convert to the two training layouts (the converters auto-detect the nested `cubicasa5k/` root and append the synthetic split unless `--no-synthetic` is passed):

```powershell
python backend/training/convert_cubicasa_to_yolo.py --raw D:/datasets/cubicasa5k
python backend/training/convert_cubicasa_to_vlm.py  --raw D:/datasets/cubicasa5k
```

| Output | Used by | Contents |
|---|---|---|
| `D:\datasets\cubicasa5k\converted\yolo_cubicasa_hybrid\` | `train_yolo26_floorplan.py --data .../dataset.yaml` | `images/`, `labels/`, `dataset.yaml`, `manifest.json` |
| `D:\datasets\cubicasa5k\converted\vlm_cubicasa_hybrid\` | `train_qwen_vl_lora.py --dataset ...` | `images/` (long side ≤ 1280 px), `annotations/`, `train/val/test.jsonl`, `manifest.json` |

Useful flags: both converters accept `--max-per-split N` (category-balanced subset for quick experiments), `--splits train,val`, `--no-synthetic`, `--overwrite`; the YOLO converter also accepts `--min-side`/`--min-area`, and the VLM converter accepts `--max-image-side` (default 1280, `0` keeps originals).

**Verified conversion (2026-12-27):** 5,000/5,000 real plans parsed, 0 parse errors, 0 unreadable images. YOLO hybrid: 4,600/460/440 images, 115,558 walls, 43,387 doors, 37,923 windows, 46,404 rooms, 1,000 dimensions, 4,420 stairs. VLM hybrid: 4,600/460/440 conversations with 35,985 annotation-derived rooms (240 plans have no enclosed-room annotation and honestly list `rooms: []`), 35,730 windows, 12,290 exterior-door heuristic hits, 1,556 plans with stairs, and no invented dimensions. `train_qwen_vl_lora.py --validate-only --dataset D:\datasets\cubicasa5k\converted\vlm_cubicasa_hybrid` reports `DATASET_OK`.

**Mapping notes (why the parser looks the way it does):**

- CubiCasa5K `model.svg` coordinates are **raw pixels of `F1_scaled.png`**, not viewBox units (the SVG viewBox is stale upload metadata on ~88% of plans). `cubicasa_common.parse_svg(..., image_size=...)` therefore normalises polygons/boxes by the raster dimensions.
- Floor selection uses `Floor-1`; when that group is empty in the SVG (rare quirk), the parser falls back to the first floor group that contains annotated geometry.
- `dimension` is 0 boxes for CubiCasa (none annotated) and is supplied by the synthetic half.
- VLM ground truth uses only annotation-derived facts: `facing`/north = `unknown`, `text_found = []` (SVG labels are hidden, not OCR'd), entrances inferred geometrically (`side_top`/`side_right`/`side_bottom`/`side_left`), uncertainties state that names come from annotations and dimensions are absent.
- `--max-image-side 1280` (VLM) downscales stored images uniformly; prompts and boxes refer to the stored image.

### Train on the hybrid dataset (GPU required for the full run)

Prepared Colab/Kaggle notebooks (GPU runtime, mount Drive, zip code-only, download/convert/cache the dataset, train, evaluate, merge):

- `backend/training/cubicasa5k_yolo_colab.ipynb` — YOLO26 (`yolo26s.pt` default, 640 px, 40 epochs, early stop) → `My Drive/aashray_models/floorplan_yolo26_cubicasa.pt` + `cubicasa_test_metrics.json`.
- `backend/training/cubicasa5k_qwen_colab.ipynb` — Qwen2.5-VL-3B QLoRA (`--use-4bit --fp16` on T4, `--bf16` on L4/A100), merged export and `eval_qwen_vl.py`.

Equivalent commands on any CUDA machine (after converting the datasets):

```bash
python backend/training/train_yolo26_floorplan.py \
  --data /data/cubicasa5k/converted/yolo_cubicasa_hybrid/dataset.yaml \
  --model yolo26s.pt --epochs 40 --imgsz 640 --batch 16 --device 0 --workers 8 \
  --patience 12 --name cubicasa_yolo26s \
  --output backend/models/floorplan_yolo26_cubicasa.pt --skip-test
python backend/training/eval_yolo26_floorplan.py \
  --weights backend/models/floorplan_yolo26_cubicasa.pt \
  --data /data/cubicasa5k/converted/yolo_cubicasa_hybrid/dataset.yaml \
  --split test --imgsz 640 --batch 16 --device 0 --no-plots \
  --output backend/training/runs/cubicasa_test_metrics.json

python backend/training/train_qwen_vl_lora.py \
  --dataset /data/cubicasa5k/converted/vlm_cubicasa_hybrid \
  --model Qwen/Qwen2.5-VL-3B-Instruct \
  --output backend/training/outputs/qwen2.5-vl-3b-floorplan-lora-cubicasa \
  --epochs 2 --batch-size 1 --grad-accum 8 --use-4bit --fp16 --max-pixels 802816 \
  --max-val-samples 120
python backend/training/train_qwen_vl_lora.py --merge-only \
  --model Qwen/Qwen2.5-VL-3B-Instruct \
  --output backend/training/outputs/qwen2.5-vl-3b-floorplan-lora-cubicasa \
  --merged-output backend/training/outputs/qwen2.5-vl-3b-floorplan-lora-cubicasa/merged
python backend/training/eval_qwen_vl.py \
  --model backend/training/outputs/qwen2.5-vl-3b-floorplan-lora-cubicasa/merged \
  --dataset /data/cubicasa5k/converted/vlm_cubicasa_hybrid \
  --split test --max-samples 30 --output backend/training/outputs/qwen2.5-vl-3b-floorplan-lora-cubicasa/test_metrics.json
```

`train_qwen_vl_lora.py` accepts `--max-samples N --subset-mode stratified` to keep the real/synthetic mix on shorter runs (default mode is `stratified`). `--merge-only` only needs the adapter + base model, not the dataset directory.

**Local (CPU) verification:** a CubiCasa-only 20/20/20 subset (`--no-synthetic --max-per-split 20`) was converted to `D:\datasets\cubicasa5k\converted\yolo_cubicasa_smoke` and trained for 2 epochs with `yolo26n.pt` at 448 px (`--name cubicasa_smoke`), confirming the converter → Ultralytics pipeline works end-to-end (`backend/training/outputs/smoke/`). Metrics from 2 epochs on 20 images are meaningless (mAP@50 ≈ 0.006); this is a pipeline check, not a trained model. Full CPU training of the 4,600-image hybrid (≈1.5–2 days) and 3B Qwen LoRA were **not** run locally — see `MODEL_STATUS.md`.

### Installing the new checkpoints side by side

Do not overwrite the synthetic checkpoints until the hybrid metrics are compared:

| New artefact | Local destination |
|---|---|
| `floorplan_yolo26_cubicasa.pt` | `backend/models/floorplan_yolo26_cubicasa.pt` |
| `cubicasa_test_metrics.json` | `backend/training/runs/floorplan_yolo26_cubicasa_test_metrics.json` |
| Qwen LoRA output folder | `backend/training/outputs/qwen2.5-vl-3b-floorplan-lora-cubicasa/` |

Try the new YOLO checkpoint without changing defaults by adding `AASHRAY_YOLO26_MODEL=backend/models/floorplan_yolo26_cubicasa.pt` to `backend/.env` (priority: `AASHRAY_YOLO26_MODEL` → `floorplan_yolo26.pt` → `yolo26n.pt`), or replace `backend/models/floorplan_yolo26.pt` to make it the default. Serve the merged Qwen model via vLLM or Transformers as described in section 2.

## 1. YOLO26 fine-tuning (works on CPU)

```powershell
$env:PYTHONPATH="."
python backend/training/train_yolo26_floorplan.py --epochs 18 --imgsz 448 --batch 8 --device cpu
```

- Starts from `backend/models/yolo26n.pt`.
- Writes the run to `backend/training/runs/floorplan_yolo26/`.
- Copies `weights/best.pt` to **`backend/models/floorplan_yolo26.pt`**.
- Evaluates on the held-out `test` split and writes `test_metrics.json`.
- The backend picks the checkpoint up automatically on restart, reports
  `domain_trained: true` in `/api/floorplan/ai/status`, and emits wall / door /
  window / room / dimension / stair detections on uploads.
- Resume with `--resume`; skip the final test with `--skip-test`.

Evaluate or install any checkpoint separately (useful for early-stopped CPU
runs; `--install` copies it to `backend/models/floorplan_yolo26.pt`):

```powershell
python backend/training/eval_yolo26_floorplan.py `
  --weights backend/training/runs/floorplan_yolo26/weights/best.pt `
  --split test --imgsz 448 --batch 8 --device cpu `
  --install --output backend/training/runs/floorplan_yolo26/test_metrics.json
```

## 2. Qwen2.5-VL LoRA fine-tuning (GPU required)

The SFT data is in `backend/training/datasets/floorplan/vlm/` (`train.jsonl`,
`val.jsonl`): each example is a floor plan image + the exact JSON schema
prompt + ground-truth JSON understanding.

Validate the dataset on any machine:

```powershell
$env:PYTHONPATH="."
python backend/training/train_qwen_vl_lora.py --validate-only
```

Train on a CUDA GPU (12 GB+ VRAM with `--use-4bit`; 16 GB+ with bf16 LoRA):

```bash
pip install -r backend/requirements-ai.txt -r backend/requirements-train.txt
# optional for QLoRA (CUDA only):
pip install bitsandbytes
# T4 / Turing GPUs (no native bf16): use --use-4bit --fp16
python backend/training/train_qwen_vl_lora.py --epochs 2 --batch-size 1 --grad-accum 8 --use-4bit --fp16
# A100 / L4 / H100: bf16 is the default
python backend/training/train_qwen_vl_lora.py --epochs 2 --batch-size 1 --grad-accum 8 --use-4bit
```

Both training and the backend cap the image processor's vision pixel budget
with `--max-pixels 802816` (~896×896, matching `AASHRAY_QWEN_VL_MAX_PIXELS`)
so large scanned plans do not blow up T4 memory; the cap is saved with the
adapter/merged processor.

Outputs under `backend/training/outputs/qwen2.5-vl-3b-floorplan-lora/`:

- `adapter/` — best LoRA adapter + processor
- `checkpoint-epoch-N/` — per-epoch checkpoints
- `train_log.jsonl` — step loss / learning-rate log

Merge the adapter into the base model for serving (on a GPU machine this runs
on the GPU; on CPU it needs ~10–16 GB RAM):

```bash
python backend/training/train_qwen_vl_lora.py --merge-only
```

Evaluate a checkpoint on the held-out test split (strict JSON, schema
completeness, room-role accuracy, entrance/window agreement, text recall):

```bash
python backend/training/eval_qwen_vl.py \
  --model backend/training/outputs/qwen2.5-vl-3b-floorplan-lora/merged \
  --split test --max-samples 20 --output qwen_test_metrics.json
```

Then use the fine-tuned model with AASHRAY in either of two ways:

1. **vLLM / OpenAI-compatible server (recommended)**

   ```bash
   vllm serve backend/training/outputs/qwen2.5-vl-3b-floorplan-lora/merged \
     --served-model-name qwen-floorplan --port 8000
   ```

   Set in `backend/.env`:

   ```
   AASHRAY_QWEN_VL_BASE_URL=http://localhost:8000/v1
   AASHRAY_QWEN_VL_MODEL=qwen-floorplan
   ```

2. **Local Transformers model** (needs ~7.5 GB weights in RAM/VRAM)

   ```
   AASHRAY_QWEN_VL_BACKEND=transformers
   AASHRAY_QWEN_VL_MODEL=C:/path/to/backend/training/outputs/qwen2.5-vl-3b-floorplan-lora/merged
   ```

   When `AASHRAY_QWEN_VL_MODEL` points at an existing local directory,
   `auto` selects the Transformers backend automatically.

### Google Colab / cloud GPU quickstart

Open `backend/training/qwen2_5_vl_floorplan_colab.ipynb` in Colab (Runtime →
T4 GPU) and run the cells: it mounts Google Drive, zips/loads the project,
installs PEFT/bitsandbytes, generates the dataset, runs QLoRA training
(automatically picks `--fp16` on T4 or `--bf16` on L4/A100), merges the
adapter, and explains how to point AASHRAY at the result.

For **real floor plans**, use `backend/training/cubicasa5k_yolo_colab.ipynb`
and `backend/training/cubicasa5k_qwen_colab.ipynb` instead: they build the
hybrid CubiCasa5K + synthetic dataset (see the section above), cache it on
Drive, train YOLO26 / Qwen2.5-VL-3B, evaluate on the real held-out test split
and export checkpoints for side-by-side installation.

Equivalent commands after cloning the code onto a GPU machine:

```bash
pip install -r backend/requirements-ai.txt -r backend/requirements-train.txt bitsandbytes
python backend/training/generate_floorplan_dataset.py --train 400 --val 60 --test 40
python backend/training/train_qwen_vl_lora.py --epochs 2 --batch-size 1 --grad-accum 8 --use-4bit --fp16
python backend/training/train_qwen_vl_lora.py --merge-only
```

Download `backend/training/outputs/qwen2.5-vl-3b-floorplan-lora/` and
`backend/models/floorplan_yolo26.pt` back into the project, then restart the
backend.

### CPU pipeline self-test (`--tiny-smoke`)

To verify the full LoRA path (chat template → image processor → collate →
forward/backward → optimizer/scheduler → validation → adapter save) without a
GPU or the 7.5 GB weights, run it against a randomly initialised tiny
Qwen2.5-VL config using the real Qwen tokenizer:

```powershell
$env:PYTHONPATH="."
python backend/training/train_qwen_vl_lora.py --tiny-smoke --epochs 1 --batch-size 1 --grad-accum 1 --max-samples 2 --max-val-samples 1
```

This writes to a temp directory and prints `TINY_SMOKE_OUTPUT`. It proves the
training code works, but its output is **not** a trained floor-plan model.
To also exercise merging for the smoke model:

```powershell
python backend/training/train_qwen_vl_lora.py --merge-only --model <smoke_dir>\_tiny_smoke_model --adapter <smoke_dir>\adapter --merged-output <smoke_dir>\merged
```

### Why Qwen2.5-VL is not trained on the local CPU

This machine has no CUDA GPU (12 logical CPUs, 16.8 GB RAM). A 3B
vision-language model needs ~7.5 GB just for bf16 weights, plus gradients,
optimizer state, activations and vision tokens; even a single forward+backward
step on CPU would take minutes, making an epoch effectively take days.
The training script therefore refuses to start without a GPU unless
`--allow-cpu` is explicitly passed.

The local CPU inference path remains the llama.cpp GGUF Qwen2.5-VL-3B model
(`backend/scripts/setup_qwen_gguf.ps1`). After LoRA training on a GPU, either
serve the merged model with vLLM/Transformers as above, or convert it to GGUF
with llama.cpp's `convert_hf_to_gguf.py` for offline CPU inference.

## 3. Phase 6 XGBoost envelope surrogate (screening only)

The surrogate ranks candidate envelope designs; the winning candidate is always re-verified in
Elmer FEM and surrogate numbers are never used by the 5-page PDF report.

```powershell
$env:PYTHONPATH="."
# Generate (resumable) real Elmer transient samples and train + install the surrogate
python backend/training/train_surrogate_xgboost.py --generate --samples 120 --workers 4
# Re-train from the existing elmer_dataset.json
python backend/training/train_surrogate_xgboost.py
# Regenerate MODEL_STATUS.md from artefacts (YOLO26 + surrogate)
python backend/training/write_model_status.py
```

- Dataset labels come only from completed `ThermalSimulationService` transient runs
  (3 spin-up days + 24 h reporting day) on the seeded climates. Each sample varies
  climate, candidate material palette, orientation, geometry/window size and advanced settings.
- Outputs: `backend/training/runs/surrogate_xgboost/elmer_dataset.json`,
  `training_metrics.json`, and installed artefacts in `backend/models/surrogate/`
  (`metadata.json` + one native XGBoost JSON booster per target).
- CV is climate-stratified, target-bucketed K-fold out-of-fold evaluation; the script also
  tunes a small grid of shallow-tree hyperparameters using that CV. See
  `MODEL_STATUS.md` for the generated metrics and `backend/PHASE6_HYBRID.md` for architecture.
- `--generate` skips already completed sample IDs, so an interrupted run can simply be
  launched again. Use `--fresh` to overwrite a dataset generated with a different config.
- Runtime: real Elmer transient runs are CPU-bound; 120 samples with 6 workers took roughly
  15-20 minutes on the development machine. The trained runtime model itself scores dozens of
  candidates in milliseconds.
- Training requirements: `xgboost>=2.0.0` (included in `backend/requirements.txt`) and numpy
  (installed with xgboost).
