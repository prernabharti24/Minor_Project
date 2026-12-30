# Floor Plan AI Layer — YOLO26 + Qwen2.5-VL

AASHRAY analyses an architect's floor plan in two layers:

1. **Deterministic OpenCV geometry engine** (`floorplan_service.py`) — walls,
   envelope bounds, printed-dimension OCR calibration, drawing scale,
   annotations and room segmentation. This layer is authoritative: **AI never
   invents dimensions or overrides measured geometry.**
2. **AI layer** (`floorplan_ai.py`) — adds object detection and semantic
   building understanding on top of the same uploaded image.

| Model | Role | Runtime |
|---|---|---|
| **YOLO26** (Ultralytics) | Architectural object detection on the drawing (wall / door / window / room / dimension / stair when a floor-plan checkpoint is supplied). | `ultralytics` + `torch` |
| **Qwen2.5-VL** | Building understanding: building type, storeys, rooms + suggested roles, entrances, windows, features, visible text, orientation notes, uncertainties. | local llama.cpp GGUF (default when present), local Transformers, or any OpenAI-compatible server |

If either model (or both) is unavailable, the endpoint still succeeds: the
upload response contains a deterministic CV building understanding and a
preview image, with a clear note explaining what was skipped and why.

## API

### `POST /api/floorplan/analyze` (multipart)

Existing fields are unchanged. New optional form fields:

| Field | Values | Default | Meaning |
|---|---|---|---|
| `enable_ai` | `true` / `false` | `true` | Set `false` to skip both AI models (OpenCV only). |
| `ai_mode` | `auto` / `off` / `cv` / `qwen` | `auto` | `auto` runs YOLO26 + Qwen2.5-VL (when available); `cv` runs YOLO26 only and skips Qwen; `qwen` forces Qwen2.5-VL with YOLO26; `off` skips all AI. Any other value returns HTTP 400. |
| `reference_length_m` | float > 0 | — | Known length in metres of one side of the plan (explicit user reference). |
| `reference_pixel_span` | float > 0 | — | Optional pixel span the reference was measured on; selects the nearest envelope axis. |
| `reference_side` | `frontage` / `depth` / `longer` / `shorter` | `longer` with `reference_pixel_span`, else `frontage` | Which side `reference_length_m` refers to. Aliases: `horizontal`/`length` → `frontage`, `vertical`/`width` → `depth`, `auto` → default. Invalid values return HTTP 400. |
| `scale_ratio` | `1:50`, `1:100`, … | — | Architectural drawing scale. Applied only for PDFs (rendered at 144 DPI) or rasters with embedded print DPI ≥ 150. |

### Dimension calibration order

1. **User reference** (`dimension_source="reference"`).
2. **Drawing scale** (`dimension_source="scale_ratio"`) — PDF or embedded
   DPI ≥ 150 only; plain PNG/JPG without reliable DPI stays uncalibrated (no
   assumed 96 DPI).
3. **Printed overall dimensions** (`dimension_source="printed_labels"`) — OCR
   tokens outside the envelope within 28% gap, explicit units only (`m`, `cm`,
   `mm`, `ft`), confidence ≥ 0.55, area tokens (`m2`, `sq m`) rejected. Labels
   are assigned to horizontal/vertical axes by position; both axes must agree
   within 15% or the plan stays uncalibrated (`printed_dimensions.conflict`
   explains why). A single labelled axis derives the other proportionally; a
   dual label like `9.0 x 4.6 m` swaps only when the portrait geometry agrees.
4. **Uncalibrated** (`has_dimensions=false`, `dimension_source="none"`).

`length_m` is always the horizontal (x / frontage, left→right) side and
`width_m` the vertical (y / depth, top→bottom) side. Rooms found by
segmentation are located on every plan, even when uncalibrated; printed room
names are mapped to roles (`role_source="ocr_label"`, still flagged
`role_auto_assigned=true` for review) without altering geometry. Metric room
fields (`x_m`, `w_m`, `area_m2`, …) are attached only when the plan is
calibrated (and are omitted otherwise). OCR is provided by the optional
`rapidocr-onnxruntime` package (included in `backend/requirements.txt`); if it
is missing or `AASHRAY_FLOORPLAN_OCR=0`, printed-label calibration and room
names are skipped cleanly.

New response fields (in addition to the existing geometry fields):

- `horizontal_px` / `vertical_px` — detected envelope span in pixels for the
  length (horizontal) and width (vertical) sides.
- `dimension_source` — `none` | `reference` | `scale_ratio` | `printed_labels`.
- `embedded_dpi` — render DPI (144 for PDFs) or raster embedded print DPI, or
  `null`; `scale_ratio_supported` — whether a scale ratio can be applied.
- `printed_dimensions` — OCR calibration report (`horizontal`, `vertical`,
  `labels`, `consistent`, `conflict`, `source`); `ocr_available` — whether OCR
  ran.
- `rooms` — OpenCV room regions with normalised geometry, OCR names/roles
  (`role_source`, `label_text`, `label_confidence`) and non-binding AI hints
  (`vlm_role_hint`, `vlm_name_hint`, `vlm_iou`). Hints never overwrite the
  deterministic room role.
- `layout` — compact layout including the trimmed AI bundle.
- `ai` — full AI bundle: `yolo26` (`available`, `model`, `weights`,
  `domain_trained`, `counts`, `detections`, `elapsed_ms`, `error`),
  `qwen_vl` (`available`, `provider`, `model`, `status`, `raw_text`,
  `elapsed_ms`, `error`, plus `understanding`), `understanding`,
  `understanding_source` (`qwen2.5-vl` | `cv_fallback` | `disabled`).
- `ai_preview_image` — base64 PNG overlay with YOLO26 boxes and Qwen room
  suggestions.

When the floor plan is saved, `layout_json` stores the AI summary
(`detections` capped at 60 sorted by confidence, `raw_text` capped at 2500
characters). `GET /api/floorplans/{id}` returns `layout`, `ai` and
`understanding`.

### `GET /api/floorplan/ai/status`

Always returns 200 with `{ yolo26, qwen_vl, ready, setup_hint, mode }`:

- `yolo26`: weights path, `available`, `domain_trained`, package version.
- `qwen_vl`: `state` (`loaded` | `cached` | `remote_configured` |
  `downloadable` | `needs_setup` | `disabled`), `provider`, model info,
  llama.cpp readiness and any missing files.

## Setup

```powershell
# 1. Python packages (PyTorch CPU wheel + Ultralytics + Transformers stack)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r backend/requirements-ai.txt

# 2. Qwen2.5-VL-3B for CPU: llama.cpp GGUF backend (recommended, ~2.8 GB weights)
powershell -ExecutionPolicy Bypass -File backend/scripts/setup_qwen_gguf.ps1
```

The setup script downloads `llama-mtmd-cli.exe` into
`backend/models/llama.cpp/` and the Qwen2.5-VL-3B `Q4_K_M` model plus `Q8_0`
vision projector into `backend/models/qwen2.5-vl-3b/`.

Printed-dimension OCR uses `rapidocr-onnxruntime`, which is listed in
`backend/requirements.txt` (so the Docker image includes it too). It is
optional at runtime: when the package is missing or `AASHRAY_FLOORPLAN_OCR=0`,
the endpoint still succeeds with room segmentation and simply skips OCR
calibration / printed room names (`ocr_available: false`).

> **Which Python runs the backend?** `python run_backend.py` re-execs into
> the project virtualenv (`venv\Scripts\python.exe`) when it exists. Install
> the packages above into that same interpreter
> (`venv\Scripts\python.exe -m pip install ...`) and run `pip install -r
> backend/requirements.txt` there as well, otherwise `/api/floorplan/ai/status`
> reports the AI layer as unavailable (or the app fails to import the report
> modules) even though the system Python has them.
>
> **Docker vs host.** `docker compose up` builds the backend from
> `backend/requirements.txt` only (FastAPI + OpenCV + Elmer FEM); it does not
> include `torch`/`ultralytics`/`transformers`, and the Windows
> `llama-mtmd-cli.exe` bundle cannot execute inside the Linux container. The
> container therefore reports `yolo26.available: false` and degrades cleanly
> to the OpenCV engine. For the full AI layer run the backend natively with
> `python run_backend.py` (or install `requirements-ai.txt` + CPU torch in the
> image yourself and point Qwen at an OpenAI-compatible server via
> `AASHRAY_QWEN_VL_BASE_URL`, or a Linux llama.cpp build).

### YOLO26 weights

Resolution order:

1. `AASHRAY_YOLO26_MODEL` env path (fine-tuned checkpoint).
2. `backend/models/floorplan_yolo26.pt` (fine-tuned checkpoint).
3. `backend/models/yolo26n.pt` — generic COCO weights downloaded automatically
   by Ultralytics on first use. These do **not** know architectural classes, so
   the result is flagged `domain_trained: false` and the UI says so.

To detect walls/doors/windows/rooms/dimensions/stairs, train or place a YOLO26
checkpoint with the class order
`wall, door, window, room, dimension, stair` at
`backend/models/floorplan_yolo26.pt` (or set `AASHRAY_YOLO26_MODEL`).
`backend/training/train_yolo26_floorplan.py` fine-tunes `yolo26n.pt` on the
generated floor-plan dataset and installs the best weights there; see
[`backend/training/README.md`](training/README.md) for both the YOLO26 and the
Qwen2.5-VL LoRA training pipelines.

### Qwen2.5-VL backends

Selection order (override with `AASHRAY_QWEN_VL_BACKEND`):

1. `AASHRAY_QWEN_VL_BASE_URL` → OpenAI-compatible server (Ollama, vLLM,
   llama-server). Recommended on GPU machines.
2. `llamacpp` — local `llama-mtmd-cli` + GGUF files (auto-selected when the
   setup script has been run). Practical on CPU-only PCs.
3. `transformers` — local `Qwen/Qwen2.5-VL-3B-Instruct` via Transformers
   (needs ~7.5 GB of weights; enable download with
   `AASHRAY_QWEN_VL_AUTO_DOWNLOAD=1`, or pre-cache it). A local fine-tuned
   merged model directory set as `AASHRAY_QWEN_VL_MODEL` is auto-selected
   before llama.cpp.

## Training

Both models are trained from the same synthetic floor-plan generator (exact
ground-truth boxes + JSON understanding) in
[`backend/training/README.md`](training/README.md):

- **YOLO26** — `backend/training/train_yolo26_floorplan.py` fine-tunes
  `yolo26n.pt` for `wall, door, window, room, dimension, stair` and installs
  `backend/models/floorplan_yolo26.pt` (runs on CPU).
- **Qwen2.5-VL** — `backend/training/train_qwen_vl_lora.py` performs QLoRA /
  LoRA SFT on the JSON building-understanding schema (requires a CUDA GPU;
  `--tiny-smoke` checks the pipeline on CPU with a tiny random config). Use
  [`backend/training/qwen2_5_vl_floorplan_colab.ipynb`](training/qwen2_5_vl_floorplan_colab.ipynb)
  on a Colab T4, then serve the merged model with vLLM or Transformers.

The current installed YOLO26 checkpoint, held-out test metrics, per-class
breakdown, known limitations and the Qwen training status are recorded in
[`backend/training/MODEL_STATUS.md`](training/MODEL_STATUS.md), generated from
the training artefacts by `backend/training/write_model_status.py`.

## Environment variables

See `backend/.env.example` for the full list:

| Variable | Default | Purpose |
|---|---|---|
| `AASHRAY_FLOORPLAN_AI_MODE` | `auto` | Default AI mode when the request does not specify `ai_mode`. |
| `AASHRAY_FLOORPLAN_OCR` | `1` | Set `0` to disable printed-dimension OCR and printed room-name reading. |
| `AASHRAY_YOLO26_MODEL` | — | Path to a fine-tuned YOLO26 checkpoint. |
| `AASHRAY_YOLO26_CONF` | `0.25` | Detection confidence threshold. |
| `AASHRAY_YOLO26_DEVICE` | `cpu` | `cpu` or `cuda:0`. |
| `AASHRAY_QWEN_VL_MODE` | `auto` | `auto` or `off`. |
| `AASHRAY_QWEN_VL_BACKEND` | `auto` | `auto`, `llamacpp`, `transformers`, `openai`. |
| `AASHRAY_QWEN_VL_GGUF_MODEL` | `backend/models/qwen2.5-vl-3b/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf` | GGUF model path. |
| `AASHRAY_QWEN_VL_MMPROJ` | `backend/models/qwen2.5-vl-3b/mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf` | Vision projector path. |
| `AASHRAY_QWEN_VL_LLAMACPP_BIN` | `backend/models/llama.cpp/llama-mtmd-cli.exe` | Override CLI path. |
| `AASHRAY_QWEN_VL_THREADS` | `0` | CPU threads for llama.cpp (0 = default). |
| `AASHRAY_QWEN_VL_CTX` | `8192` | Context size for llama.cpp. |
| `AASHRAY_QWEN_VL_MAX_NEW_TOKENS` | `768` | Generation cap. |
| `AASHRAY_QWEN_VL_TIMEOUT_S` | `300` | Per-request timeout. |
| `AASHRAY_QWEN_VL_BASE_URL` | — | OpenAI-compatible server URL. |
| `AASHRAY_QWEN_VL_API_KEY` | — | Bearer token for the server. |
| `AASHRAY_QWEN_VL_ENABLED` | `1` | Set `0` to disable local inference. |
| `AASHRAY_QWEN_VL_MODEL` | `Qwen/Qwen2.5-VL-3B-Instruct` | Transformers model id / server model name. |
| `AASHRAY_QWEN_VL_AUTO_DOWNLOAD` | `0` | Allow implicit HF download for the Transformers backend. |
| `AASHRAY_QWEN_VL_DTYPE` | `bfloat16` | Transformers dtype (falls back to float32). |
| `AASHRAY_QWEN_VL_MAX_PIXELS` | `802816` | Transformers vision token budget. |

## Tests

```powershell
$env:PYTHONPATH="."
python -m pytest backend/tests/test_floorplan_ai.py backend/tests/test_floorplan_service.py -q
```

Inference is mocked in the unit tests; they cover JSON parsing/normalisation,
image→envelope coordinate mapping, hint matching, fallbacks, persistence
trimming, preview drawing, endpoint wiring and the llama.cpp output parser.
