# ImageQC

An image quality and defect detection system. Upload a photograph, get back a quality score, a label, detected issues, and a heatmap showing which regions drove the prediction.

Built with a hybrid AI approach: a Random Forest trained on engineered computer vision features runs alongside a compact CNN trained with PyTorch. Their predictions are fused using weights tuned on the validation set. The CNN produces Grad-CAM heatmaps so you can see what the model is actually looking at.

---

## Architecture

```
Image upload (JPEG / PNG / BMP / TIFF / WebP)
        |
        v
 File validation + OpenCV integrity check
        |
        +---------------------------+
        |                           |
        v                           v
 27 CV features               Compact CNN
 (sharpness, exposure,        (PyTorch, 30 epochs,
  noise, saturation,           plain Conv2d)
  texture, corruption)              |
        |                           |
        v                           v
 Random Forest              Softmax probabilities
 classifier                 + Grad-CAM heatmap
        |                           |
        +---------------------------+
                    |
                    v
        Weighted fusion (RF=0.65 CNN=0.35)
        Weights grid-searched on val set
                    |
                    v
        Quality score (0-100)
        Label: ACCEPTABLE / DEGRADED / DEFECTIVE
        Detected issues with severity and confidence
                    |
                    v
        FastAPI response + SQLite persistence
```

---

## Results

All variants evaluated on the same 832-image test set in a single run. Metrics across files are consistent.

```
Variant               Val Acc   Val F1   Test Acc   Test F1   Test AUC
-----------------------------------------------------------------------
CV features only       0.4808   0.4718    0.4603    0.4506      N/A
Random Forest          0.8918   0.8842    0.8474    0.8362    0.9556
CNN only               0.4675   0.4470    0.4471    0.4237    0.7175
Hybrid fusion          0.8918   0.8846    0.8450    0.8358    0.9465
```

The RF carries most of the weight. The CNN adds value in detecting spatial defects (patches, scratches) that the feature extractor misses.

Test set confusion matrix (Random Forest):

```
                ACCEPTABLE   DEGRADED   DEFECTIVE
ACCEPTABLE          151          37          20
DEGRADED              7         321           8
DEFECTIVE            24          31         233
```

Test set confusion matrix (Hybrid):

```
                ACCEPTABLE   DEGRADED   DEFECTIVE
ACCEPTABLE          159          34          15
DEGRADED             15         312           9
DEFECTIVE            28          28         232
```

---

## Detected Issues

| Issue | Detection |
|---|---|
| Blur | Laplacian variance below val-fitted threshold |
| Underexposure | Mean brightness + dark pixel ratio |
| Overexposure | Mean brightness + bright pixel ratio |
| Noise | Noise residual std above p90 of val ACCEPTABLE images |
| Corruption | Extreme pixel ratio above val-fitted threshold |
| Visual defect | CNN spatial attention (patches, scratches, color artifacts) |

Issue thresholds are fitted on the validation set. The fitting method and values are saved in `artifacts/issue_thresholds.json`.

`mean_block_variance` was evaluated as a corruption signal and dropped. On real natural images, high-texture clean photographs have higher block variance than some degraded images, so it produced more false positives than true positives.

---

## Failure Cases

**Clean JPEG misclassified as DEFECTIVE.** The RF votes DEFECTIVE on sharp natural photographs with visible texture. The feature `noise_residual_std` on a clean compressed JPEG sits around 8, which the RF associates with defects because the synthetic training degradations produce similar values. The CNN partially corrects this but the RF weight (0.65) dominates. Fix: train on a larger and more diverse set of real clean photographs.

**Blended degradations.** When an image has two or more issues simultaneously (e.g. blur + noise), the issue detector reports the dominant one and may miss the secondary. The RF sees the combined feature vector and classifies correctly, but the per-issue thresholds are calibrated on single degradations.

**Low-resolution inputs.** Images smaller than 64px produce unreliable Laplacian variance. The API accepts them but results should not be trusted below that size.

**Grad-CAM resolution.** The CNN's final feature map is 28x28 before upsampling to 224x224. The heatmap is correct in direction but spatially coarse.

---

## Setup

### Prerequisites

- Python 3.10 or later
- Node 20 or later
- Docker and Docker Compose (for containerised deployment)

### Train models

Training must be run before starting the application. Artifacts are committed to the repository for Docker cold-start, but you should retrain on your own hardware for best results.

```bash
# Install Python dependencies
pip install -r backend/requirements.txt

# Run full training pipeline
python ml/train_all.py
```

The pipeline runs in order: fetch source images, generate dataset, train Random Forest, train CNN (30 epochs), run ablation study and tune fusion weights. On a GPU this takes around 15 minutes. On CPU plan for 2 to 3 hours.

### Run locally

```bash
# Backend
cd backend
uvicorn main:app --reload --port 8000

# Frontend (separate terminal)
cd frontend
npm install
npm run dev
# Opens at http://localhost:5173
```

### Docker

```bash
# Build and start everything
docker-compose up --build

# Frontend: http://localhost:3000
# API:      http://localhost:8000
# API docs: http://localhost:8000/docs
```

The trained artifacts are baked into the Docker image via `COPY artifacts /app/artifacts`. There is no volume mount that could shadow them. The health endpoint returns 503 if models failed to load, 200 when both are ready.

---

## API

### POST /api/analyze

Upload a single image for analysis.

```bash
curl -X POST http://localhost:8000/api/analyze \
  -F "file=@photo.jpg"
```

Response:

```json
{
  "analysis_id": "uuid",
  "quality_score": 74,
  "quality_label": "DEGRADED",
  "issues": [
    {"type": "blur", "severity": "medium", "confidence": 0.81}
  ],
  "statistics": {
    "laplacian_variance": 94.3,
    "mean_brightness": 121.4,
    "noise_residual_std": 7.2
  },
  "model_predictions": {
    "rf":     {"label": "DEGRADED", "confidence": 0.78},
    "cnn":    {"label": "DEGRADED", "confidence": 0.61},
    "hybrid": {"label": "DEGRADED", "confidence": 0.72, "fusion_weights": {"rf": 0.65, "cnn": 0.35}}
  },
  "heatmap_url": "/api/heatmaps/uuid.jpg",
  "processing_time_ms": 187.4,
  "created_at": "2024-08-29T10:30:00"
}
```

Score bands: ACCEPTABLE >= 70, DEGRADED 35-69, DEFECTIVE <= 34. The score is always consistent with the label.

### POST /api/analyze/batch

Upload up to 20 images in one request.

```bash
curl -X POST http://localhost:8000/api/analyze/batch \
  -F "files=@a.jpg" -F "files=@b.jpg"
```

### GET /api/history

Paginated analysis history.

```
GET /api/history?page=1&page_size=20
```

### GET /api/history/{analysis_id}

Retrieve a specific past analysis.

### GET /api/heatmaps/{filename}

Serve a Grad-CAM overlay image.

### GET /api/health

Returns 200 with `{"status": "ok"}` when both models are loaded. Returns 503 otherwise.

---

## Project layout

```
image-quality-app/
├── backend/
│   ├── api/routes.py           all API endpoints
│   ├── db/database.py          SQLAlchemy models, SQLite
│   ├── models/schemas.py       Pydantic response schemas
│   ├── services/               inference service wrapper
│   ├── utils/                  file validation
│   ├── tests/                  59 tests (API, features, real inference)
│   ├── main.py                 FastAPI app
│   └── Dockerfile
├── frontend/
│   ├── src/pages/              AnalyzePage, HistoryPage
│   ├── src/components/         QualityScore, IssueCard, HeatmapView, etc.
│   ├── src/api/client.js       fetch wrapper
│   └── Dockerfile
├── ml/
│   ├── training/
│   │   ├── fetch_source_images.py    downloads real photographs
│   │   ├── generate_dataset.py       synthetic degradations from real photos
│   │   ├── feature_extractor.py      27 CV features
│   │   ├── cnn_model.py              CompactQualityCNN + Grad-CAM
│   │   ├── train_rf.py               Random Forest training
│   │   └── train_cnn.py              CNN training
│   ├── inference/
│   │   └── hybrid_engine.py          fusion engine used by the API
│   ├── evaluation/
│   │   └── ablation_study.py         single-run evaluation of all variants
│   └── train_all.py                  master training script
├── artifacts/                  trained models (committed, not gitignored)
│   ├── rf/rf_model.pkl
│   ├── cnn/cnn_best.pth
│   ├── fusion_weights.json
│   └── issue_thresholds.json
├── samples/                    10 example images (clean through defective)
├── docker-compose.yml
├── .env.example
└── README.md
```

---

## Reproducing results

```bash
# Set random seed (already set in all scripts, documented here for reference)
# RANDOM_SEED = 42 in generate_dataset.py, train_rf.py, train_cnn.py

# Full pipeline
python ml/train_all.py

# Individual steps
python ml/training/fetch_source_images.py
python ml/training/generate_dataset.py
python ml/training/train_rf.py
python ml/training/train_cnn.py
python ml/evaluation/ablation_study.py
```

`generate_dataset.py` exits with a non-zero code and a clear error message if fewer than 50 source images are found. All manifests use absolute paths. Train, val, and test splits are made on source images before generating degradations so no augmented variant of a source image appears in a different split.

---

## Environment variables

```
ARTIFACTS_DIR       path to trained model artifacts (default /app/artifacts)
HEATMAPS_DIR        path to write Grad-CAM outputs (default /app/heatmaps)
DATABASE_URL        SQLAlchemy connection string (default sqlite:////app/data/image_quality.db)
ALLOWED_ORIGINS     comma-separated CORS origins
MAX_UPLOAD_SIZE_MB  maximum upload size in megabytes (default 20)
VITE_API_BASE_URL   backend URL for the React frontend (default http://localhost:8000)
```
