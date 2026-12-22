# RoadWatch AI

**Road Hazard Intelligence, Atomic Spatial-Visual Deduplication & Roughness Telemetry Platform**

[![Live Demo](https://img.shields.io/badge/Live_Demo-Render-0b6e7f?style=for-the-badge)](https://roadwatch-ai-huv6.onrender.com)
[![API Docs](https://img.shields.io/badge/Swagger_Docs-/docs-16a1b8?style=for-the-badge)](https://roadwatch-ai-huv6.onrender.com/docs)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

> **Live Public App (anyone can open & upload images):** https://roadwatch-ai-huv6.onrender.com  
> *(Note: Render free-tier instances sleep after inactivity, so the first request after a pause may take ~30–50 seconds to wake up.)*

RoadWatch AI is an original, clean-architecture FastAPI platform inspired by hybrid edge-cloud road-monitoring systems. It analyzes uploaded road imagery, deduplicates multi-user hazard reports using a three-stage spatial + heading + cosine similarity pipeline, computes numerically stable Z-axis road roughness indices via Welford's online algorithm, and gates civic alerts with a 48-hour geospatial cooldown.

> **Honest Inference & Deployment Scope**
>
> - **Local Windows mode:** Uses classical **OpenCV + NumPy contour/edge heuristics** and **96-D L2-normalized descriptors** on SQLite (WAL mode). Outputs are clearly labeled as *heuristic previews*, not neural detections or metric depth.
> - **Linux / Google Colab mode:** Includes a lazy `ResNet50Embedder` (2048-D) and pluggable backend slot (`ROADWATCH_VISION_BACKEND=torch`) for RF-DETR / SegFormer / Depth Anything V2 (see [colab_neural_pipeline.md](notebooks/colab_neural_pipeline.md)).
> - **Production Database:** Includes [postgis_pgvector.sql](database/postgis_pgvector.sql) with native PostGIS `ST_DWithin`, `pgvector` `<=>` cosine distance, explicit `::geography` trigger cast, and atomic `FOR UPDATE` RPCs.

---

## Live Console Screenshots

### Analyze, Interactive 3D RANSAC Depression Viewer & Video Keyframe Dedup
![RoadWatch AI Analyze, 3D Surface Preview, and Video Upload](docs/screenshots/analyze_3d_video.png)

### Interactive Hazard Map & Color-Coded Roughness Heatmap Polyline
![RoadWatch AI Hazard Map and Roughness Heatmap](docs/screenshots/hazard_map_heatmap.png)

### Complaint Desk (`OPEN → REPORTED → RESOLVED`) & 48h Civic Alert Audit Log
![RoadWatch AI Complaint Desk and Civic Alerts](docs/screenshots/alerts_complaints.png)

### Z-Axis Accelerometer Roughness Telemetry (Welford `ddof=1`)
![RoadWatch AI Roughness Telemetry Chart](docs/screenshots/roughness_telemetry.png)

---

## Architecture

```text
Road Image / Mobile Telemetry (GPS, Heading, IMU Z-Axis)
                        │
                        ▼
               FastAPI Service (app/main.py)
   ┌────────────────────┼────────────────────┐
   ▼                    ▼                    ▼
Vision Service    Roughness Engine     Alert Gate
(OpenCV local /   (Welford ddof=1      (48h geospatial
 PyTorch Colab)    sample std dev)      cooldown + SMTP)
   │                    │                    │
   ▼                    │                    │
Embeddings              │                    │
(96-D local /           │                    │
 ResNet50 2048-D)       │                    │
   │                    │                    │
   ▼                    ▼                    ▼
Atomic 3-Stage Dedup (Haversine ≤ 8m · Heading ≤ 45° · Best Cosine ≥ 0.85)
   │
   ├── Local: SQLite (WAL + IMMEDIATE transactions, strict JSON embeddings)
   └── Prod:  PostgreSQL + PostGIS + pgvector (database/postgis_pgvector.sql)
```

---

## Key Engineering Improvements

| Area | Improvement |
| :--- | :--- |
| **Security** | Zero `eval()` (strict JSON decoding locally, native `pgvector` in Postgres), zero hardcoded personal disk paths, explicit CORS origin allowlist, `10 MB` upload cap, safe path-traversal check on deletes. |
| **Deduplication** | Picks the **best** cosine similarity match (not first match above threshold), increments `report_count` atomically inside a transaction (`FOR UPDATE` in Postgres), and handles `NULL` embeddings safely. |
| **Numerical Stability** | Uses **Welford's online algorithm** (`ddof=1` sample std dev) instead of naive sum-of-squares variance, eliminating catastrophic cancellation on large offsets. |
| **Civic Alerts** | Ships complete `check_recent_complaint()` SQL RPC in migrations and defaults to `DRY_RUN` audit logging (`ENABLE_EMAIL_ALERTS=false`). |

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/healthz` | Service health, active vision backend, embedder info |
| `GET` | `/api/overview` | Aggregated KPI metrics & active dedup thresholds |
| `POST` | `/api/analyze` | Multipart road image upload + heuristic analysis + atomic dedup + alert gate |
| `GET` | `/api/detections` | List deduplicated hazards (`?severity=`, `?limit=`) |
| `GET` | `/api/detections/{id}` | Fetch single detection |
| `DELETE` | `/api/detections/{id}` | Delete detection and clean up owned upload files |
| `POST` | `/api/telemetry` | Compute & log Welford Z-axis roughness (`z_samples` or `roughness_override`) |
| `GET` | `/api/telemetry` | Fetch IMU roughness logs |
| `POST` | `/api/telemetry/simulate` | Seed 18 synthetic patrol corridor points for chart/map preview |
| `GET` | `/api/alerts` | Civic alert cooldown audit log |

Interactive OpenAPI docs are served at **`/docs`**.

---

## Quick Start (Local)

```powershell
cd roadwatch-ai
pip install -r requirements.txt
copy .env.example .env
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`.

## Project Modules (Matching Full Hybrid Edge-Cloud Architecture)

| Component | Path | Status on Local Windows PC |
| :--- | :--- | :--- |
| FastAPI Server + Ops Console | `app/main.py`, `app/static/` | Live & verified |
| OpenCV Heuristic + 96-D Dedup | `app/services/vision.py`, `embeddings.py`, `dedup.py` | Live & verified |
| RF-DETR + SegFormer Road Masking | `app/services/neural_pipeline.py`, `notebooks/roadwatch_colab.ipynb` | Road-mask filter tested locally; PyTorch runs on Linux/Colab |
| Flutter Mobile GPS/IMU Node | `mobile_edge_app/` (`WelfordRingBuffer`, `SensorNode`, `RoadWatchApiClient`) | Complete source (compile on machine with Flutter SDK) |
| Cloudflare Tunnel Edge-Cloud | `infrastructure/cloudflared/` + `GET /api/edge/ping` | Scripts/config ready (install `cloudflared` to expose) |
| PostGIS + `pgvector` + Supabase | `database/postgis_pgvector.sql`, `app/services/supabase_store.py` | SQL + adapter ready (add Supabase creds in `.env`) |
| SMTP Civic Alerts + 48h Gate | `app/services/alerts.py` | `DRY_RUN` verified locally (set `ENABLE_EMAIL_ALERTS=true` for SMTP) |
| Z-Axis Roughness Heatmap | `app/services/roughness.py` + Leaflet color-coded polyline | Live & verified |
| 3D RANSAC Surface Preview Viewer | `app/services/geometry_3d.py` + interactive HTML5 3D Canvas | Live & verified (relative relief proxy) |
| Patrol Video Upload & Dedup | `POST /api/analyze/video` (`cv2.VideoCapture` keyframes) | Live & verified |
| Complaint Desk Workflow | `/api/complaints` (`OPEN → REPORTED → RESOLVED`) | Live & verified |

## Tests & Evaluation Harness

```powershell
python -m unittest discover -s tests -v
python evals/run_evals.py
```

#### Measured Benchmark Results (Local Synthetic Suite)

Measured via `python evals/run_evals.py` on Windows Python 3.13 (CPU):

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Tests Passed** | `16 / 16` | Dedup, 3D RANSAC, road mask, Welford stability, alert cooldown, video & complaint E2E |
| **Dedup Precision / Recall / F1** | `1.00 / 1.00 / 1.00` | `10` synthetic scenes (`TP=5, FP=0, TN=5, FN=0`); replace with labeled field data for production claims |
| **Welford Abs Error (normal & `1e9` offset)** | `0.0` | Matches `numpy.std(..., ddof=1)` |
| **`/api/analyze` Latency** | P50 `67.3 ms` · P95 `95.44 ms` | `10` warm runs on `480×320` synthetic JPEG |

---

## Deploy Publicly (Docker / Render / Hugging Face Spaces)

A ready-to-deploy [Dockerfile](Dockerfile) and [render.yaml](render.yaml) are included. Connect this repository to Render (Docker web service) or Hugging Face Spaces to obtain a public HTTPS URL anyone can open.

## License

Released under the [MIT License](LICENSE).
