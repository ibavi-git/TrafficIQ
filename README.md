# 🚦 TrafficIQ: Explainable Adaptive Traffic Signal Control for 4-Way Intersections

> Detects and tracks vehicles on real intersection footage, measures per-approach demand, recommends signal timings with a human-readable reason, and explains the AI's view of the scene with Grad-CAM, served through a live web dashboard. Control quality is evaluated in a simulator against fixed-time signals.

---

## 1. Project Summary

Most traffic-vision projects stop at boxes and counts. TrafficIQ goes further in two directions:

1. **Perception on real footage:** YOLOv8 detection and ByteTrack tracking feed per-approach (N/S/E/W) measurements, with a Vision Transformer (ViT) and Grad-CAM providing visual explanations.
2. **Control that can be proven:** recorded video cannot react to a signal change, so the adaptive controller is evaluated in a 2D intersection simulator. Fixed-time and adaptive controllers run on identical seeded traffic, and average wait time, queue length and throughput are compared.

**Explainability is the main idea:** every signal decision carries a structured reason (for example, *"North green extended: queue 14 vs 3 on East"*) and, as the project matures, the matching Grad-CAM evidence.

**Not goals:** edge/CPU-first optimization (ONNX, quantization, OpenVINO) and physical signal hardware. A larger YOLO model and a GPU (e.g. Colab T4) are fine.

---

## 2. Current Status

Status is tracked in `docs/PROGRESS.md`, which is the source of truth if it differs from this table.

| Area | Status |
|---|---|
| YOLOv8 detection, ByteTrack tracking | Done |
| Line-crossing counts, congestion, stopped-vehicle analysis | Done |
| N/S/E/W approach regions, approach observer (fresh/stale/missing) | Done |
| Two-phase adaptive signal controller (min/max green, yellow, all-red, starvation guard, emergency request API) | Done |
| Seeded fixed-time vs adaptive comparison | Done, **point-queue model only (no moving cars)** |
| ViT feature extraction, YOLO+ViT feature fusion (offline) | Done |
| Grad-CAM on pretrained ViT representation | Done, **explains a pretrained component, not yet a scene classifier or the signal decision** |
| FastAPI upload / controller / XAI / WebSocket API | Done |
| React dashboard | Done |
| Queue length and waiting time from real video | **In progress** |
| 2D signal-reactive simulator + evaluation report | **Planned** |
| Scene-context classifier; Grad-CAM tied to each decision | **Planned** |
| Detector for local vehicles (autos/rickshaws) and aerial views | **Planned** (current model misses both) |
| Emergency-vehicle detection | **Planned** (only a request API exists) |
| Hourly traffic forecast (M10) | Supplementary, **not** intersection demand |

---

## 3. System Architecture

```
 Real 4-way footage
        │
        ▼
 YOLOv8 detection ─► ByteTrack
                        │
        ┌───────────────┴────────────────┐
        ▼                                ▼
 N/S/E/W approach regions        ViT scene features ─► Fusion
        │                                │
        ▼                                ▼
 Per-approach demand              Grad-CAM evidence
 (count, queue, wait)                    │
        │                                │
        ▼                                │
 Adaptive signal controller              │
        │                                │
        ▼                                ▼
 Decision + structured reason ──► FastAPI WebSocket ──► React dashboard
        │
        ▼
 2D simulator: fixed-time vs adaptive on identical seeded traffic
```

---

## 4. Tech Stack

| Layer | Choice |
|---|---|
| Language | Python 3.11 / 3.12 |
| Detection and tracking | Ultralytics YOLOv8, ByteTrack |
| Transformer | PyTorch + Hugging Face (`google/vit-base-patch16-224`) |
| Explainability | Grad-CAM |
| Backend | FastAPI, Pydantic, WebSocket |
| Frontend | React + Vite |
| Simulator (planned) | Headless pure-Python engine, rendered in the dashboard |

---

## 5. Repository Layout

```
ai-core/        detection, tracking, traffic analysis, vit, fusion, xai, validation
backend/        FastAPI app: api, services, controller, prediction, tests
frontend/       React dashboard
docs/           PROGRESS.md and project documents
models/         trained/auxiliary model files
samples/        sample clips (not committed)
```

A cleaner target layout (signal, simulation and evaluation as separate modules under `ai-core/`) is part of the roadmap.

---

## 6. Setup

```bash
# Python 3.11 or 3.12 recommended
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install torch torchvision          # add --index-url https://download.pytorch.org/whl/cpu if no GPU
pip install -r requirements.txt

# backend
uvicorn backend.main:app --reload

# frontend
cd frontend
npm install
npm run dev
```

Run the unit tests:

```bash
python -m unittest backend.tests.test_approach_observer backend.tests.test_signal_controller backend.tests.test_video_controller_integration backend.tests.test_traffic_processor_xai -v
```

---

## 7. Roadmap

1. Real-video queue and waiting-time measurement per approach
2. Controller refactor into `ai-core/signal/` with a structured decision object and full state-machine tests
3. 2D simulator and fixed-time vs adaptive evaluation (multiple seeds, mean ± std)
4. Scene-context classifier, YOLO+ViT fusion, Grad-CAM attached to each decision
5. Dashboard integration (real feed, approach metrics, signal state, reason, Grad-CAM, simulator view)
6. Detector improvement for local vehicles and aerial views; emergency-vehicle override

### Evaluation plan

| Category | Metrics |
|---|---|
| Detection | mAP@50, precision, recall (per vehicle class) |
| Control (simulator) | average wait, per-approach wait, average and max queue, throughput, starvation incidents |
| Explainability | Grad-CAM shown with each decision; qualitative review |

---

## 8. Limitations

- Grad-CAM currently highlights what a pretrained ViT attends to. It is **not** proof of why a signal decision was made.
- Adaptive vs fixed-time results come from a simulator with seeded synthetic demand and should not be read as real-world performance.
- The detector does not yet handle autos/rickshaws or top-down views.
- The hourly forecast (M10) uses a separate dataset and is not intersection demand.

---

## 9. Attribution

Some design ideas (calibrated approach regions, ring-based phase sequencing, min/max green, readable reason strings) were studied from [akhil-codec/TrafficSENSE](https://github.com/akhil-codec/TrafficSENSE). That repository has no license, so **no code from it is included here**; any related logic in TrafficIQ is independently written. Credit to the original author for the ideas.
