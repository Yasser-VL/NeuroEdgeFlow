# NeuroEdgeFlow

**Adaptive edge-cloud inference for real-time object detection.** NeuroEdgeFlow runs YOLOv5su detection on an NVIDIA Jetson TX2 and decides at runtime whether each frame is processed locally or offloaded to a GPU server running Triton Inference Server, based on live network and device telemetry. It was developed as a Master's thesis project (Networks and Distributed Systems, Université Constantine 2).

## Results

| Mode | Throughput | Latency |
|---|---|---|
| Always cloud | 4.4 FPS | 195.3 ms |
| **Adaptive** | **11.7 FPS** | **51.4 ms** |
| Always edge | 29.6 FPS | 50 ms |

The adaptive policy improves throughput by **164.7% over always-cloud** at about a quarter of its latency, and sends less data over the network (63.7 MB versus 89.4 MB over a 10-minute run).

The XGBoost regulator reaches an **AUC of 0.927** on a temporal 70/15/15 split (see `metadata.json`), with about 19 ms of decision overhead.

## How it works

```
            ┌──────────────────────── Jetson TX2 (edge) ────────────────────────┐
 camera ──► │ frame queue ──► adaptive engine ──► LOCAL: TensorRT (FP16)         │
            │                    ▲   │                                           │
            │ network_monitor ───┘   └──► CLOUD: JPEG over HTTP ─────────┐       │
            │ jetson_exporter ──► Prometheus ──► Grafana                 │       │
            └────────────────────────────────────────────────────────────┼───────┘
                                                                         ▼
                              GPU server:  server_proxy_v2 (Flask) ──gRPC──► Triton (YOLOv5su)
                                              ▲ linked over WireGuard VPN
```

1. **Sensing.** `network_monitor.py` measures RTT, bandwidth, inference time and error rate in a background thread. `jetson_exporter.py` reads GPU, CPU, temperature, RAM and power from the Jetson. Both are exposed to Prometheus.
2. **Deciding.** `adaptive_engine.py` polls the current conditions and asks a regulator for a mode. A switch only happens after three consecutive agreeing signals (hysteresis), so one outlier reading cannot flip the mode. The engine starts in LOCAL as a fail-safe and falls back to it when the network degrades.
3. **Acting.** `main_pipeline.py` runs frame capture and the engine control loop in background threads while the main thread runs inference, so a mode switch never blocks the frame stream. Each frame is routed to the edge (`edge_pipeline.py`) or the cloud (`cloud_infer_jpeg_v2.py`).
4. **Transport.** Frames are sent to the server as JPEG (about 269 KB) instead of a raw 4.9 MB tensor, which cut cloud round-trip time from over 8 s to about 565 ms.

### Regulators

All three expose the same `predict()` signature, so the engine can swap them by changing one import.

| Module | Approach |
|---|---|
| `rule_regulator.py` | Transparent threshold rules over RTT, bandwidth, error rate, GPU load and temperature, CPU load. The baseline. |
| `neural_regulator.py` | Earlier learned-model experiment (random forest / MLP from `rf_model.json` / `model_weights.json`). Kept for reference; superseded by the XGBoost regulator and not exercised by the test suite. |
| `xgboost_regulator.py` | XGBoost classifier (`best_model.json`, `scaler_params.json`, `metadata.json`) over lagged and rolling-window telemetry features. |

## Repository guide

| Group | Files |
|---|---|
| Pipeline | `main_pipeline.py`, `edge_pipeline.py`, `cloud_client.py`, `adaptive_engine.py` |
| Cloud side | `server_proxy_v2.py`, `cloud_infer_jpeg_v2.py` |
| Sensing and monitoring | `network_monitor.py`, `jetson_exporter.py`, `make_timeline_panel.py` |
| Regulators and models | `rule_regulator.py`, `neural_regulator.py`, `xgboost_regulator.py`, model and scaler JSON files |
| Training data and training | `collect_training_data.py`, `dual_inference_collector.py`, `train_temporal.py` |
| Evaluation | `compare_modes.py`, `analyze_session.py`, `rule_based_runner.py`, `load_generator.py`, `compression_benchmark.py` |
| Tests | `test_decide.py`, `test_integration.py` (offline, run in CI); `test_brain.py`, `test_jetson_to_triton.py` (need the live server) |
| Documentation | [`docs/PROJECT_DOCUMENTATION.md`](docs/PROJECT_DOCUMENTATION.md): full design write-up |

## Running it

The edge scripts target a Jetson TX2 (JetPack R32.7.6, Python 3.6) and default to the lab server address `10.0.20.10`. Override it without editing code: `export NEF_SERVER_IP=<server ip>` (and `NEF_TRITON_URL=<ip>:8001` for the compression benchmark).

On the GPU server:

```bash
pip install -r requirements-server.txt
python3 server_proxy_v2.py          # listens on :5000, talks to Triton on localhost:8001
```

On the Jetson:

```bash
OPENBLAS_CORETYPE=ARMV8 python3 main_pipeline.py     # adaptive pipeline
OPENBLAS_CORETYPE=ARMV8 python3 test_decide.py       # unit tests, no hardware needed
python3 test_integration.py                          # pipeline tests with camera/Triton stubbed
```

Offline analysis and training dependencies are in `requirements-analysis.txt`; `requirements-dev.txt` is enough to run the tests.

## Tech stack

Python · YOLOv5su · TensorRT · NVIDIA Jetson TX2 · Triton Inference Server · gRPC · Flask · XGBoost · SHAP · WireGuard · Prometheus · Grafana · Docker · NetEm
