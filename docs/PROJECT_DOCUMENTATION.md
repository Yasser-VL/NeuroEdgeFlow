# NeuroEdgeFlow-Jetson: Complete Project Explanation

## PROJECT OVERVIEW

**NeuroEdgeFlow** is a hybrid edge-cloud AI inference system for NVIDIA Jetson devices that intelligently routes YOLO object detection frames between:
- **Local inference** (TensorRT FP16 on Jetson GPU)
- **Cloud inference** (Triton server via JPEG HTTP proxy)

The system **adaptively decides** which path to use based on network conditions (RTT, bandwidth), hardware load (GPU%, CPU%, temperature), and measured latencies. This is the dissertation project: comparing **rule-based**, **Random Forest**, and **XGBoost** decision strategies.

---

## ARCHITECTURE: THREE THREADS, ONE QUEUE

```
┌─────────────────────────────────────────────────────────────┐
│                     MAIN PIPELINE                            │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  Thread 1: FrameCapture (GStreamer subprocess)               │
│  ├─ Reads camera frames continuously                        │
│  ├─ Puts into bounded queue (maxsize=2)                     │
│  └─ NEVER BLOCKS — drops oldest frame if full              │
│                          ↓                                   │
│                    [Frame Queue]                             │
│                   (maxsize = 2)                              │
│                          ↓                                   │
│  Main Thread: Inference Loop                                │
│  ├─ Pop frame from queue (timeout=1s)                       │
│  ├─ Read engine.current_mode (atomic read)                  │
│  ├─ Route: cloud_infer() or edge_infer()                    │
│  ├─ Draw detections, write CSV                              │
│  └─ Update Prometheus metrics                               │
│                                                               │
│  Thread 2: Adaptive Engine (background)                     │
│  ├─ Every 2 seconds: poll network conditions                │
│  ├─ Call regulator.predict() → CLOUD or LOCAL              │
│  ├─ Apply hysteresis (3 consecutive polls)                  │
│  ├─ Check fallback (3 consecutive cloud errors)             │
│  └─ Update engine._state = new_mode (atomic write)          │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

**Why three threads?**
- Camera capture is **non-blocking** — never waits for inference
- Network polling is **asynchronous** — doesn't interrupt frame processing
- Mode switches are **single atomic writes** — inference loop reads instantly

---

## FILE-BY-FILE BREAKDOWN

### 1. main_pipeline.py — Orchestrator
**Purpose:** Unified adaptive pipeline orchestrating the three threads.

**Key Classes:**
- **`FrameCapture`** — reads frames from camera (GStreamer) or image loop
  - `_gstreamer_loop()` — spawns subprocess, reads raw BGR frames
  - `_image_loop()` — fallback for testing with static image/video file
  - Non-blocking queue design prevents capture stalls

- **`_FPSTracker`** — rolling window FPS calculation
  - Tracks last 30 frame timestamps
  - Returns rolling FPS estimate

**Key Functions:**
- `cloud_infer(frame)` → HTTP POST to Flask proxy, returns (detections, inference_ms)
- `edge_infer(frame)` → calls edge_pipeline.run_one_frame(), returns (detections, inference_ms)
- `_draw(frame, detections)` → overlays bounding boxes with class labels
- `_write_csv(filepath, row_dict)` → appends CSV row (flushed every frame)
- `_init_csv(filepath)` → creates CSV with headers

**Main Loop:**
```python
while True:
    frame = frame_queue.get(timeout=1.0)  # blocks max 1 second
    mode = engine.current_mode             # instant atomic read
    if mode == LOCAL:
        detections, inf_ms = edge_infer(frame)
    else:
        detections, inf_ms = cloud_infer(frame)
    # Draw, log CSV, update metrics
```

**CSV Columns (main_pipeline.csv):**
```
timestamp, frame_id, mode (LOCAL/CLOUD),
encode_ms, inference_ms, decode_ms, total_ms,
num_detections, fps,
cpu_load, ram_usage, gpu_load, gpu_temp,
rtt_ms, bandwidth_kbps, error_rate_pct,
queue_depth, network_ok, bandwidth_ok, fallback_locked
```

---

### 2. adaptive_engine.py — Decision Logic Engine
**Purpose:** Runs offloading decision algorithm every 2 seconds in a background thread.

**Key Classes & Functions:**

**`InferenceMode`** — Mode enum:
```python
LOCAL = "LOCAL"
CLOUD = "CLOUD"
```

**`decide(conditions)`** — Pure decision function (no side effects):
- Input: dict with keys `network_ok`, `bandwidth_ok`, etc.
- Output: `InferenceMode.LOCAL` or `InferenceMode.CLOUD`
- Simple logic: `offload_ok = network_ok AND bandwidth_ok` → CLOUD, else LOCAL

**`decide_with_detail(conditions)`** — Returns (mode, detail_dict) for logging

**`AdaptiveEngine`** — Main state machine class:

| Component | Purpose |
|-----------|---------|
| `__init__(regulator)` | Initialize with decision maker (rule/RF/XGBoost) |
| `start()` | Launch background polling thread |
| `poll_once()` | Single decision cycle (called every 2s) |
| `_check_fallback()` | If cloud failed 3x → lock to LOCAL for 10s |
| `_apply_hysteresis()` | Accumulate same-direction polls; switch after 3 |
| `current_mode` property | Thread-safe read of active mode |

**Hysteresis Logic (Task 04):**
- Requires **3 consecutive** same-direction poll results before switching
- Prevents thrashing when network flickers
- 6-second confirmation window (3 polls × 2s each)

**Fallback Logic (Task 06):**
- If cloud inference fails **3 times consecutively** → lock to LOCAL mode
- Unlock after **5 consecutive healthy polls** (10 seconds of recovery)
- Logged to `fallback_events.csv` with reason, metrics

**CSV Output (adaptive_engine.csv):**
One row per poll (every 2 seconds):
```
timestamp, poll_id, rtt_ms, bandwidth_kbps, cpu_load, ram_usage,
gpu_load, gpu_temp, error_rate_pct, network_ok, bandwidth_ok,
offload_ok, prob, raw_decision, pending_mode, pending_count,
previous_mode, current_mode, transition, push_ok, pipeline_action
```

**Mode Switch Log (mode_switches.csv):**
One row per actual mode switch:
```
timestamp, previous_mode, new_mode, trigger_type (HYSTERESIS/FALLBACK/RECOVERY),
rtt_ms, bandwidth_kbps, error_rate_pct, inference_ms,
polls_confirmed, reason
```

---

### 3. edge_pipeline.py — Local TensorRT Inference
**Purpose:** Runs YOLO inference on Jetson GPU using TensorRT.

**Key Components:**

**TensorRT Lazy Loading:**
```python
_trt_engine   = None      # Singleton engine instance
_trt_context  = None      # Execution context
_bindings     = []        # Input/output host & device buffers
_stream       = None      # CUDA stream for async ops
```

**Functions:**

| Function | Purpose |
|----------|---------|
| `_load_engine()` | Deserializes TensorRT engine from .engine file, allocates CUDA buffers |
| `_preprocess(frame)` | Resizes to 640×640, normalizes to [0,1], returns [1,3,640,640] CHW tensor |
| `_postprocess(output, orig_h, orig_w)` | Decodes YOLO output, applies confidence & NMS filtering, returns (x1,y1,x2,y2,conf,class_id) tuples |
| `run_one_frame(frame)` | Called per frame by main_pipeline.py; returns (detections, inference_ms) |
| `run_loop()` | Legacy standalone blocking loop (Sprint 2 behavior) |

**`_postprocess()` Details:**
1. Parse YOLO output (shape 1×25200×85 for YOLOv5s)
2. Filter by confidence threshold (0.25)
3. Convert from 640-space to image-space coordinates
4. Apply NMS (cv2.dnn.NMSBoxes if available, else NumPy fallback)
5. Return list of (x1, y1, x2, y2, confidence, class_id)

**Stub Mode:**
- If TensorRT unavailable → returns empty detections + 33.7ms delay
- Allows testing without GPU hardware

---

### 4. network_monitor.py — Network Sensing
**Purpose:** Measures RTT, bandwidth, and inference latency; exposes as Prometheus metrics.

**Key Functions:**

| Function | Measurement | Details |
|----------|-------------|---------|
| `_ping_rtt(host, count=4)` | RTT & packet loss | Runs `ping -c 4`, parses avg RTT and % loss |
| `_estimate_bandwidth_kbps(host)` | Bandwidth | TCP socket send 8KB payload to port 8000, measures throughput |
| `set_inference_ms(ms)` | Cloud latency | Called by cloud_client.py after each inference |
| `get_current_conditions()` | **[MAIN API]** | Returns dict: rtt_ms, bandwidth_kbps, error_rate_pct, network_ok, bandwidth_ok |

**Thresholds (single source of truth):**
```python
RTT_THRESHOLD_MS = 200.0       # network_ok if RTT < 200ms
ERROR_THRESHOLD_PCT = 5.0      # network_ok if packet_loss < 5%
BANDWIDTH_THRESHOLD = 100.0    # bandwidth_ok if BW > 100 KB/s
```

**Prometheus Gauges (port 9100):**
```
neuro_rtt_ms                — RTT in milliseconds
neuro_bandwidth_mbps        — Bandwidth in Mbps
neuro_inference_ms          — Last cloud inference time
neuro_error_rate            — Packet loss percentage
```

**CSV Logging (network_monitor.csv):**
```
timestamp, rtt_ms, bandwidth_kbps, bandwidth_mbps,
inference_ms, error_rate_pct, network_ok, bandwidth_ok
```

---

### 5. cloud_infer_jpeg_v2.py — HTTP Client (Sprint 5 Innovation)
**Purpose:** JPEG-based cloud inference via Flask proxy (replaces gRPC).

**Key Achievement:** ~565ms round-trip vs >8000ms raw gRPC (Sprint 3).

**Functions:**

1. **`_encode_jpeg(frame)`** → (jpeg_bytes, encode_ms)
   - Encodes frame to JPEG at quality=50
   - Returns bytes or None on failure

2. **`cloud_infer_jpeg(server_ip, frame)`** — Benchmark mode
   - Fast path: no NMS on server
   - Returns: latency_ms or -1.0 on failure
   - Use for: data collection, ML training

3. **`cloud_infer_jpeg_full(server_ip, frame)`** — Full detection
   - Sends JPEG → proxy → Triton → NMS → returns detections
   - Returns: (detections_list, latency_ms) or (None, -1.0)
   - Detections format: list of dicts with keys {x1, y1, x2, y2, conf, class_id, class_name}
   - Use for: production inference in main_pipeline.py

4. **`test_connection(server_ip)`** → True/False
   - HTTP GET to `/health` endpoint
   - Checks Triton readiness before starting

**Timings Breakdown:**
- JPEG encode: ~10-15 ms
- Network RTT: ~50 ms (ideal) to 200+ ms (degraded)
- Server decode + preprocess + TRT: ~50-80 ms
- NMS + response: ~20 ms
- **Total typical: 130-315 ms** (ideal) to 400+ ms (degraded)

---

### 6. rule_regulator.py — Baseline Decision Logic
**Purpose:** GPU-aware, threshold-based offloading rule (no ML).

**Key Class: `RuleBasedRegulator`**

**Thresholds:**
```python
RTT_MAX_MS = 200.0            # Cloud RTT above this is too slow
ERR_MAX_PCT = 5.0             # Packet loss above this unreliable
BW_MIN_KBPS = 100.0           # Bandwidth below this is starvation
GPU_OFFLOAD_THRESHOLD = 70.0  # GPU% above this → offload
GPU_THERMAL_THRESHOLD = 75.0  # GPU °C above this → thermal risk
CPU_OFFLOAD_THRESHOLD = 60.0  # CPU% above this (safety net)
LATENCY_MARGIN_MS = 30.0      # Cloud must beat local by 30ms+
```

**Decision Logic:**
```
network_healthy = (rtt < 200) AND (error < 5%) AND (bw > 100)
offload_worth_it = (gpu_load > 70) OR (gpu_temp > 75) OR 
                   (cpu > 60) OR (cloud_latency < local_latency - 30)

CLOUD if: network_healthy AND offload_worth_it
LOCAL otherwise
```

**Key Method: `predict(metrics_dict)`** → (cloud_win: bool, prob: float in [0,1])
- `cloud_win`: True/False decision
- `prob`: Heuristic confidence (0.0 to 1.0), NOT calibrated probability
- Used for CSV logging and downstream filtering

---

### 7. neural_regulator.py — Random Forest Brain
**Purpose:** ML-based regulator using Random Forest trained on 48 features.

**Key Class: `NeuralOffloadingRegulator`**

**Features (48 total):**
```
Base (7):           rtt_ms, bandwidth_kbps, cpu_load, ram_usage, 
                    prev_rtt_ms, rtt_delta, avg_bw_last_6s

Lag features (15):  rtt_ms_lag1/2, bw_lag1/2, cpu_lag1/2, 
                    ram_lag1/2, prev_rtt_lag1/2, rtt_delta_lag

Rolling stats (12): roll_mean/std for rtt, bw, cpu, error (4 features × 3)

Boolean (5):        network_ok, bandwidth_ok, rtt_increasing, 
                    bw_increasing, network_quality

Temporal (9):       time_in_session, rtt_trend_down/stable/up,
                    poll_rank, cpu_ram_combined, rtt_bw_ratio
```

**Key Methods:**

| Method | Purpose |
|--------|---------|
| `extract_features(metrics)` | Builds 48-feature vector from metrics + history |
| `predict(metrics)` | Returns (cloud_win: bool, prob: float) |
| `_evaluate_tree(node, features)` | Recursively traverses RF tree |

**History Tracking:**
- Maintains rolling deque (maxlen=5) of past 5 samples
- Enables lag-1, lag-2 features
- Rolling mean/std over 3-sample windows

**Model Loading:**
```python
self.model = json.load(weights_path)  # rf_model.json
self.trees = self.model["trees"]      # List of tree dicts
self.feature_names = self.model["feature_names"]
```

---

### 8. xgboost_regulator.py — XGBoost Alternative
**Purpose:** ML-based using XGBoost (portable JSON format, no pickle).

**Key Class: `RuleBasedRegulator`** (same API as others)

**Components:**
- **`_SimpleScaler`** — StandardScaler from JSON (mean, std)
- **Model loading** — XGBoost Booster from best_model.json
- **32 features** — Similar to neural_regulator but subset

**Feature Engineering:**
1. Raw features (7)
2. Lag features (6): lag-1, lag-2 for rtt, bw, cpu
3. Rolling stats (8): mean/std for rtt, bw, cpu, error
4. Ratios (3): cpu/bw, rtt/bw, gpu/cpu

**Prediction Flow:**
```python
features = engineer_features(raw_metrics)  # dict → 32-feature array
scaled = scaler.transform(features)         # StandardScaler normalize
output = booster.predict(scaled)            # XGBoost predict
prob = sigmoid(output[0])                   # Sigmoid → [0,1]
cloud_win = prob > threshold                # Binary decision
```

**Portable Format:**
- No pickle dependency (pickle versions mismatch)
- Pure JSON serialization
- Same behavior across Python versions

---

### 9. jetson_exporter.py — Hardware Metrics (Prometheus)
**Purpose:** Exposes Jetson hardware metrics on port 9102.

**Key Functions:**

| Function | Reads | Metric |
|----------|-------|--------|
| `_read_gpu_percent()` | `/sys/devices/gpu.0/load` | neuro_gpu_percent (0-100%) |
| `_read_cpu_percent()` | `/proc/stat` (delta method) | neuro_cpu_percent (0-100%) |
| `_read_temp_celsius()` | `/sys/class/thermal/thermal_zone*/temp` | neuro_temp_celsius |
| `_read_ram_used_mb()` | `/proc/meminfo` (MemTotal - MemAvailable) | neuro_ram_used_mb |
| `_read_power_mw()` | `/sys/devices/*/INA3221*/rail*/current` (if available) | neuro_power_mw |

**Export Loop:**
- Runs every 2.0 seconds (matches engine poll interval)
- Updates all Prometheus gauges
- **No separate thread** — runs in daemon thread within start_http_server()

**Prometheus Gauge Labels:**
- `neuro_inference_mode` — label-based: mode="CLOUD" or mode="LOCAL"
  - Used by Grafana State Timeline panel to show mode over time

**Port:** 9102
- Scraped by Prometheus on port 9100 (network_monitor)
- Separate port allows independent restarts

---

### 10. collect_training_data.py — Dataset Generator
**Purpose:** Collects ground-truth labels for ML training.

**Key Logic:**
```python
For each cycle:
  frame = read_video()
  rtt, loss = ping_rtt()
  bw = bandwidth_kbps()
  cpu = cpu_load()
  gpu, temp = gpu_load_temp()
  
  # Run BOTH paths
  local_det, local_ms = edge_pipeline.run_one_frame(frame)
  cloud_det, cloud_ms = cloud_infer_jpeg(frame)
  
  # Label: whichever was faster AND succeeded
  best_mode = "LOCAL" if local_ms < cloud_ms else "CLOUD"
  
  # Write row to CSV
  row = {
    "rtt_ms": rtt, "bandwidth_kbps": bw, "cpu_load": cpu,
    "gpu_load": gpu, "gpu_temp": temp, "error_rate_pct": loss,
    "local_latency_ms": local_ms, "cloud_latency_ms": cloud_ms,
    "best_mode": best_mode
  }
```

**Output:** `regulator_dataset.csv`
- Typically ~2000 rows per run
- Used to train RF/XGBoost models

---

### 11. train_temporal.py — ML Training Pipeline
**Purpose:** Train Random Forest or XGBoost with temporal features.

**Key Steps:**
1. Load `regulator_dataset.csv`
2. Engineer features: lag-1, lag-2, rolling mean/std
3. Split: 80% train, 20% test
4. Hyperparameter tuning (grid search)
5. Train Random Forest or XGBoost
6. Evaluate: F1-score, AUC-ROC, confusion matrix
7. Save model to JSON (not pickle)

---

### 12. Test Files

**test_integration.py** — Integration tests (stubs all hardware):
- `test_fps_tracker()` — rolling window FPS calculation
- `test_frame_queue_non_blocking()` — verifies frame drops when queue full
- `test_hysteresis_state_machine()` — mode switch accumulation logic
- `test_mode_routing()` — LOCAL vs CLOUD path routing

**test_brain.py** — Neural regulator validation:
- Ideal conditions (low RTT, high BW) → CLOUD
- Poor network (high RTT, low BW) → LOCAL
- Busy Jetson (high local latency) → CLOUD
- Slow cloud (high cloud latency) → LOCAL

**test_jetson_to_triton.py** — gRPC direct inference (Sprint 3)

**test_decide.py** — Pure decision function testing

---

### 13. Demo & Comparison Files

**demo_unified.py** — Main demo script
- gRPC client to Triton
- Prometheus metrics export
- Live FPS tracking

**demo_headless.py** — Headless variant (no display)

**demo_live.py** — Camera-based live demo

**compare_modes.py** — Performance comparison
- Always-Local vs Always-Cloud vs Adaptive
- Metrics: FPS, bandwidth, RTT
- Baseline for dissertation evaluation

**make_timeline_panel.py** — Generates Grafana panels

---

## DATA FLOW DIAGRAM

```
┌─────────────────────────────────────────────────────────────────┐
│                     JETSON (Edge Device)                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  Camera (CSI/USB)                                               │
│    ↓                                                              │
│  FrameCapture [Thread 1]                                        │
│    └─ GStreamer subprocess → BGR frames → [Frame Queue]        │
│                                      ↓                           │
│                          ┌─────────────────────┐                │
│                          │   Main Thread       │                │
│                          │ - Inference Loop    │                │
│                          │ - CSV logging       │                │
│                          │ - Prometheus update │                │
│                          └─────────────────────┘                │
│                               ↓         ↓                        │
│                    ┌──────────┴─────────┴──────────┐             │
│                    ↓                               ↓             │
│              LOCAL PATH                    CLOUD PATH            │
│         ┌──────────────────┐          ┌────────────────────┐   │
│         │ edge_pipeline.py │          │ cloud_infer_jpeg   │   │
│         │   TensorRT GPU   │          │   JPEG encode →    │   │
│         │   ~30-40 ms      │          │   HTTP POST →      │   │
│         └──────────────────┘          │   Flask Proxy      │   │
│                ↓                      └────────────────────┘   │
│              Results + timing               ↓                   │
│                    └────────────┬───────────┘                   │
│                                 ↓                                │
│                    ┌─────────────────────────┐                  │
│                    │ Draw detections         │                  │
│                    │ Write CSV               │                  │
│                    │ Update Prometheus       │                  │
│                    └─────────────────────────┘                  │
│                                                                   │
│  AdaptiveEngine [Thread 2]                                      │
│    └─ Every 2s: network_monitor.get_current_conditions()        │
│        ↓                                                          │
│        regulator.predict(metrics) → mode (LOCAL/CLOUD)         │
│        ↓                                                          │
│        Apply hysteresis & fallback logic                         │
│        ↓                                                          │
│        Update engine._state                                     │
│                                                                   │
│  jetson_exporter [Prometheus port 9102]                         │
│    └─ GPU%, CPU%, Temp, RAM, Power, FPS, Mode                   │
│                                                                   │
│  network_monitor [Prometheus port 9100]                         │
│    └─ RTT, Bandwidth, Inference time, Error rate               │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘
                             ↓
        ┌────────────────────────────────────────────┐
        │    LAPTOP/CLOUD (10.0.20.10)               │
        ├────────────────────────────────────────────┤
        │ Flask Proxy [port 5000]                    │
        │   ├─ Decode JPEG                           │
        │   ├─ YOLO preprocessing (CPU)              │
        │   ├─ Send to Triton                        │
        │   ├─ NMS postprocessing                    │
        │   └─ Return JSON                           │
        │                                             │
        │ Triton Inference Server [ports 8000, 8001] │
        │   ├─ YOLOv5 TensorRT model                │
        │   └─ GPU inference                        │
        │                                             │
        │ Prometheus [port 9090]                     │
        │   └─ Scrapes Jetson metrics               │
        │                                             │
        │ Grafana [port 3000]                        │
        │   └─ Dashboard: FPS, RTT, Mode, Detections│
        │                                             │
        └────────────────────────────────────────────┘
```

---

## KEY ALGORITHMS

### Hysteresis State Machine

```
State: (pending_mode, pending_count)
Decision: raw_decision from regulator

Loop every 2 seconds:
  1. Get raw_decision (LOCAL or CLOUD)
  
  2. If raw_decision == pending_mode:
       pending_count += 1
       if pending_count == HYSTERESIS_COUNT (3):
           current_mode = pending_mode
           pending_mode = ""
           pending_count = 0
     
  3. Else (raw_decision != pending_mode):
       pending_mode = raw_decision
       pending_count = 1

Result: At most 3×2 = 6 seconds confirmation before switching
```

### Fallback Lock Logic

```
Track: consecutive_cloud_errors

On each cloud inference:
  if inference failed (latency > 1700 ms OR error):
      consecutive_cloud_errors += 1
      if consecutive_cloud_errors >= 3:
          fallback_locked = True
          force_mode = LOCAL
          log event: "LOCKED" reason="cloud failed 3x"
  else:
      consecutive_cloud_errors = 0
      if fallback_locked:
          recovery_polls += 1
          if recovery_polls >= 5:
              fallback_locked = False
              log event: "RECOVERED"
              recovery_polls = 0
```

---

## CSV FILES REFERENCE

### main_pipeline.csv (per frame)
Logged every frame cycle:
- Timing: encode, inference, decode, total
- Detection count
- Hardware: CPU%, RAM%, GPU%, Temp
- Network: RTT, BW, error rate
- Mode + fallback state

### adaptive_engine.csv (per poll = every 2s)
Logged every 2 seconds:
- All measurements: rtt, bw, cpu, ram, gpu, temp, error
- Decision: raw_decision, pending state, current_mode
- Transition events (1 if mode switched)

### fallback_events.csv (per lock/recovery)
Only logged on fallback lock or recovery:
- Event: "LOCKED" or "RECOVERED"
- Trigger metrics at time of event

### mode_switches.csv (per mode switch)
One row per actual mode transition:
- Metrics that caused the switch
- Trigger type: HYSTERESIS / FALLBACK / RECOVERY
- Human-readable reason

---

## CONFIGURATION PARAMETERS

| Parameter | Value | Purpose |
|-----------|-------|---------|
| CAM_WIDTH | 1280 | Camera resolution |
| CAM_HEIGHT | 720 | Camera resolution |
| CAM_FPS | 30 | Camera frame rate |
| JPEG_QUALITY | 70 | JPEG compression (0-100) |
| CONF_THRESHOLD | 0.25 | Detection confidence minimum |
| NMS_THRESHOLD | 0.45 | Non-maximum suppression IoU threshold |
| POLL_INTERVAL_S | 2.0 | Adaptive engine decision cycle |
| HYSTERESIS_COUNT | 3 | Polls needed to confirm mode switch |
| FALLBACK_ERROR_THRESHOLD | 3 | Cloud errors triggering fallback lock |
| FALLBACK_RECOVERY_POLLS | 5 | Healthy polls needed to recover from lock |
| RTT_THRESHOLD_MS | 200.0 | Max RTT for network_ok |
| BANDWIDTH_THRESHOLD | 100.0 | Min KB/s for bandwidth_ok |
| ERROR_THRESHOLD_PCT | 5.0 | Max packet loss % for network_ok |

---

## KEY INSIGHTS & DESIGN DECISIONS

1. **Three-Thread Architecture:**
   - Separates concerns: capture, decision, inference
   - Frame capture never blocks (bounded queue with discard)
   - Network polling never blocks inference
   - Mode switches are atomic single writes

2. **Hysteresis Prevents Thrashing:**
   - Requires 3 consecutive same-direction decisions
   - Filters transient network blips
   - 6-second confirmation lag is acceptable per dissertation findings

3. **Fallback is Emergency Safety:**
   - If cloud fails 3× in a row → lock to LOCAL
   - 10-second minimum before recovery attempt
   - Prevents cascading failures during network outages

4. **JPEG HTTP Proxy vs gRPC:**
   - **Sprint 3 (gRPC):** 4.9 MB float32 tensor → >8000 ms
   - **Sprint 5 (JPEG HTTP):** ~269 KB compressed → ~565 ms
   - **8.5× speedup** from serialization format + proxy pre/post-processing

5. **Random Forest vs Rule-Based:**
   - Rules: explainable, 50 ms decision time
   - RF: learned patterns, handles complex interactions
   - Both have same API → easy swap for A/B comparison

6. **Python 3.6 Compatibility:**
   - Jetson TX2 ships with Python 3.6
   - No f-strings with expressions
   - Manual subprocess bytes decoding
   - No type hints with forward references

---

## TESTING STRATEGY

**test_integration.py:**
- FPS tracker accuracy
- Frame queue no-drop guarantee (oldest discarded when full)
- Hysteresis accumulation (3 polls to switch)
- Mode routing (LOCAL vs CLOUD based on condition)
- All hardware stubbed → reproducible in any environment

**test_brain.py:**
- Decision quality: 4 test scenarios covering edge cases
- Ideal network + fast cloud → CLOUD
- Poor network → LOCAL
- Busy Jetson → CLOUD (offload helps)
- Slow cloud → LOCAL (no benefit)

---

## RUNNING THE PROJECT

### Production Pipeline:
```bash
# On Jetson (TX2)
OPENBLAS_CORETYPE=ARMV8 python3 main_pipeline.py
```

**Outputs:**
- `~/main_pipeline.csv` — frame-by-frame log
- `~/adaptive_engine.csv` — decision cycles
- `~/fallback_events.csv` — lock/recovery events
- `~/mode_switches.csv` — mode transitions
- Prometheus metrics on ports 9100, 9102
- Detections drawn to screen or saved

### Data Collection for Training:
```bash
python3 collect_training_data.py
```
**Output:** `~/regulator_dataset.csv` (~2000 rows)

### Train ML Models:
```bash
python3 train_temporal.py --model rf  # Random Forest
python3 train_temporal.py --model xgb  # XGBoost
```

### Compare Strategies:
```bash
python3 compare_modes.py \
  --cloud ~/cloud_metrics.csv \
  --engine ~/adaptive_engine.csv \
  --switches ~/mode_switches.csv
```

### Testing:
```bash
OPENBLAS_CORETYPE=ARMV8 python3 test_integration.py
python3 test_brain.py
```

---

## EXAMINATION TIPS

1. **Understand the threading model first** — it's the foundation
2. **Follow a frame through main_pipeline.py** — see mode decision at line ~300
3. **Trace adaptive_engine.py hysteresis** — state accumulation logic
4. **Compare the three regulators** — understand their trade-offs
5. **Look at CSV outputs** — understand what metrics drive decisions
6. **Check test files** — they document expected behavior
7. **Review the dissertation findings** — explain why Adaptive > Always-Cloud

Good luck with your examination! 🚀
