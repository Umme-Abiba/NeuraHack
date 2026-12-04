# Load-Test Method & Measured Results (`LOAD_TEST_REPORT.md`)

## 1. Test Objective & Method

Per Section 11 (*Deployment and testing*) of the NeuraHack 2026 Problem Statement, we load-tested the live FastAPI decision-support backend under concurrent multi-client traffic on CPU-only hardware—exercising the **full 4-role intelligence + multi-signal fusion + guardrail ranking pipeline** (`GET /api/v1/priorities`), concurrent schema-validation & rejection logging (`POST /api/v1/ingest/test-invalid`), and health telemetry (`GET /api/v1/health`).

- **Tooling:** Python `asyncio` + `httpx.AsyncClient` ([scripts/load_test.py](../scripts/load_test.py))
- **Database Concurrency Mode:** SQLite with `PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=5000;`
- **Compute Profile:** 100% CPU-only (`Darwin 27.2.0 (arm64)`, Python `3.12.5`, zero GPU acceleration)
- **Measured Timestamp (UTC):** `2026-12-04T10:28:05Z`

### Reproduce Command

```bash
# Self-contained run (spawns local Uvicorn worker & writes report):
.venv/bin/python scripts/load_test.py --spawn-local --concurrency 25 --priorities-requests 450

# Or against a running Docker Compose stack (`docker compose up -d`):
.venv/bin/python scripts/load_test.py --base-url http://127.0.0.1:8000 --concurrency 25
```

---

## 2. Headline Measured Results

| Metric | Measured Value |
| :--- | :--- |
| **Concurrent Clients (`concurrency`)** | **25** |
| **Total Requests Executed** | **500** |
| **Successful Requests (`HTTP 200`)** | **500** |
| **Failed / Error Requests** | **0** |
| **Error Rate** | **0.00%** |
| **Total Wall-Clock Duration** | **22.513 s** |
| **Sustained Throughput** | **22.21 req/sec** |
| **Latency — Min / Mean** | **8.50 ms / 1115.09 ms** |
| **Latency — Median (`p50`)** | **1222.62 ms** |
| **Latency — `p90`** | **1370.67 ms** |
| **Latency — `p95`** | **1422.84 ms** |
| **Latency — `p99`** | **1532.11 ms** |
| **Latency — Max** | **1620.41 ms** |

---

## 3. Per-Endpoint Latency Breakdown

| Endpoint Path | Requests | Mean | p50 | p95 | p99 | Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `GET /api/v1/health` | 25 | 58.89 ms | 60.45 ms | 83.67 ms | 87.31 ms | 88.05 ms |
| `GET /api/v1/priorities` | 450 | 1231.84 ms | 1234.05 ms | 1426.53 ms | 1534.70 ms | 1620.41 ms |
| `POST /api/v1/ingest/test-invalid` | 25 | 69.78 ms | 67.21 ms | 103.37 ms | 115.20 ms | 118.43 ms |

### HTTP Status Code Distribution
- `GET /api/v1/health -> 200`: **25**
- `GET /api/v1/priorities -> 200`: **450**
- `POST /api/v1/ingest/test-invalid -> 200`: **25**

---

## 4. Architectural Notes Explaining Zero-Error Concurrency

1. **SQLite WAL Mode + Busy Timeout:** Concurrent read transactions (`GET /api/v1/priorities` evaluating 8 DMAs across `dma_metrics`, `pressure_events`, `work_orders`, `citizen_reports`, `critical_sites`, and `crews`) run in parallel alongside write transactions (`POST /api/v1/ingest/test-invalid` inserting into `ingest_rejections` and `system_events`) with **0 `SQLITE_BUSY` lock errors**.
2. **Cached Baseline `IsolationForest` Estimators:** Per-DMA `IsolationForest` models in `backend/intelligence/role_temporal.py` are fitted once per 28-day baseline window and reused for millisecond `decision_function()` inference on each request.
3. **Last-Good Snapshot Resilience:** `backend/main.py` maintains an in-memory `last_good_priorities_snapshot` fallback if the underlying storage layer ever experiences transient contention.
