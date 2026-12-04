# Live Judge Demonstration Runbook (`DEMO_RUNBOOK.md`)

This runbook walks through the complete end-to-end demonstration in **5–7 minutes**, covering the ranked queue, 4 intelligence roles, grounded English + Bangla (`বাংলা`) alerts, human-owned case lifecycle, **both Scenario B and Scenario C** (plus the **B+C tie-breaker** and **Scenario E closure**), `invalid_ingest.csv` rejection, and fault-injection resilience.

---

## 0. Pre-Demo Launch (One Command)

```bash
# Option A — Reproducible Docker Compose launch:
docker compose up --build -d
curl -s http://localhost:8000/api/v1/health | python3 -m json.tool

# Option B — Local Python virtual environment:
.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
.venv/bin/streamlit run frontend/streamlit_app.py --server.port 8501
```

Open **http://localhost:8501** in your browser. Click **Reset Baseline** in the left sidebar to guarantee a clean starting state.

---

## 1. Baseline Walkthrough — 4 Intelligence Roles, Map & Bangla Alert (90s)

1. **Tab 1 (`1. Priority Queue & Map`):**
   - Point out the top KPI strip: **Night Crew Capacity** shows **`CREW-N1 Free (2 slots)`** while `CREW-N2` (excavation) is `Busy` and day crews are `Off Shift`.
   - Show the **Ranked DMA Investigation Queue**:
     - **`#1 DMA-GUL-014` (`84.4/100`, `HIGH` confidence `0.91`)** and **`#2 DMA-MDP-007` (`79.5/100`, `HIGH` `0.90`)** lead with **Suspected Physical Loss**, visibly driven by all 4 role columns (`R1 Temporal`, `R2 Hydraulic`, `R3 NLP`, `R4 Impact`).
   - Show the **Metric-Bound Operator Alert (`বাংলা` & English)** right below the queue for `DMA-GUL-014`:
     - Highlights `+18%` (`১৮% বেশি`) night-flow uplift vs. 28-day baseline, `3` reports deduplicated to `1` cluster, proximity (`~163m`) to *Mohammadpur Community Clinic*, high confidence (`আস্থা বেশি`), and safe next step: acoustic verification via `CREW-N1` before excavation.
   - Inspect the **Network Map**: solid official GeoJSON polygons for `DMA-GUL-014` & `DMA-MDP-007`, dashed approximate centroid zones for the other 6 DMAs, Critical Site pins, and Citizen Report clusters.
2. **Tab 2 (`2. DMA Evidence & Alerts`):**
   - Show the **28-Day Plotly Time-Series Chart**: dashed 28-day synthetic baseline (`is_synthetic=True`) vs. solid observed starter window (`is_synthetic=False`).
   - Switch DMA selector briefly to `DMA-DHN-003` to point out the annotated **`Billing Batch Artifact (<0 loss)`** callout on `2025-11-30` (`-129.3 kL` apparent loss with flat night flow), proving Role 1 does not confuse billing batches with pipe leaks.

---

## 2. Human-Owned Case Workflow (`assign → act → resolve` + Audit Export) (60s)

1. Open **Tab 3 (`3. Case Workflow & Audit`)**:
   - Select **`DMA-GUL-014`**, keep human owner **`Rahim Uddin`** (`Control Room Coordinator`), select **`CREW-N1 — Night Acoustic Crew 1`**, and click **Create Case**.
   - Show `CASE-2025-001` created with status `ASSIGNED` and automatically linked to open work order **`WO-8831`**.
   - Click **Acknowledge** → **In Progress** (simulating Crew Lead accepting and starting the Beribadh acoustic survey).
   - Point out the live **Immutable Audit Trail** table (`case_audit_log`) recording timestamps, human actors, and state transitions, plus **Download Audit JSON / CSV**.

---

## 3. Judge Scenario Pick — Scenario B vs. Scenario C (90s)

*(The judge picks either **B** or **C**; both are 1-click ready in the left sidebar **Demo Scenario Switcher** or Tab 4!)*

### If Judge Picks **Scenario B — Citizen Report Flood (`scenario_b_report_flood`)**
1. Select **`Scenario B — Citizen Report Flood (Demo)`** in the sidebar and click **Load Selected Scenario**.
2. Show **Tab 1 & Tab 2 (`DMA-DHN-003`)**:
   - `10` burst reports (`17:00Z–17:18Z`, Bangla + English, including 3 rows missing `dma_id_hint` resolved via `landmark_gazetteer.csv`) are compressed by **Role 3 (`role_nlp.py`)** via 6-hour TF-IDF cosine similarity into `3` clusters (`7` duplicates suppressed).
   - Meanwhile, the `18:00Z` metric overlay shows **flat night flow & apparent loss**.
   - **Fusion Conflict Policy** triggers: `DMA-DHN-003` moves to **Rank `#3` (`43.9/100`)**—high enough for triage, **without** stealing scarce `CREW-N1` from confirmed physical leaks `#1 DMA-GUL-014` & `#2 DMA-MDP-007`!
   - Confidence is capped at **`MEDIUM` (`0.46`, `তাই এই মূল্যায়নের ওপর আস্থা মাঝারি।`)**, hydraulic confidence drops to `0.34`, `verification_first = True`, `review_required = True`, and the safe next step recommends a quick pressure spot-check & caller callback before dispatching acoustic/excavation crews.

### If Judge Picks **Scenario C — Stale / Offline Pressure Feeds (`scenario_c_stale_pressure`)**
1. Select **`Scenario C — Stale / Offline Feeds (Demo)`** in the sidebar and click **Load Selected Scenario**.
2. Point out the top **Degraded Mode Notice** banner (`Global Ingest: DEGRADED • 2 DMA(s) have stale/offline pressure feeds`).
3. Inspect **Tab 1 & Tab 2 (`DMA-GUL-014` & `DMA-MDP-007` vs. `DMA-DHN-003`)**:
   - **Per-DMA Degraded Mode:** `DMA-GUL-014` (`stale` since `14:32Z`, `208 min` lag) and `DMA-MDP-007` (`offline` since `10:05Z`, `475 min` lag) drop to **`LOW` confidence (`0.33` and `0.25`, `তাই এই মূল্যায়নের ওপর আস্থা কম।`)** with `review_required = True`.
   - Meanwhile, **`DMA-DHN-003` (`live` at `18:00Z`) remains `HIGH` confidence (`degraded_mode = False`)**!
   - In Tab 2 **Telemetry Timestamp Provenance**, show all three preserved timestamps on `DMA-GUL-014`:
     - `Last Metric Observation: 2025-12-01T00:00:00Z` (original metric values & timestamp preserved!)
     - `Sensor Last Live At: 2025-12-01T14:32:00Z`
     - `Overlay Flags Applied At: 2025-12-01T18:00:00Z`

### Tie-Breaker Ready — **Scenario B + C Combined**
- Select **`Scenario B + C — Combined Tie-Breaker`** in the sidebar: simultaneously shows `DMA-GUL-014` & `DMA-MDP-007` in degraded `LOW` confidence telemetry mode while `DMA-DHN-003` (`live` sensor) exhibits the uncorroborated report surge!

### Bonus Recovery Flow — **Scenario E (`scenario_e_case_closure`)**
- Select **`Scenario E — Work Order Closure & Recovery`**: merges `work_order_update.json` into `WO-8831` (`closed`, `leak_repaired`, preserving `assignee_role = crew_lead_night` in `case_audit_log`), ingests `dma_metrics_normalize.csv` (`DMA-GUL-014` night flow recovers `21.5 → 18.9 kL/h`), and refreshes `DMA-GUL-014`'s priority score downward!

---

## 4. Resilience, Invalid Ingest Gatekeeper & Load-Test Evidence (60s)

1. Click **`Test Invalid Ingest (6 Bad Rows)`** in the sidebar, then open **Tab 4 (`4. All Scenarios & System Logs`)**:
   - Show the **Logged Ingest Rejections** table displaying all **6/6 rejected rows** from `samples/invalid_ingest.csv` (`-50.0` min violation, `not-a-timestamp`, unknown FK `DMA-XXX-999`, `unknown_flag`, `'abc'` parse error, empty `dma_id`) with zero database corruption.
2. Under **Resilience Fault-Injection Controls** in Tab 4:
   - Check **`Disable Role 3 (citizen_nlp)`** and click **Apply Resilience Settings**: show the platform staying live, re-weighting the remaining 3 roles, surfacing the role outage banner, and capping confidence.
   - Or check **`Force Deterministic Fallback Heuristic Ranker`** to demonstrate seamless fallback ranking when ML models are unavailable.
3. Point judges to [`docs/LOAD_TEST_REPORT.md`](./LOAD_TEST_REPORT.md) (500 concurrent requests across 25 clients with **0.00% error rate**) and `GET /metrics` Prometheus exposition output.
