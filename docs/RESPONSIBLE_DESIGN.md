# Responsible Design, Human Review Boundaries & Safety Guardrails (`RESPONSIBLE_DESIGN.md`)

## 1. Core Operational Principle: Decision Support, Never Autonomous Actuation

Water distribution networks directly impact public health, hospitals, clinics, schools, and household livelihoods. Overconfident or punitive automation in utility operations risks misallocating scarce repair crews, falsely accusing residents of illegal water use, or disrupting service based on delayed telemetry.

Our platform enforces **code-level architectural guardrails** ([`backend/intelligence/__init__.py`](../backend/intelligence/__init__.py), [`backend/intelligence/fusion_policy.py`](../backend/intelligence/fusion_policy.py), and [`backend/cases.py`](../backend/cases.py)) to guarantee safe, transparent human-owned operation.

---

## 2. Human-in-the-Loop Case Ownership Boundaries

1. **Hardcoded `auto_dispatch = False`:** Every fused recommendation returned by `FusionPolicyEngine` sets `auto_dispatch = False`. Rankings order investigation candidates; they never dispatch crews automatically.
2. **Mandatory Named Human Owner:** `POST /api/v1/cases` rejects any case creation lacking a non-empty human `owner_name` and `owner_role` (`coordinator`, `crew_lead`, `nrw_analyst`).
3. **Explicit Human Decisions Highlighted:** Every DMA inspection view (`GET /api/v1/dma/{dma_id}`) explicitly states:
   - **Where signals agree or conflict** (e.g., Scenario B citizen burst vs. flat SCADA).
   - **Alternatives considered** (with rationale for selected, deferred, and rejected options—such as rejecting immediate excavation before acoustic verification).
   - **What the human coordinator must still decide** before committing `CREW-N1` or escalating.
4. **Immutable Audit Trail (`case_audit_log`):** Every case creation, crew assignment, status transition (`assigned → acknowledged → in_progress → resolved / closed / escalated`), false-positive verdict, and Scenario E work-order merge writes an append-only audit record exportable as JSON or CSV.

---

## 3. Zero Theft / Illegal-Use Verdict Policy

- **No Accusatory Findings:** The platform **never** claims, proves, or implies water theft, pilferage, meter tampering guilt, or illegal customer behavior.
- **Safe Handling of `illegal_connection_review`:** In `Data_Pack/schemas/work_orders.schema.json`, `illegal_connection_review` is an administrative enum value. [`backend/intelligence/role_hydraulic.py`](../backend/intelligence/role_hydraulic.py) maps this enum strictly to `"administrative connection/meter review (category only)"` with minimal hydraulic weight (`0.20`) and never treats it as proof of illegal use.
- **Lexical Output Sanitizer (`sanitize_safe_language`):** All generated English briefs, Bangla (`বাংলা`) alerts, evidence bullets, caveats, and case notes pass through regex sanitization replacing any prohibited punitive phrasing (`confirmed theft`, `water theft`, `stolen water`, `pilferage`, `illegal use proven`, `fraud confirmed`) with neutral verification wording (*"suspected non-revenue loss"*, *"unusual consumption pattern requiring review"*, *"needs field verification"*).

---

## 4. Zero Autonomous Shutoff, Valve Control, or Billing Mutation

- **No Physical Actuation:** Zero endpoints, background workers, or recommendations close valves, reduce zone pressure setpoints, or disconnect service.
- **No Billing Changes:** Even when `billing_batch` artifacts are identified (`DMA-DHN-003`, Scenario A `DMA-JTR-002`), the system never edits customer consumption or billing records automatically; it recommends desktop reconciliation by the day-shift Meter Audit Team (`CREW-D3`).

---

## 5. Honest Uncertainty & Stale/Offline Confidence Caps

Overconfident scores on delayed SCADA feeds mislead control-room operators. `FusionPolicyEngine` enforces strict post-fusion confidence ceilings whenever data is stale, offline, estimated, conflicting, or missing an intelligence role:

| Operational Condition | Example Scenario | Enforced System Behavior |
| :--- | :--- | :--- |
| **Sensor Feed `stale`** (`SNS-GUL-14A` delayed `208 min`, `last_live_at = 14:32Z`) | **Scenario C (`DMA-GUL-014`)** | Per-DMA `degraded_mode = True`; `confidence_score <= 0.38` (**`LOW` / `আস্থা কম`**); `review_required = True`; original metric timestamp (`00:00Z`), `last_live_at` (`14:32Z`), and `overlay_ts` (`18:00Z`) all displayed. |
| **Sensor Feed `offline`** (`SNS-MDP-07B` offline `475 min`, `last_live_at = 10:05Z`) | **Scenario C (`DMA-MDP-007`)** | Per-DMA `degraded_mode = True`; `confidence_score <= 0.28` (**`LOW` / `আস্থা কম`**); `review_required = True`; explicit offline warning in EN & Bangla alerts. |
| **Live Feed on Unaffected Zone** (`SNS-DHN-03` live at `18:00Z`) | **Scenario C (`DMA-DHN-003`)** | Remains `degraded_mode = False` (proving **per-DMA** scoping rather than global blind alarm). |
| **Report Flood vs. Flat SCADA Conflict** | **Scenario B (`DMA-DHN-003`)** | `verification_first = True`; `review_required = True`; hydraulic role confidence lowered (`<= 0.34`); overall confidence capped at **`MEDIUM` (`0.46`, `আস্থা মাঝারি`)**. |
| **Intelligence Role Outage / Fallback Ranker** | Fault Injection (`disabled_roles` / `force_fallback_ranker`) | Remaining active roles re-weighted to `1.0`; `missing_roles` surfaced; confidence capped at **`LOW`** (`<= 0.42`); `review_required = True`. |

---

## 6. Synthetic Identity & PII Hygiene

- Demos use synthetic operator callsigns and synthetic asset IDs only.
- [`redact_pii()`](../backend/ingest/loader.py) and `PiiRedactingJsonFormatter` automatically scrub email addresses, Bangladesh mobile numbers (`+8801...` / `01...`), and 13–17 digit national ID patterns from free-text citizen reports, case notes, structured JSON logs, and `ingest_rejections` records.
