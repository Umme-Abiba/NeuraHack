"""Scenario management & invalid-ingest testing service (`backend/scenarios.py`).

Bridges FastAPI endpoints (`/api/v1/scenarios/*` and `/api/v1/ingest/test-invalid`) to
`backend/ingest/scenario_runner.py` and `backend/ingest/loader.py`, tracking the active
scenario state for `/api/v1/health` and `/api/v1/priorities`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.database import resolve_db_path, utc_now_iso
from backend.ingest.loader import DEFAULT_DATA_PACK_DIR, DataPackLoader
from backend.ingest.scenario_runner import ScenarioRunner


class ScenarioService:
    """Stateful coordinator for baseline resets, Scenario A-E / B+C replays, and invalid-ingest tests."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        data_pack_dir: str | Path | None = None,
    ) -> None:
        self.db_path = db_path
        self.data_pack_dir = Path(data_pack_dir) if data_pack_dir else DEFAULT_DATA_PACK_DIR
        self.loader = DataPackLoader(db_path=self.db_path, data_pack_dir=self.data_pack_dir)
        self.runner = ScenarioRunner(db_path=self.db_path, data_pack_dir=self.data_pack_dir)
        self._applied_history: list[str] = []
        self.last_transition_at: str = utc_now_iso()

    @property
    def active_scenario(self) -> str:
        if not self._applied_history:
            return "baseline"
        return "+".join(self._applied_history)

    def ensure_initialized(self) -> dict[str, Any]:
        """Seed SQLite baseline + 28d synthetic history on startup if DB does not yet exist."""
        target = resolve_db_path(self.db_path)
        if str(target) != ":memory:" and target.exists() and target.stat().st_size > 8192:
            try:
                from backend.database import fetch_table_counts

                counts = fetch_table_counts(target)
                if counts.get("dma_master", 0) >= 8 and counts.get("dma_metrics", 0) >= 200:
                    return {"status": "existing_db_ready", "counts": counts}
            except Exception:
                pass

        summary = self.loader.load_all_baseline_samples(
            reset_db=True,
            generate_synthetic_history=True,
            synthetic_days=28,
            save_snapshot=(str(target) != ":memory:"),
        )
        self._applied_history.clear()
        self.last_transition_at = utc_now_iso()
        return {"status": "seeded_fresh_baseline", "summary": summary["synthetic_baseline"]}

    def reset_to_baseline(self) -> dict[str, Any]:
        """Fast atomic restore from baseline snapshot."""
        res = self.runner.reset_to_baseline()
        self._applied_history.clear()
        self.last_transition_at = utc_now_iso()
        return {
            **res,
            "active_scenario": self.active_scenario,
            "transitioned_at": self.last_transition_at,
        }

    def replay_scenario(self, scenario_id: str, *, reset_first: bool = False) -> dict[str, Any]:
        """Replay A, B, C, D, E, or B+C combined and update `active_scenario`."""
        norm = scenario_id.strip().upper()
        if norm in ("BC", "C+B"):
            norm = "B+C"

        if reset_first:
            self._applied_history.clear()

        replay_result = self.runner.replay_scenario(norm, reset_first=reset_first)

        if norm == "B+C":
            for code in ("B", "C"):
                if code not in self._applied_history:
                    self._applied_history.append(code)
        else:
            if norm not in self._applied_history:
                self._applied_history.append(norm)

        self.last_transition_at = utc_now_iso()
        return {
            "active_scenario": self.active_scenario,
            "transitioned_at": self.last_transition_at,
            "result": replay_result,
        }

    def test_invalid_ingest(self) -> dict[str, Any]:
        """Execute `Data_Pack/samples/invalid_ingest.csv` through production validator & log rejections."""
        res = self.loader.ingest_invalid_metrics_test()
        return res.to_dict()
