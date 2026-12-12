"""Pengujian integrasi untuk pipeline eksperimen dan konsistensi hasil numerik."""

from __future__ import annotations

import json
from pathlib import Path

from src.experiments import METRICS_DIR, prepare_datasets, run_scenario_2_convergence_and_isotropy


def test_datasets_ready_with_expected_dimensions() -> None:
    datasets = prepare_datasets()
    assert "geometris" in datasets
    assert datasets["geometris"]["gray"].shape == (512, 512)
    assert datasets["geometris"]["ground_truth"].shape == (512, 512)
    if "gedung_sate" in datasets:
        assert datasets["gedung_sate"]["gray"].shape == (512, 512)
    if "potret_alami" in datasets:
        assert datasets["potret_alami"]["gray"].shape == (512, 512)


def test_scenario_2_convergence_orders_and_isotropy() -> None:
    sc2 = run_scenario_2_convergence_and_isotropy()
    orders = sc2["convergence_orders"]
    assert 1.95 <= orders["sobel"]["fitted_order"] <= 2.05
    assert 1.95 <= orders["prewitt"]["fitted_order"] <= 2.05
    assert 0.95 <= orders["roberts"]["fitted_order"] <= 1.08
    assert 1.95 <= orders["roberts_midpoint"]["fitted_order"] <= 2.05


def test_saved_results_json_schema_if_present() -> None:
    json_path = Path(METRICS_DIR) / "results.json"
    if not json_path.is_file():
        return
    data = json.loads(json_path.read_text(encoding="utf-8"))
    for key in (
        "environment",
        "scenario_1_clean",
        "scenario_2_convergence",
        "scenario_3_noise",
        "scenario_4_threshold",
        "scenario_5_performance",
    ):
        assert key in data
