"""
test_reverse_solver.py
Pruebas unitarias para verificar la reproducción exacta del caso base y la
precisión del motor Reverse FCFF.
"""

import json
from pathlib import Path

import pytest

from reverse_solver import (
    evaluate_valuation,
    json_to_engine_inputs,
    solve_reverse_fcff,
)
from valuation_engine import calculate_valuation

SAMPLE_JSONS = ["Inputs_TMO.json", "Inputs_TSLA.json", "Inputs_UPS.json"]


@pytest.mark.parametrize("filename", SAMPLE_JSONS)
def test_baseline_reproduction(filename: str) -> None:
    """Verifica que reverse_solver reproduzca exactamente el valor intrínseco base."""
    path = Path(filename)
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    inputs = json_to_engine_inputs(raw)
    _, res_solver = evaluate_valuation(inputs)
    _, res_engine = calculate_valuation(inputs)

    assert res_solver["value_per_share"] == pytest.approx(
        res_engine["value_per_share"], rel=1e-9, abs=1e-9
    )
    assert res_solver["WACC"] == pytest.approx(res_engine["WACC"], rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("mode", ["cagr", "margin", "stcr", "wacc"])
def test_reverse_solver_convergence_tmo(mode: str) -> None:
    """Verifica que los 4 modos converjan al precio objetivo en Inputs_TMO.json."""
    with open("Inputs_TMO.json", "r", encoding="utf-8") as f:
        raw = json.load(f)
    inputs = json_to_engine_inputs(raw)
    _, base_res = evaluate_valuation(inputs)
    # Usar un precio objetivo cercano al valor base para garantizar solución dentro de rango
    target_price = float(base_res["value_per_share"]) * 1.15

    res = solve_reverse_fcff(inputs, target_price, mode=mode)
    assert res.success is True, f"Falló convergencia en modo {mode}: {res.message}"
    assert res.implied_value is not None
    assert res.achieved_price == pytest.approx(target_price, rel=1e-3, abs=0.05)


def test_out_of_bounds_handling() -> None:
    """Verifica el manejo limpio cuando el precio objetivo está fuera de rango económico."""
    with open("Inputs_TMO.json", "r", encoding="utf-8") as f:
        raw = json.load(f)
    inputs = json_to_engine_inputs(raw)

    res = solve_reverse_fcff(inputs, target_price=1_000_000.0, mode="margin")
    assert res.success is False
    assert res.implied_value is None
    assert "fuera del rango económico realista" in res.message
