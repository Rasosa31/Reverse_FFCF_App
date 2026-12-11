"""
reverse_solver.py
Motor matemático de Reverse FCFF (Expectativas Implícitas de Mercado).
Replica determinísticamente la valoración de valuation_engine.py y despeja
variables clave ceteris paribus usando scipy.optimize.brentq.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, asdict
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar

from valuation_engine import calculate_valuation


# Rangos financieros sensatos por modo: (min, max)
MODE_BOUNDS: Dict[str, Tuple[float, float]] = {
    "cagr": (-0.30, 1.00),              # -30% a +100%
    "margin": (-0.20, 0.85),            # -20% a +85%
    "stcr": (0.10, 25.00),              # 0.1x a 25.0x
    "wacc": (0.01, 0.50),               # 1% a 50%
    "g": (-0.02, 0.15),                 # -2% a 15% (tope dinámico con terminal_wacc)
    "explicit_margin": (-0.20, 0.85),   # -20% a +85%
}

MODE_LABELS: Dict[str, str] = {
    "cagr": "CAGR de Ingresos (Años 1-10)",
    "margin": "Margen Operacional Terminal",
    "stcr": "Sales-to-Capital Ratio (StCR)",
    "wacc": "WACC Implícito",
    "g": "Tasa de Crecimiento Perpetuo (g)",
    "explicit_margin": "Margen Operativo Promedio (Años 1-10)",
}


@dataclass
class ReverseResult:
    mode: str
    label: str
    sub_mode: str
    base_value: float
    implied_value: Optional[float]
    delta: Optional[float]
    target_price: float
    achieved_price: Optional[float]
    success: bool
    message: str
    bounds: Tuple[float, float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def json_to_engine_inputs(raw: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convierte el diccionario crudo de un archivo .json exportado por
    data_frame_fcff al diccionario exacto que espera valuation_engine.calculate_valuation.
    """
    proj_type = raw.get("proj_type", "Year-by-Year")
    use_lists = (proj_type == "Year-by-Year") or ("agr_list_1" in raw)

    inp: Dict[str, Any] = {
        "current_share_price": float(raw.get("price", 0.0)),
        "shares_outstanding": float(raw.get("shares", 0.0)),
        "unvested_rsus": float(raw.get("unvested_rsus", 0.0)),
        "unvested_psus_target": float(raw.get("unvested_psus_target", 0.0)),
        "diluted_shares_adjusted": float(raw.get("diluted_shares_adjusted", 0.0)),
        "levered_beta": float(raw.get("levered_beta", 0.0)),
        "yahoo_beta": float(raw.get("yahoo_beta", 0.0)),
        "debt_base_year": float(raw.get("debt_base", 0.0)),
        "cash_base_year": float(raw.get("cash_base", 0.0)),
        "equity_base_year": float(raw.get("eq_base", 0.0)),
        "revenue_base_year": float(raw.get("rev_base", 0.0)),
        "income_base_year": float(raw.get("inc_base", 0.0)),
        "interes_expenses": float(raw.get("int_exp", 0.0)),
        "av_maturity_of_debt": float(raw.get("mat_debt", 5.0)),
        "marginal_tax_rate": float(raw.get("mar_tax", 0.25)),
        "RFR": float(raw.get("rfr", 0.04)),
        "ERP": float(raw.get("erp", 0.045)),
        "lambda": float(raw.get("lambda", 0.0)),
        "CRP": float(raw.get("crp", raw.get("CRP", 0.0))),
        "base_r_d_expenses": float(raw.get("rd_curr", 0.0)),
        "minus_oneyear_r_d_expense": float(raw.get("rd_m1", 0.0)),
        "minus_twoyear_r_d_expense": float(raw.get("rd_m2", 0.0)),
        "minus_threeyear_r_d_expense": float(raw.get("rd_m3", 0.0)),
        "g": float(raw.get("g", 0.03)),
        "terminal_operating_margin": float(raw.get("term_opm", 0.0)),
        "terminal_stcr_input": raw.get("terminal_stcr_input", ""),
        "terminal_reinvestment_method": raw.get("terminal_reinvestment_method", ""),
        "minority_interes": float(raw.get("min_int", 0.0)),
        "non_operating_assets": float(raw.get("non_op", 0.0)),
        "options_calc_method": raw.get("opt_method_rd", "Usar Black-Scholes"),
        "manual_options_value": float(raw.get("manual_opt_val", 0.0)),
        "option_shares": float(raw.get("opt_shares", 0.0)),
        "strike_price": float(raw.get("strike", 0.0)),
        "option_maturity": float(raw.get("opt_mat", 0.0)),
        "stock_volatility": float(raw.get("volatility", 0.0)),
        "agr_rate": (
            [float(raw.get(f"agr_list_{i}", raw.get("agr_single", 0.0))) for i in range(1, 11)]
            if use_lists
            else float(raw.get("agr_single", 0.0))
        ),
        "op_margin": (
            [float(raw.get(f"opm_list_{i}", raw.get("opm_single", 0.0))) for i in range(1, 11)]
            if use_lists
            else float(raw.get("opm_single", 0.0))
        ),
        "et_rate": (
            [float(raw.get(f"etr_list_{i}", raw.get("etr_single", 0.25))) for i in range(1, 11)]
            if use_lists
            else float(raw.get("etr_single", 0.25))
        ),
        "stcr_projection": (
            [raw.get(f"stcr_list_{i}", "") for i in range(1, 11)]
            if use_lists
            else raw.get("stcr_single", "")
        ),
    }

    if raw.get("unlevered_beta_corrected") is not None:
        inp["unlevered_beta_corrected"] = float(raw["unlevered_beta_corrected"])

    tw = str(raw.get("terminal_wacc_input", "") or "").replace(",", ".").strip()
    if tw != "":
        inp["terminal_wacc"] = float(tw) / 100.0

    return inp


def evaluate_valuation(inputs: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Ejecuta el motor FCFF base de forma determinista."""
    return calculate_valuation(inputs)


def compute_base_cagr(inputs: Dict[str, Any]) -> float:
    """Calcula el CAGR compuesto de ingresos de los años 1 a 10 del caso base."""
    agr = inputs["agr_rate"]
    rates = agr if isinstance(agr, list) else [float(agr)] * 10
    factor = 1.0
    for r in rates[:10]:
        factor *= (1.0 + float(r))
    return float(factor ** (1.0 / 10.0) - 1.0)


def extract_baseline_summary(
    raw_json: Dict[str, Any], df: pd.DataFrame, results: Dict[str, Any]
) -> Dict[str, Any]:
    """Extrae las métricas clave del caso base para el panel resumen."""
    market_price = float(raw_json.get("price", 0.0))
    intrinsic_value = float(results["value_per_share"])
    upside = ((intrinsic_value / market_price) - 1.0) if market_price > 0 else 0.0
    base_cagr = compute_base_cagr(json_to_engine_inputs(raw_json))

    # StCR base representativo (Año 10 o Terminal)
    stcr_base = float(df["StCR"].iloc[11]) if len(df) > 11 else float(results.get("sales_to_capital_ratio_adj", 0.0))

    return {
        "ticker": raw_json.get("ai_ticker_input", "N/A"),
        "company_name": raw_json.get("ai_company_name_input", "") or raw_json.get("ai_ticker_input", "N/A"),
        "currency": raw_json.get("ai_currency", "USD"),
        "market_price": market_price,
        "intrinsic_value": intrinsic_value,
        "upside_pct": upside,
        "wacc_base": float(results["WACC"]),
        "cagr_base": base_cagr,
        "terminal_margin_base": float(raw_json.get("term_opm", 0.0)),
        "stcr_base": stcr_base,
        "diluted_shares": float(results["diluted_shares_adjusted"]),
    }


def _evaluate_with_fixed_wacc(
    base_df: pd.DataFrame, base_results: Dict[str, Any], base_inputs: Dict[str, Any], wacc_val: float
) -> float:
    """
    Recalcula el Valor Intrínseco por Acción fijando WACC = wacc_val
    (y terminal_wacc = wacc_val), manteniendo intactos los FCFF proyectados.
    """
    fcff = base_df["FCFF"].values
    pv_cf_1_10 = sum(float(fcff[i]) / ((1.0 + wacc_val) ** (i - 1)) for i in range(2, 12))

    g = float(base_results["g"])
    term_discount = max(0.0001, wacc_val - g)
    terminal_value = float(fcff[12]) / term_discount
    pv_terminal_value = terminal_value / ((1.0 + wacc_val) ** 10)

    value_of_operating_assets = pv_terminal_value + pv_cf_1_10
    value_of_equity = (
        value_of_operating_assets
        + float(base_inputs["cash_base_year"])
        - float(base_inputs["debt_base_year"])
        - float(base_inputs["minority_interes"])
        + float(base_inputs["non_operating_assets"])
    )
    value_in_common_stock = value_of_equity - float(base_results["value_option"])
    diluted_shares = float(base_results["diluted_shares_adjusted"])
    return value_in_common_stock / diluted_shares if diluted_shares > 0 else 0.0


def _build_price_evaluator(
    base_inputs: Dict[str, Any], mode: str, sub_mode: str = "uniform"
) -> Tuple[Callable[[float], float], float]:
    """
    Construye una función pura f(x) -> value_per_share y retorna (f, base_value_of_x).
    """
    base_df, base_results = evaluate_valuation(base_inputs)

    if mode == "cagr":
        base_cagr = compute_base_cagr(base_inputs)
        orig_agr = (
            list(base_inputs["agr_rate"])
            if isinstance(base_inputs["agr_rate"], list)
            else [float(base_inputs["agr_rate"])] * 10
        )

        def eval_cagr(x: float) -> float:
            inp = copy.deepcopy(base_inputs)
            if sub_mode == "scaled" and (1.0 + base_cagr) > 0:
                ratio = (1.0 + x) / (1.0 + base_cagr)
                inp["agr_rate"] = [((1.0 + r) * ratio) - 1.0 for r in orig_agr]
            else:
                inp["agr_rate"] = [x] * 10
            _, res = calculate_valuation(inp)
            return float(res["value_per_share"])

        return eval_cagr, base_cagr

    if mode == "margin":
        base_term_margin = float(base_inputs["terminal_operating_margin"])
        margin_0a = float(base_df["Operating_margin"].iloc[1])
        orig_opm = (
            list(base_inputs["op_margin"])
            if isinstance(base_inputs["op_margin"], list)
            else [float(base_inputs["op_margin"])] * 10
        )

        def eval_margin(x: float) -> float:
            inp = copy.deepcopy(base_inputs)
            if sub_mode == "terminal_only":
                inp["terminal_operating_margin"] = x
            elif sub_mode == "parallel":
                delta = x - base_term_margin
                inp["op_margin"] = [m + delta for m in orig_opm]
                inp["terminal_operating_margin"] = x
            else:
                # Convergencia lineal desde Año 0A hasta Año 10
                inp["op_margin"] = [
                    margin_0a + (x - margin_0a) * (i / 10.0) for i in range(1, 11)
                ]
                inp["terminal_operating_margin"] = x
            _, res = calculate_valuation(inp)
            return float(res["value_per_share"])

        return eval_margin, base_term_margin

    if mode == "stcr":
        base_stcr = float(base_df["StCR"].iloc[11]) if len(base_df) > 11 else float(base_results["sales_to_capital_ratio_adj"])

        def eval_stcr(x: float) -> float:
            inp = copy.deepcopy(base_inputs)
            inp["stcr_projection"] = [x] * 10
            inp["terminal_stcr_input"] = str(x)
            inp["terminal_reinvestment_method"] = "Terminal StCR"
            _, res = calculate_valuation(inp)
            return float(res["value_per_share"])

        return eval_stcr, base_stcr

    if mode == "wacc":
        base_wacc = float(base_results["WACC"])

        def eval_wacc(x: float) -> float:
            return _evaluate_with_fixed_wacc(base_df, base_results, base_inputs, x)

        return eval_wacc, base_wacc

    if mode == "g":
        base_g = float(base_inputs.get("g", 0.03))

        def eval_g(x: float) -> float:
            inp = copy.deepcopy(base_inputs)
            inp["g"] = x
            _, res = calculate_valuation(inp)
            return float(res["value_per_share"])

        return eval_g, base_g

    if mode == "explicit_margin":
        orig_opm = (
            list(base_inputs["op_margin"])
            if isinstance(base_inputs["op_margin"], list)
            else [float(base_inputs["op_margin"])] * 10
        )
        base_avg_margin = sum(orig_opm) / 10.0

        def eval_explicit_margin(x: float) -> float:
            inp = copy.deepcopy(base_inputs)
            delta = x - base_avg_margin
            inp["op_margin"] = [m + delta for m in orig_opm]
            _, res = calculate_valuation(inp)
            return float(res["value_per_share"])

        return eval_explicit_margin, base_avg_margin

    raise ValueError(f"Modo no soportado: {mode}")


def _format_bound_value(mode: str, val: float) -> str:
    if mode == "stcr":
        return f"{val:.2f}x"
    return f"{val * 100:.1f}%"


def solve_reverse_fcff(
    base_inputs: Dict[str, Any],
    target_price: float,
    mode: str,
    sub_mode: str = "uniform",
) -> ReverseResult:
    """
    Despeja el valor de la variable indicada por `mode` tal que
    Valor_Por_Accion(x) == target_price.
    """
    low, high = MODE_BOUNDS[mode]
    label = MODE_LABELS[mode]

    if mode == "g":
        _, base_res = evaluate_valuation(base_inputs)
        term_wacc = float(base_res.get("terminal_wacc", base_res["WACC"]))
        high = min(high, max(low + 0.005, term_wacc - 0.002))

    evaluator, base_val = _build_price_evaluator(base_inputs, mode, sub_mode)

    def objective(x: float) -> float:
        return evaluator(x) - target_price

    f_low = objective(low)
    f_high = objective(high)

    # 1. Intentar brentq directo en los extremos
    if f_low * f_high <= 0:
        implied = float(brentq(objective, low, high, xtol=1e-6, maxiter=100))
        achieved = evaluator(implied)
        return ReverseResult(
            mode=mode,
            label=label,
            sub_mode=sub_mode,
            base_value=base_val,
            implied_value=implied,
            delta=implied - base_val,
            target_price=target_price,
            achieved_price=achieved,
            success=True,
            message="Solución exacta encontrada mediante brentq.",
            bounds=(low, high),
        )

    # 2. Respaldo: búsqueda por grilla para detectar cambio de signo interno
    grid = np.linspace(low, high, 40)
    vals = [objective(float(g)) for g in grid]
    for i in range(len(grid) - 1):
        if vals[i] * vals[i + 1] <= 0:
            implied = float(brentq(objective, float(grid[i]), float(grid[i + 1]), xtol=1e-6, maxiter=100))
            achieved = evaluator(implied)
            return ReverseResult(
                mode=mode,
                label=label,
                sub_mode=sub_mode,
                base_value=base_val,
                implied_value=implied,
                delta=implied - base_val,
                target_price=target_price,
                achieved_price=achieved,
                success=True,
                message="Solución encontrada mediante búsqueda por grilla + brentq.",
                bounds=(low, high),
            )

    # 3. Respaldo final: minimize_scalar sobre |f(x)|
    opt = minimize_scalar(lambda x: abs(objective(x)), bounds=(low, high), method="bounded")
    best_x = float(opt.x)
    achieved = evaluator(best_x)
    tol = max(0.50, 0.02 * abs(target_price))
    if abs(achieved - target_price) <= tol:
        return ReverseResult(
            mode=mode,
            label=label,
            sub_mode=sub_mode,
            base_value=base_val,
            implied_value=best_x,
            delta=best_x - base_val,
            target_price=target_price,
            achieved_price=achieved,
            success=True,
            message="Solución aproximada encontrada mediante minimize_scalar.",
            bounds=(low, high),
        )

    return ReverseResult(
        mode=mode,
        label=label,
        sub_mode=sub_mode,
        base_value=base_val,
        implied_value=None,
        delta=None,
        target_price=target_price,
        achieved_price=achieved,
        success=False,
        message=(
            f"El precio objetivo (${target_price:,.2f}) exige un valor de {label} "
            f"fuera del rango económico realista [{_format_bound_value(mode, low)}, {_format_bound_value(mode, high)}]."
        ),
        bounds=(low, high),
    )


def solve_all_modes(
    base_inputs: Dict[str, Any],
    target_price: float,
    cagr_sub_mode: str = "uniform",
    margin_sub_mode: str = "converge",
) -> List[ReverseResult]:
    """Ejecuta el solver de Reverse FCFF para todos los modos simultáneamente."""
    configs = [
        ("cagr", cagr_sub_mode),
        ("margin", margin_sub_mode),
        ("explicit_margin", "uniform"),
        ("stcr", "uniform"),
        ("wacc", "uniform"),
        ("g", "uniform"),
    ]
    return [solve_reverse_fcff(base_inputs, target_price, m, sm) for m, sm in configs]


def generate_sensitivity_curve(
    base_inputs: Dict[str, Any],
    mode: str,
    sub_mode: str = "uniform",
    n_points: int = 40,
) -> Tuple[List[float], List[float]]:
    """Genera puntos (x, Valor_Por_Accion) para graficar la curva de sensibilidad."""
    low, high = MODE_BOUNDS[mode]
    evaluator, _ = _build_price_evaluator(base_inputs, mode, sub_mode)
    xs = np.linspace(low, high, n_points).tolist()
    ys = [evaluator(float(x)) for x in xs]
    return xs, ys
