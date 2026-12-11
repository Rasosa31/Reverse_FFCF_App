"""
app_reverse.py
Interfaz web en Streamlit para el motor de Reverse FCFF (Expectativas Implícitas de Mercado).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from reverse_auditor import (
    AuditVerdict,
    audit_all_results,
    build_executive_audit_summary,
)
from reverse_solver import (
    MODE_LABELS,
    ReverseResult,
    evaluate_valuation,
    extract_baseline_summary,
    generate_sensitivity_curve,
    json_to_engine_inputs,
    solve_all_modes,
    solve_reverse_fcff,
)

st.set_page_config(
    page_title="Reverse FCFF | Expectativas Implícitas de Mercado",
    page_icon="📈",
    layout="wide",
)


def _discover_local_jsons() -> Dict[str, Path]:
    """Busca archivos .json en ./jsons y en el directorio actual."""
    found: Dict[str, Path] = {}
    for folder in [Path("jsons"), Path(".")]:
        if folder.exists() and folder.is_dir():
            for p in sorted(folder.glob("*.json")):
                label = f"{p.parent.name}/{p.name}" if p.parent.name == "jsons" else p.name
                found[label] = p
    return found


def _format_metric_value(mode: str, val: float | None, message: str = "") -> str:
    if val is None:
        return "Fuera de rango"
    if mode == "stcr":
        return f"{val:.2f}x"
    return f"{val * 100:.2f}%"


def _format_delta(mode: str, delta: float | None) -> str:
    if delta is None:
        return "—"
    if mode == "stcr":
        return f"{delta:+.2f}x"
    return f"{delta * 100:+.2f} pp"


def _build_comparison_df(
    results: List[ReverseResult], audits: List[AuditVerdict]
) -> pd.DataFrame:
    rows = []
    for r, a in zip(results, audits):
        if "N/A" in r.message:
            estado = "ℹ️ N/A"
        elif r.success:
            estado = "✅ Convergió"
        else:
            estado = "⚠️ Fuera de rango"
        rows.append(
            {
                "Métrica": r.label,
                "Valor en tu Valoración (.json)": _format_metric_value(r.mode, r.base_value, r.message),
                "Valor Implícito por el Mercado": _format_metric_value(r.mode, r.implied_value, r.message),
                "Brecha (Delta)": _format_delta(r.mode, r.delta),
                "Estado": estado,
                "Dictamen de Auditoría": a.verdict,
                "Nota Técnica": a.technical_note,
            }
        )
    return pd.DataFrame(rows)


def _plot_sensitivity(
    base_inputs: Dict[str, Any],
    result: ReverseResult,
    currency: str,
) -> go.Figure:
    xs, ys = generate_sensitivity_curve(base_inputs, result.mode, result.sub_mode, n_points=50)
    is_pct = result.mode != "stcr"
    x_plot = [x * 100.0 if is_pct else x for x in xs]
    x_title = f"{result.label} (%)" if is_pct else f"{result.label} (x)"

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_plot,
            y=ys,
            mode="lines",
            name="Valor Intrínseco por Acción",
            line=dict(color="#1f77b4", width=3),
        )
    )

    # Línea horizontal: Precio de Mercado objetivo
    fig.add_hline(
        y=result.target_price,
        line_dash="dash",
        line_color="#ff7f0e",
        annotation_text=f"Precio Mercado: {currency} {result.target_price:,.2f}",
        annotation_position="top left",
    )

    # Punto base del .json
    base_x_plot = result.base_value * 100.0 if is_pct else result.base_value
    fig.add_trace(
        go.Scatter(
            x=[base_x_plot],
            y=[evaluate_valuation(base_inputs)[1]["value_per_share"]],
            mode="markers",
            name="Caso Base (.json)",
            marker=dict(color="#2ca02c", size=11, symbol="circle"),
        )
    )

    # Punto de equilibrio implícito
    if result.success and result.implied_value is not None and result.achieved_price is not None:
        imp_x_plot = result.implied_value * 100.0 if is_pct else result.implied_value
        fig.add_trace(
            go.Scatter(
                x=[imp_x_plot],
                y=[result.achieved_price],
                mode="markers",
                name="Equilibrio Implícito",
                marker=dict(color="#d62728", size=14, symbol="star"),
            )
        )

    fig.update_layout(
        title=f"Sensibilidad: Valor Intrínseco vs. {result.label}",
        xaxis_title=x_title,
        yaxis_title=f"Valor por Acción ({currency})",
        template="plotly_white",
        hovermode="x unified",
        height=460,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def main() -> None:
    st.title("📈 Reverse FCFF — Expectativas Implícitas de Mercado")
    st.caption(
        "Motor de valoración inversa basado en la metodología FCFF de Aswath Damodaran. "
        "Despeja qué expectativa descuenta el precio actual de mercado, ceteris paribus."
    )

    # ── Sidebar: Carga de JSON y Configuración ───────────────────────────────
    with st.sidebar:
        st.header("1. Cargar Caso Base (.json)")
        source_mode = st.radio(
            "Origen del archivo",
            ["Seleccionar archivo local", "Subir archivo .json"],
            horizontal=False,
        )

        raw_json: Dict[str, Any] | None = None
        source_name = ""

        if source_mode == "Subir archivo .json":
            uploaded = st.file_uploader("Sube tu archivo .json de data_frame_fcff", type=["json"])
            if uploaded is not None:
                raw_json = json.load(uploaded)
                source_name = uploaded.name
        else:
            local_files = _discover_local_jsons()
            if not local_files:
                st.warning("No se encontraron archivos .json en `/jsons` ni en la carpeta actual.")
            else:
                selected_label = st.selectbox("Archivo .json disponible", list(local_files.keys()))
                with open(local_files[selected_label], "r", encoding="utf-8") as f:
                    raw_json = json.load(f)
                source_name = selected_label

        if raw_json is None:
            st.info("Selecciona o sube un archivo `.json` para comenzar.")
            return

        base_inputs = json_to_engine_inputs(raw_json)
        base_df, base_results = evaluate_valuation(base_inputs)
        summary = extract_baseline_summary(raw_json, base_df, base_results)

        st.divider()
        st.header("2. Precio Objetivo & Modo")
        target_price = st.number_input(
            f"Precio de Mercado de Referencia ({summary['currency']})",
            min_value=0.01,
            value=float(summary["market_price"]) if summary["market_price"] > 0 else 100.0,
            step=1.0,
            format="%.2f",
        )

        rfr_pct = st.number_input(
            "Tasa Libre de Riesgo USD (Rf %)",
            min_value=0.0,
            max_value=20.0,
            value=float(base_inputs.get("RFR", 0.045) * 100.0),
            step=0.10,
            format="%.2f",
            help="Tasa del Tesoro de EE. UU. a 10 años. Se usa como tope estructural para g implícito.",
        )
        rfr_val = rfr_pct / 100.0

        mode_options = {
            "CAGR de Ingresos Implícito (Años 1-10)": "cagr",
            "Margen Operacional Terminal Implícito": "margin",
            "Margen Operativo Promedio (Años 1-10)": "explicit_margin",
            "Sales-to-Capital Ratio (StCR) Implícito": "stcr",
            "WACC Implícito (Retorno Esperado)": "wacc",
            "Tasa de Crecimiento Perpetuo (g)": "g",
        }
        selected_mode_label = st.selectbox("Variable a despejar", list(mode_options.keys()))
        selected_mode = mode_options[selected_mode_label]

        cagr_sub_mode = "uniform"
        margin_sub_mode = "converge"

        if selected_mode == "cagr":
            cagr_choice = st.radio(
                "Curva de crecimiento",
                ["Crecimiento uniforme (10 años)", "Escalar curva original del .json"],
            )
            cagr_sub_mode = "uniform" if "uniforme" in cagr_choice else "scaled"

        if selected_mode == "margin":
            margin_choice = st.radio(
                "Trayectoria de márgenes",
                [
                    "Convergencia lineal al Año 10",
                    "Ajuste paralelo a la curva original",
                    "Solo Margen Terminal (dejar Años 1-10 intactos)",
                ],
            )
            if "Convergencia" in margin_choice:
                margin_sub_mode = "converge"
            elif "paralelo" in margin_choice:
                margin_sub_mode = "parallel"
            else:
                margin_sub_mode = "terminal_only"

        run_all_btn = st.button("🚀 Calcular todas las variables simultáneamente", use_container_width=True)

    # ── Panel Resumen del Caso Base ──────────────────────────────────────────
    st.subheader(f"Caso Base: {summary['company_name']} ({summary['ticker']})")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Precio de Mercado", f"{summary['currency']} {target_price:,.2f}")
    c2.metric(
        "Valor Intrínseco Base",
        f"{summary['currency']} {summary['intrinsic_value']:,.2f}",
        delta=f"{((summary['intrinsic_value'] / target_price) - 1.0) * 100:+.2f}% vs Mercado",
    )
    c3.metric("WACC Base", f"{summary['wacc_base'] * 100:.2f}%")
    c4.metric("CAGR Ingresos Base (10A)", f"{summary['cagr_base'] * 100:.2f}%")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Margen Operativo Terminal", f"{summary['terminal_margin_base'] * 100:.2f}%")
    c6.metric("StCR Base (Año 10)", f"{summary['stcr_base']:.2f}x")
    c7.metric("Acciones Diluidas", f"{summary['diluted_shares']:,.2f}")
    c8.metric("Archivo Origen", source_name)

    st.divider()

    # ── Ejecución del Solver y Auditoría ─────────────────────────────────────
    active_sub_mode = cagr_sub_mode if selected_mode == "cagr" else (margin_sub_mode if selected_mode == "margin" else "uniform")
    single_result = solve_reverse_fcff(base_inputs, target_price, selected_mode, active_sub_mode)

    if run_all_btn:
        all_results = solve_all_modes(base_inputs, target_price, cagr_sub_mode, margin_sub_mode)
    else:
        all_results = [single_result]

    audits = audit_all_results(all_results, rfr_val)
    exec_audit = build_executive_audit_summary(all_results, audits, summary, target_price)

    # ── Resumen Ejecutivo de Auditoría ───────────────────────────────────────
    st.subheader("🛡️ Resumen Ejecutivo de Auditoría")
    st.info(f"**{exec_audit['stance']}** — {exec_audit['stance_detail']}")
    ac1, ac2, ac3, ac4 = st.columns(4)
    ac1.metric("Alineado / Plausible", exec_audit["counts"]["Alineado / Plausible"])
    ac2.metric("Exigente (Stretch)", exec_audit["counts"]["Exigente (Stretch)"])
    ac3.metric("Poco Realista / Tensión", exec_audit["counts"]["Poco Realista / Tensión"])
    ac4.metric("N/A", exec_audit["counts"]["N/A"])

    # ── Tabla Comparativa ────────────────────────────────────────────────────
    st.subheader("Comparativa: Tu Valoración vs. Expectativa Implícita del Mercado")
    comp_df = _build_comparison_df(all_results, audits)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    for res in all_results:
        if not res.success and "N/A" not in res.message:
            st.warning(res.message)

    # ── Gráfico de Sensibilidad (Plotly) ─────────────────────────────────────
    if "N/A" not in single_result.message:
        st.subheader(f"Análisis de Sensibilidad — {MODE_LABELS[selected_mode]}")
        fig = _plot_sensitivity(base_inputs, single_result, summary["currency"])
        st.plotly_chart(fig, use_container_width=True)

    # ── Exportación de Auditoría .json ───────────────────────────────────────
    audit_payload = {
        "timestamp": datetime.now().isoformat(),
        "source_file": source_name,
        "ticker": summary["ticker"],
        "company_name": summary["company_name"],
        "currency": summary["currency"],
        "target_market_price": target_price,
        "rfr_usd": rfr_val,
        "baseline_summary": summary,
        "executive_audit": exec_audit,
        "reverse_fcff_results": [r.to_dict() for r in all_results],
        "audit_verdicts": [a.to_dict() for a in audits],
    }
    st.download_button(
        label="💾 Exportar Auditoría Reverse FCFF (.json)",
        data=json.dumps(audit_payload, indent=2, ensure_ascii=False),
        file_name=f"Reverse_FCFF_{summary['ticker']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
        mime="application/json",
    )


if __name__ == "__main__":
    main()
