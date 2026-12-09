"""
reverse_auditor.py
Motor de Auditoría de Expectativas Implícitas para Reverse FCFF.
Evalúa si el valor exigido por el mercado es económicamente plausible,
exigente (stretch) o poco realista frente al caso base y la tasa libre de riesgo en USD.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List

from reverse_solver import ReverseResult


@dataclass
class AuditVerdict:
    mode: str
    verdict: str  # "Alineado / Plausible" | "Exigente (Stretch)" | "Poco Realista / Tensión" | "N/A"
    technical_note: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def audit_reverse_result(result: ReverseResult, rfr: float) -> AuditVerdict:
    """Audita un resultado individual del solver Reverse FCFF."""
    if result.mode == "rd_cap_factor" and "N/A" in result.message:
        return AuditVerdict(
            mode=result.mode,
            verdict="N/A",
            technical_note="Sin gastos de I+D relevantes en el .json.",
        )

    if not result.success or result.implied_value is None or result.delta is None:
        return AuditVerdict(
            mode=result.mode,
            verdict="Poco Realista / Tensión",
            technical_note=result.message,
        )

    imp = result.implied_value
    delta = result.delta
    mode = result.mode

    if mode == "g":
        if imp > rfr:
            return AuditVerdict(
                mode=mode,
                verdict="Poco Realista / Tensión",
                technical_note=f"g implícito ({imp*100:.2f}%) supera la tasa libre de riesgo Rf en USD ({rfr*100:.2f}%).",
            )
        if abs(delta) <= 0.005:
            return AuditVerdict(
                mode=mode,
                verdict="Alineado / Plausible",
                technical_note=f"Brecha moderada ({delta*100:+.2f} pp) y g <= Rf ({rfr*100:.2f}%).",
            )
        return AuditVerdict(
            mode=mode,
            verdict="Exigente (Stretch)",
            technical_note=f"Exige un ajuste de {delta*100:+.2f} pp en crecimiento perpetuo.",
        )

    if mode == "wacc":
        if imp <= rfr:
            return AuditVerdict(
                mode=mode,
                verdict="Poco Realista / Tensión",
                technical_note=f"WACC implícito ({imp*100:.2f}%) es inferior o igual a Rf ({rfr*100:.2f}%).",
            )
        if abs(delta) <= 0.015:
            return AuditVerdict(
                mode=mode,
                verdict="Alineado / Plausible",
                technical_note=f"Retorno implícito cercano al WACC base ({delta*100:+.2f} pp).",
            )
        return AuditVerdict(
            mode=mode,
            verdict="Exigente (Stretch)",
            technical_note=f"Exige una prima/descuento de {delta*100:+.2f} pp en costo de capital.",
        )

    if mode == "cagr":
        if imp > 0.35 or imp < -0.10:
            return AuditVerdict(
                mode=mode,
                verdict="Poco Realista / Tensión",
                technical_note=f"CAGR implícito ({imp*100:.2f}%) en nivel extremo a 10 años.",
            )
        if abs(delta) <= 0.03:
            return AuditVerdict(
                mode=mode,
                verdict="Alineado / Plausible",
                technical_note=f"Crecimiento implícito cercano al caso base ({delta*100:+.2f} pp).",
            )
        return AuditVerdict(
            mode=mode,
            verdict="Exigente (Stretch)",
            technical_note=f"El mercado descuenta {delta*100:+.2f} pp frente al CAGR base.",
        )

    if mode in ("margin", "explicit_margin"):
        if imp >= 0.60 or imp < 0.0:
            return AuditVerdict(
                mode=mode,
                verdict="Poco Realista / Tensión",
                technical_note=f"Margen operativo implícito ({imp*100:.2f}%) fuera de rango operativo normal.",
            )
        if abs(delta) <= 0.03:
            return AuditVerdict(
                mode=mode,
                verdict="Alineado / Plausible",
                technical_note=f"Margen implícito consistente con el caso base ({delta*100:+.2f} pp).",
            )
        return AuditVerdict(
            mode=mode,
            verdict="Exigente (Stretch)",
            technical_note=f"Exige una variación de {delta*100:+.2f} pp en margen operativo.",
        )

    if mode == "stcr":
        if imp > 8.0 or imp < 0.3:
            return AuditVerdict(
                mode=mode,
                verdict="Poco Realista / Tensión",
                technical_note=f"StCR implícito ({imp:.2f}x) refleja eficiencia de capital extrema.",
            )
        if abs(delta) <= 0.5:
            return AuditVerdict(
                mode=mode,
                verdict="Alineado / Plausible",
                technical_note=f"Eficiencia de capital alineada al caso base ({delta:+.2f}x).",
            )
        return AuditVerdict(
            mode=mode,
            verdict="Exigente (Stretch)",
            technical_note=f"Exige un cambio de {delta:+.2f}x en Sales-to-Capital Ratio.",
        )

    if mode == "rd_cap_factor":
        if imp > 2.0 or imp < 0.1:
            return AuditVerdict(
                mode=mode,
                verdict="Poco Realista / Tensión",
                technical_note=f"Factor de I+D ({imp*100:.1f}%) muy alejado del estándar Damodaran (100%).",
            )
        if abs(delta) <= 0.25:
            return AuditVerdict(
                mode=mode,
                verdict="Alineado / Plausible",
                technical_note=f"Ajuste de capitalización I+D moderado ({delta*100:+.1f} pp).",
            )
        return AuditVerdict(
            mode=mode,
            verdict="Exigente (Stretch)",
            technical_note=f"Requiere ajustar la capitalización de I+D en {delta*100:+.1f} pp.",
        )

    if mode == "dilution_multiplier":
        if imp > 1.50 or imp < 0.70:
            return AuditVerdict(
                mode=mode,
                verdict="Poco Realista / Tensión",
                technical_note=f"Multiplicador de dilución ({imp:.2f}x) implica cambio severo en conteo accionario.",
            )
        if abs(delta) <= 0.10:
            return AuditVerdict(
                mode=mode,
                verdict="Alineado / Plausible",
                technical_note=f"Impacto de dilución acotado ({delta:+.2f}x).",
            )
        return AuditVerdict(
            mode=mode,
            verdict="Exigente (Stretch)",
            technical_note=f"Exige un multiplicador de acciones diluidas de {imp:.2f}x ({delta:+.2f}x).",
        )

    return AuditVerdict(mode=mode, verdict="Alineado / Plausible", technical_note="Dentro de rango.")


def audit_all_results(results: List[ReverseResult], rfr: float) -> List[AuditVerdict]:
    """Audita una lista de resultados del solver."""
    return [audit_reverse_result(r, rfr) for r in results]


def build_executive_audit_summary(
    results: List[ReverseResult],
    audits: List[AuditVerdict],
    baseline_summary: Dict[str, Any],
    target_price: float,
) -> Dict[str, Any]:
    """Genera el veredicto ejecutivo consolidado para mostrar en Streamlit."""
    intrinsic = float(baseline_summary["intrinsic_value"])
    gap_pct = ((target_price / intrinsic) - 1.0) * 100.0 if intrinsic > 0 else 0.0

    counts = {
        "Alineado / Plausible": sum(1 for a in audits if a.verdict == "Alineado / Plausible"),
        "Exigente (Stretch)": sum(1 for a in audits if a.verdict == "Exigente (Stretch)"),
        "Poco Realista / Tensión": sum(1 for a in audits if a.verdict == "Poco Realista / Tensión"),
        "N/A": sum(1 for a in audits if a.verdict == "N/A"),
    }

    if target_price > intrinsic * 1.05:
        stance = "Mercado Optimista (Sobre-descuenta expectativas)"
        stance_detail = (
            f"El precio de mercado (${target_price:,.2f}) está {gap_pct:+.1f}% por encima de tu "
            f"valoración base (${intrinsic:,.2f}), exigiendo mejoras operativas o menor riesgo."
        )
    elif target_price < intrinsic * 0.95:
        stance = "Mercado Conservador (Sub-descuenta expectativas)"
        stance_detail = (
            f"El precio de mercado (${target_price:,.2f}) está {gap_pct:+.1f}% por debajo de tu "
            f"valoración base (${intrinsic:,.2f}), descontando un escenario más cauteloso."
        )
    else:
        stance = "Mercado Alineado con tu Caso Base"
        stance_detail = (
            f"El precio de mercado (${target_price:,.2f}) se ubica dentro de ±5% de tu "
            f"valoración base (${intrinsic:,.2f})."
        )

    return {
        "stance": stance,
        "stance_detail": stance_detail,
        "counts": counts,
    }
