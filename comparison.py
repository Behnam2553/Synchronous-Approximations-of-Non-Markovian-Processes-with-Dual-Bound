from __future__ import annotations

import csv
import math
from pathlib import Path


_REFERENCE_REL_TOL = 2e-3


def load_reference(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_comparison_table(
    reference_rows: list[dict[str, str]],
    computed: dict[str, dict[str, float]],
    lambda_values: list[float],
    *,
    binary: bool,
) -> str:
    headers = ["Approach"]
    value_columns: list[str] = []
    for lam in lambda_values:
        key = f"{lam}"
        headers += [f"lam={key} P_idle", f"lam={key} P_full", f"lam={key} R"]
        value_columns += [
            f"lambda_{key}_P_idle",
            f"lambda_{key}_P_full",
            f"lambda_{key}_R",
        ]

    rows: list[list[str]] = []
    for ref_row in reference_rows:
        approach = ref_row["approach"]
        comp_row = computed.get(approach, {})
        values = [approach]
        for col in value_columns:
            ref_val = ref_row.get(col, "")
            comp_val = comp_row.get(col)
            if binary:
                values.append("✅" if _matches(comp_val, ref_val) else "❌")
            else:
                if _matches(comp_val, ref_val):
                    values.append(ref_val.strip())
                else:
                    values.append(_format_like_ref(comp_val, ref_val))
        rows.append(values)

    return _render_table(headers, rows)


def _matches(value: float | None, reference: str) -> bool:
    if value is None:
        return False
    ref_text = reference.strip()
    if _format_like_ref(value, ref_text) == ref_text:
        return True

    try:
        ref_value = float(ref_text)
    except ValueError:
        return False
    return math.isclose(value, ref_value, rel_tol=_REFERENCE_REL_TOL, abs_tol=0.0)


def _format_like_ref(value: float | None, reference: str) -> str:
    if value is None:
        return "N/A"
    ref = reference.strip()
    if "e" in ref.lower():
        sig = sum(1 for c in ref.lower().split("e", 1)[0] if c.isdigit())
        mantissa, exponent = f"{value:.{sig - 1}e}".split("e")
        return f"{mantissa}e{int(exponent):+d}"
    if "." in ref:
        decimals = len(ref.split(".", 1)[1])
        return f"{value:.{decimals}f}"
    return str(int(round(value)))


def _render_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, v in enumerate(row):
            widths[i] = max(widths[i], len(v))

    sep = " | "
    divider = "-+-".join("-" * w for w in widths)
    lines = [
        sep.join(h.ljust(w) for h, w in zip(headers, widths)),
        divider,
    ]
    for row in rows:
        lines.append(sep.join(v.ljust(w) for v, w in zip(row, widths)))
    return "\n".join(lines)
