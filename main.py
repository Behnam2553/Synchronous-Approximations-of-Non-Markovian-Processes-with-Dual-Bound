from __future__ import annotations

import sys
from pathlib import Path

from methods.erlang import solve as solve_erlang
from methods.cme import solve as solve_cme
from methods.fast_slow import solve as solve_fast_slow
from comparison import load_reference, build_comparison_table

# ==========================================================================
# System parameters (M/D/2/K)
# ==========================================================================
SERVICE_TIME = 1.0
CAPACITY = 10          # K
LAMBDA_VALUES = [0.1, 0.5]

# ==========================================================================
# Erlang method parameters
# ==========================================================================
RUN_ERLANG = True
#ERLANG_PHASE_COUNTS = [1, 2, 10, 100]
ERLANG_PHASE_COUNTS = [100]
ERLANG_STATIONARY_METHOD = "power"   # "power", "jacobi", or "gauss_seidel"
ERLANG_TOLERANCE = 1e-12
ERLANG_MAX_ITERATIONS = 50_000
ERLANG_RELAXATION = None             # required for jacobi / gauss_seidel

# ==========================================================================
# CME method parameters
# ==========================================================================
RUN_CME = True
'''CME_TARGETS = [
    {"name": "CME 5",  "phases": 5,  "scv": 0.026},
    {"name": "CME 10", "phases": 10, "scv": 0.0057},
    {"name": "CME 15", "phases": 15, "scv": 0.0024},
]'''

CME_TARGETS = [
    {"name": "CME 15", "phases": 15, "scv": 0.0024},
]

# ==========================================================================
# Fast/Slow method parameters
# ==========================================================================
RUN_FAST_SLOW = True
#FAST_SLOW_VARIANTS = [
#    "faster",
#    "faster 2",
#    "faster 10",
#    "faster 100",
#    "slower 100",
#    "slower 10",
#    "slower 2",
#    "slower 1",
#    "slower",
#]

FAST_SLOW_VARIANTS = [
    "faster",
    "faster 2",
    "slower 2",
    "slower",
]

FAST_SLOW_PRECISION = 20

# ==========================================================================
# Reference file for comparison
# ==========================================================================
REFERENCE_PATH = Path(__file__).resolve().parent / "results_from_paper.csv"


# ==========================================================================
# Main
# ==========================================================================
def main() -> None:
    _configure_stdio()
    computed: dict[str, dict[str, float]] = {}

    for lam in LAMBDA_VALUES:
        key = f"{lam}"

        if RUN_ERLANG:
            import time
            _t0 = time.perf_counter()
            for r in solve_erlang(
                arrival_rate=lam,
                service_time=SERVICE_TIME,
                capacity=CAPACITY,
                phase_counts=ERLANG_PHASE_COUNTS,
                stationary_method=ERLANG_STATIONARY_METHOD,
                tolerance=ERLANG_TOLERANCE,
                max_iterations=ERLANG_MAX_ITERATIONS,
                relaxation=ERLANG_RELAXATION,
            ):
                _store(computed, r, key)
            print(f"Erlang (lam={lam:.1f}): {time.perf_counter() - _t0:.6f} s")

        if RUN_CME:
            import time
            _t0 = time.perf_counter()
            for r in solve_cme(
                arrival_rate=lam,
                service_time=SERVICE_TIME,
                capacity=CAPACITY,
                targets=CME_TARGETS,
            ):
                _store(computed, r, key)
            print(f"CME (lam={lam:.1f}): {time.perf_counter() - _t0:.6f} s")

        if RUN_FAST_SLOW:
            import time
            _t0 = time.perf_counter()
            for r in solve_fast_slow(
                arrival_rate=lam,
                service_time=SERVICE_TIME,
                capacity=CAPACITY,
                variants=FAST_SLOW_VARIANTS,
                precision_digits=FAST_SLOW_PRECISION,
            ):
                _store(computed, r, key)
            print(f"Fast-SLow (lam={lam:.1f}): {time.perf_counter() - _t0:.6f} s")


    reference = load_reference(REFERENCE_PATH)

    print("Calculated Results")
    print(build_comparison_table(reference, computed, LAMBDA_VALUES, binary=False))
    print()
    print("Correctness Table (✅ = matches paper formatting, ❌ = otherwise)")
    print(build_comparison_table(reference, computed, LAMBDA_VALUES, binary=True))
    print()
    print("N/A means the current solver set does not produce that reference row.")


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")


def _store(computed: dict[str, dict[str, float]], result: dict, lambda_key: str) -> None:
    approach = str(result["approach"])
    row = computed.setdefault(approach, {})
    row[f"lambda_{lambda_key}_P_idle"] = float(result["p_idle"])
    row[f"lambda_{lambda_key}_P_full"] = float(result["p_full"])
    row[f"lambda_{lambda_key}_R"] = float(result["response_time"])


if __name__ == "__main__":
    main()
