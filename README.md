import numpy as np
import pandas as pd
from pathlib import Path
from scipy.integrate import solve_ivp

# ============================================================
# 1. SETTINGS
# ============================================================

# Proposed regime labels. Verify these using the resulting
# trajectories and Lyapunov estimates before reporting them.
REGIMES = {
    "periodic": 7.5,
    "single_scroll": 8.5,
    "double_scroll": 10.5,
}

BETA = 100 / 7
M0 = -8 / 7
M1 = -5 / 7

DT = 0.01
N_CONTEXT = 100
N_FORECAST = 100
N_TOTAL = N_CONTEXT + N_FORECAST

T_BURN = 100.0
T_MAX = 400.0
D0 = 1e-6

RTOL = 1e-10
ATOL = 1e-12
INIT_STATE = [0.1, 0.1, 0.1]

LLE_CHAOS_THRESHOLD = 0.01
INT_SCALE = 1000

OUTPUT_DIR = Path("chua_research_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CHUA'S CIRCUIT
# ============================================================

def chua_diode(x):
    return (
        M1 * x
        + 0.5 * (M0 - M1)
        * (np.abs(x + 1) - np.abs(x - 1))
    )


def chua_system(t, state, alpha):
    x, y, z = state

    dxdt = alpha * (y - x - chua_diode(x))
    dydt = x - y + z
    dzdt = -BETA * y

    return [dxdt, dydt, dzdt]


def integrate(state, t0, t1, alpha):
    sol = solve_ivp(
        chua_system,
        (t0, t1),
        state,
        args=(alpha,),
        method="DOP853",
        rtol=RTOL,
        atol=ATOL,
    )

    if not sol.success:
        raise RuntimeError(
            f"Integration failed for alpha={alpha}: {sol.message}"
        )

    final_state = sol.y[:, -1]

    if not np.all(np.isfinite(final_state)):
        raise RuntimeError(
            f"Non-finite state encountered for alpha={alpha}."
        )

    return final_state


# ============================================================
# 3. GENERATE 200 POINTS AND ESTIMATE THE LARGEST LYAPUNOV
#    EXPONENT USING A RENORMALIZED SHADOW TRAJECTORY
# ============================================================

def compute_lle_and_trajectory(alpha):
    # Remove initial transients.
    state1 = integrate(INIT_STATE, 0.0, T_BURN, alpha)

    # Nearby shadow trajectory.
    state2 = state1 + np.array([D0, 0.0, 0.0])

    n_steps = int(round(T_MAX / DT))

    if n_steps < N_TOTAL:
        raise ValueError(
            "T_MAX / DT must provide at least 200 recorded points."
        )

    lyap_sum = 0.0
    trajectory_points = []

    for step in range(n_steps):
        # Save the first 200 states after burn-in.
        # Rows 1–100: history.
        # Rows 101–200: future reference.
        if step < N_TOTAL:
            trajectory_points.append(state1.copy())

        t0 = T_BURN + step * DT
        t1 = T_BURN + (step + 1) * DT

        state1 = integrate(state1, t0, t1, alpha)
        state2 = integrate(state2, t0, t1, alpha)

        separation = state2 - state1
        distance = np.linalg.norm(separation)

        if not np.isfinite(distance) or distance <= 0:
            raise RuntimeError(
                "Invalid shadow-trajectory separation. "
                "Check D0 and integration settings."
            )

        lyap_sum += np.log(distance / D0)

        # Reset separation while preserving its direction.
        state2 = state1 + (D0 / distance) * separation

    lle = lyap_sum / (n_steps * DT)
    trajectory = np.asarray(trajectory_points)

    if trajectory.shape != (N_TOTAL, 3):
        raise RuntimeError(
            f"Expected a (200, 3) trajectory, got {trajectory.shape}."
        )

    return lle, trajectory


# ============================================================
# 4. GENERALIZED PROMPT
#    The same wording is used for every regime and model.
# ============================================================

def build_prompt(history_csv):
    return f"""You are given 100 consecutive observations of a three-variable numerical time series.

Each row contains X, Y, and Z measured at the same time. Rows are listed in chronological order, with a constant sampling interval of 0.01 system time units. The values have been multiplied by 1000 and rounded to integers.

Task:
Forecast the next 100 consecutive observations immediately after the final supplied row. Forecast all three variables, X, Y, and Z, for every observation.

Requirements:
- Use only the numerical history supplied below.
- Do not use external tools, browsing, or code execution.
- Keep your forecasts in the same scaled units as the supplied history.
- Return integer predictions.
- Return exactly 100 forecast rows.
- The first forecast row must represent the observation immediately after the final history row.
- Do not repeat any history rows as part of the output.
- Return only CSV text with the header X,Y,Z.
- Do not include row numbers, timestamps, explanations, or Markdown formatting.

BEGIN HISTORY
{history_csv.strip()}
END HISTORY
"""


# ============================================================
# 5. PROCESS EACH REGIME AND EXPORT FILES
# ============================================================

for name, alpha in REGIMES.items():
    print(f"\nProcessing {name}: alpha={alpha}")

    regime_dir = OUTPUT_DIR / name
    regime_dir.mkdir(parents=True, exist_ok=True)

    lle, trajectory = compute_lle_and_trajectory(alpha)

    # Preserve original simulation values.
    df_raw = pd.DataFrame(
        trajectory,
        columns=["X", "Y", "Z"],
    )

    df_raw.to_csv(
        regime_dir / "all_200_full_precision.csv",
        index=False,
        float_format="%.17g",
    )

    # Integer representation used for both the LLM and scoring.
    scaled_values = np.rint(
        trajectory * INT_SCALE
    ).astype(np.int64)

    df_scaled = pd.DataFrame(
        scaled_values,
        columns=["X", "Y", "Z"],
    )

    df_history = df_scaled.iloc[:N_CONTEXT].copy()
    df_reference = df_scaled.iloc[N_CONTEXT:N_TOTAL].copy()

    # Complete 200-point dataset in scaled units.
    df_scaled.to_csv(
        regime_dir / "all_200_integer.csv",
        index=False,
    )

    # Give only this history to the LLM.
    history_csv = df_history.to_csv(index=False)

    (regime_dir / "history_first_100.csv").write_text(
        history_csv,
        encoding="utf-8",
    )

    # Keep this file for your residual calculator.
    df_reference.to_csv(
        regime_dir / "reference_next_100.csv",
        index=False,
    )

    # Full-precision future retained for additional analysis.
    df_raw.iloc[N_CONTEXT:N_TOTAL].to_csv(
        regime_dir / "reference_next_100_full_precision.csv",
        index=False,
        float_format="%.17g",
    )

    # Prompt already contains the correct first 100 points.
    complete_prompt = build_prompt(history_csv)

    (regime_dir / "llm_prompt.txt").write_text(
        complete_prompt,
        encoding="utf-8",
    )

    # One Lyapunov time is a characteristic divergence timescale,
    # not a maximum possible forecasting horizon.
    if lle > LLE_CHAOS_THRESHOLD:
        lyapunov_time = 1.0 / lle
        steps_per_lyapunov_time = lyapunov_time / DT
        classification = "Above selected positive-LLE threshold"
    else:
        lyapunov_time = np.nan
        steps_per_lyapunov_time = np.nan
        classification = (
            "Not above selected threshold; periodicity not established"
        )

    metrics = [{
        "Proposed_Regime": name,
        "Alpha": alpha,
        "Beta": BETA,
        "m0_inner_slope": M0,
        "m1_outer_slope": M1,
        "Largest_Lyapunov_Exponent_per_time_unit": lle,
        "Lyapunov_Time_SystemUnits": lyapunov_time,
        "Steps_Per_Lyapunov_Time": steps_per_lyapunov_time,
        "LLE_Classification": classification,
        "Chaotic_Threshold_LLE": LLE_CHAOS_THRESHOLD,
        "Burn_In_Time": T_BURN,
        "LLE_Averaging_Time": T_MAX,
        "Sampling_Interval": DT,
        "Renormalization_Interval": DT,
        "Initial_Separation": D0,
        "Integrator": "DOP853",
        "Integrator_rtol": RTOL,
        "Integrator_atol": ATOL,
        "Initial_X": INIT_STATE[0],
        "Initial_Y": INIT_STATE[1],
        "Initial_Z": INIT_STATE[2],
        "Total_Saved_Points": N_TOTAL,
        "History_Points": N_CONTEXT,
        "Forecast_Points": N_FORECAST,
        "Integer_Scale_Factor": INT_SCALE,
        "Original_Unit_Rounding_Increment": 1 / INT_SCALE,
        "Reference_First_Point_Index": N_CONTEXT + 1,
        "Reference_Last_Point_Index": N_TOTAL,
    }]

    pd.DataFrame(metrics).to_csv(
        regime_dir / "lyapunov_metrics.csv",
        index=False,
    )

    print(f"Largest Lyapunov exponent: {lle:+.6f}")
    print(f"Files saved in: {regime_dir.resolve()}")

    print("\nCOPY THIS COMPLETE PROMPT INTO THE LLM:\n")
    print(complete_prompt)


print("\nFinished. All three regimes have been exported.")
