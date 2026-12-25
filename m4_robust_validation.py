import pandas as pd
import numpy as np
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUT = BASE / "processed"

REPS = 3000
rng = np.random.default_rng(42)

print("\n==========================================")
print("     M4 ROBUST STATISTICAL VALIDATION")
print("==========================================")

data = pd.read_csv(OUT / "m4_customer_level_metrics.csv")

treatment = data[
    data["experiment_group"] == "free_delivery"
].reset_index(drop=True)

control = data[
    data["experiment_group"] == "control"
].reset_index(drop=True)

if len(treatment) == 0 or len(control) == 0:
    raise ValueError("One or both experiment groups are empty.")

def metrics(frame):
    users = len(frame)
    orders = frame["night_orders"].sum()
    gmv = frame["night_gmv"].sum()
    cm = frame["variable_cm"].sum()

    return np.array([
        frame["converted"].mean(),
        orders / users,
        gmv / orders if orders > 0 else np.nan,
        cm / users
    ])

metric_names = [
    "conversion_rate",
    "orders_per_assigned_user",
    "order_weighted_aov",
    "variable_cm_per_assigned_user"
]

observed = metrics(treatment) - metrics(control)

bootstrap_differences = np.zeros((REPS, 4))

treatment_n = len(treatment)
control_n = len(control)

for i in range(REPS):
    t_indices = rng.integers(0, treatment_n, treatment_n)
    c_indices = rng.integers(0, control_n, control_n)

    t_sample = treatment.iloc[t_indices]
    c_sample = control.iloc[c_indices]

    bootstrap_differences[i] = (
        metrics(t_sample) - metrics(c_sample)
    )

results = []

for j, name in enumerate(metric_names):
    values = bootstrap_differences[:, j]
    values = values[np.isfinite(values)]

    lower = np.percentile(values, 2.5)
    upper = np.percentile(values, 97.5)

    standard_error = np.std(values, ddof=1)

    if standard_error == 0:
        z_score = 0
        p_value = 1
    else:
        z_score = observed[j] / standard_error
        p_value = math.erfc(abs(z_score) / math.sqrt(2))

    results.append({
        "metric": name,
        "free_minus_control": observed[j],
        "bootstrap_ci_95_lower": lower,
        "bootstrap_ci_95_upper": upper,
        "bootstrap_standard_error": standard_error,
        "approx_two_sided_p_value": p_value,
        "significant_at_5_pct": p_value < 0.05
    })

results = pd.DataFrame(results)

results.to_csv(
    OUT / "m4_robust_statistical_validation.csv",
    index=False
)

print("\nGROUP SIZES")
print("Free delivery:", treatment_n)
print("Control:", control_n)

print("\nOBSERVED DIFFERENCES")
for name, value in zip(metric_names, observed):
    print(f"{name}: {value:.6f}")

print("\nBOOTSTRAP VALIDATION RESULTS")
print(results.round(6).to_string(index=False))

print("\nSaved:")
print("processed/m4_robust_statistical_validation.csv")

print("\nROBUST VALIDATION COMPLETED")