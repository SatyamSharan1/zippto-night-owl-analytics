import pandas as pd
import numpy as np
import math
import json
from pathlib import Path

# ==========================================
# M4 - EXPERIMENT ANALYSIS
# ==========================================

BASE = Path(__file__).resolve().parent
OUT = BASE / "processed"
OUT.mkdir(exist_ok=True)

LAUNCH_DATE = pd.Timestamp("2026-09-28")
GROSS_MARGIN = 0.22
PACKAGING_COST = 7.0

print("\n==========================================")
print("       M4 EXPERIMENT ANALYSIS")
print("==========================================")

# ==========================================
# 1. LOAD DATA
# ==========================================

assignments = pd.read_csv(BASE / "experiment_assignment.csv")
customers = pd.read_csv(BASE / "customers.csv")
orders = pd.read_csv(OUT / "delivered_orders.csv")
refunds = pd.read_csv(OUT / "refunds.csv")
rider_costs = pd.read_csv(BASE / "cost_rider_by_hour.csv")
cost_sheet = json.loads((BASE / "cost_sheet.json").read_text())

# ==========================================
# 2. VALIDATE DATA
# ==========================================

assignments["assigned_at"] = pd.to_datetime(
    assignments["assigned_at"], errors="coerce"
)

orders["created_at_ist"] = pd.to_datetime(
    orders["created_at_ist"], errors="coerce"
)

refunds["original_created_at_ist"] = pd.to_datetime(
    refunds["original_created_at_ist"], errors="coerce"
)

if assignments["customer_id"].duplicated().any():
    raise ValueError("Duplicate customer IDs in experiment assignments.")

if assignments["experiment_group"].isna().any():
    raise ValueError("Missing experiment group.")

if set(assignments["experiment_group"].unique()) != {
    "free_delivery", "control"
}:
    raise ValueError("Unexpected experiment group names.")

missing_customers = (
    set(assignments["customer_id"]) - set(customers["customer_id"])
)

if missing_customers:
    raise ValueError(
        f"{len(missing_customers)} assigned customers missing from customers.csv"
    )

print("\nDATA VALIDATION")
print("Assigned customers:", len(assignments))
print("Unique assigned customers:", assignments["customer_id"].nunique())
print("Missing customer records:", len(missing_customers))

# ==========================================
# 3. RANDOMISATION CHECK
# ==========================================

assigned = assignments.merge(
    customers[["customer_id", "city"]],
    on="customer_id",
    how="left",
    validate="one_to_one"
)

# Compare customer behaviour before experiment launch.
baseline_orders = orders[
    orders["created_at_ist"] < LAUNCH_DATE
].copy()

baseline_customer = (
    baseline_orders.groupby("customer_id")
    .agg(
        baseline_orders=("order_id", "nunique"),
        baseline_gmv=("gmv", "sum")
    )
    .reset_index()
)

assigned = assigned.merge(
    baseline_customer,
    on="customer_id",
    how="left"
)

assigned[["baseline_orders", "baseline_gmv"]] = (
    assigned[["baseline_orders", "baseline_gmv"]].fillna(0)
)

# City distribution by experiment group.
city_balance = pd.crosstab(
    assigned["city"],
    assigned["experiment_group"],
    normalize="columns"
) * 100

city_balance.to_csv(
    OUT / "m4_city_randomisation_check.csv"
)

def calculate_smd(treatment, control):
    treatment = np.asarray(treatment, dtype=float)
    control = np.asarray(control, dtype=float)

    pooled_sd = math.sqrt(
        (
            np.var(treatment, ddof=1)
            + np.var(control, ddof=1)
        ) / 2
    )

    if pooled_sd == 0:
        return 0.0

    return (np.mean(treatment) - np.mean(control)) / pooled_sd


randomisation_rows = []

for metric in ["baseline_orders", "baseline_gmv"]:
    treatment_values = assigned.loc[
        assigned["experiment_group"] == "free_delivery", metric
    ]

    control_values = assigned.loc[
        assigned["experiment_group"] == "control", metric
    ]

    randomisation_rows.append({
        "metric": metric,
        "free_delivery_mean": treatment_values.mean(),
        "control_mean": control_values.mean(),
        "standardised_mean_difference": calculate_smd(
            treatment_values, control_values
        )
    })

randomisation_results = pd.DataFrame(randomisation_rows)

randomisation_results.to_csv(
    OUT / "m4_baseline_randomisation_check.csv",
    index=False
)

# ==========================================
# 4. SELECT NIGHT ORDERS
# ==========================================

orders["hour"] = orders["created_at_ist"].dt.hour

night_orders = orders[
    (orders["created_at_ist"] >= LAUNCH_DATE)
    & (orders["hour"].isin([0, 1, 2, 3]))
].copy()

night_orders = night_orders.merge(
    assignments[["customer_id", "experiment_group"]],
    on="customer_id",
    how="left",
    validate="many_to_one"
)

unassigned_orders = night_orders["experiment_group"].isna().sum()

if unassigned_orders:
    raise ValueError(
        f"{unassigned_orders} night orders belong to unassigned customers."
    )

print("\nNIGHT ORDER VALIDATION")
print("Night orders:", night_orders["order_id"].nunique())
print("Unassigned night orders:", unassigned_orders)

# ==========================================
# 5. CALCULATE VARIABLE CONTRIBUTION
# ==========================================

# IMPORTANT: Actual column is rider_cost_per_order.
rider_costs = rider_costs.rename(
    columns={"rider_cost_per_order": "rider_cost"}
)

night_orders = night_orders.merge(
    rider_costs[["hour", "rider_cost"]],
    on="hour",
    how="left",
    validate="many_to_one"
)

if night_orders["rider_cost"].isna().any():
    raise ValueError("Some night orders have no rider cost.")

night_orders["variable_cm"] = (
    GROSS_MARGIN * (
        night_orders["gmv"] - night_orders["discount"]
    )
    + night_orders["delivery_fee"]
    - night_orders["rider_cost"]
    - PACKAGING_COST
)

# ==========================================
# 6. REFUND ADJUSTMENTS
# ==========================================

linked_refunds = refunds[
    refunds["is_linked"].astype(str).str.lower().isin(
        ["true", "1"]
    )
].copy()

# Match refunds to their original night orders.
refund_adjustments = linked_refunds.merge(
    night_orders[
        ["order_id", "customer_id", "experiment_group"]
    ],
    left_on="original_order_id",
    right_on="order_id",
    how="inner",
    suffixes=("_refund", "_original")
)

# Refund GMV is negative.
# Only the gross-margin effect is applied.
refund_adjustments["refund_cm_effect"] = (
    GROSS_MARGIN * refund_adjustments["gmv"]
)

refund_by_customer = (
    refund_adjustments.groupby("customer_id")
    ["refund_cm_effect"].sum()
)

print("Linked refunds matched to night orders:",
      len(refund_adjustments))

# ==========================================
# 7. CUSTOMER-LEVEL METRICS
# ==========================================

customer_metrics = (
    night_orders.groupby("customer_id")
    .agg(
        night_orders=("order_id", "nunique"),
        night_gmv=("gmv", "sum"),
        variable_cm=("variable_cm", "sum")
    )
    .reset_index()
)

# Keep zero-order customers in the experiment.
customer_metrics = assigned[
    ["customer_id", "experiment_group"]
].merge(
    customer_metrics,
    on="customer_id",
    how="left",
    validate="one_to_one"
)

customer_metrics[
    ["night_orders", "night_gmv", "variable_cm"]
] = customer_metrics[
    ["night_orders", "night_gmv", "variable_cm"]
].fillna(0)

customer_metrics["refund_cm_effect"] = (
    customer_metrics["customer_id"]
    .map(refund_by_customer)
    .fillna(0)
)

customer_metrics["variable_cm"] += (
    customer_metrics["refund_cm_effect"]
)

customer_metrics["converted"] = (
    customer_metrics["night_orders"] > 0
).astype(int)

customer_metrics["customer_aov"] = np.where(
    customer_metrics["night_orders"] > 0,
    customer_metrics["night_gmv"] / customer_metrics["night_orders"],
    np.nan
)

customer_metrics.to_csv(
    OUT / "m4_customer_level_metrics.csv",
    index=False
)

# ==========================================
# 8. GROUP-LEVEL EXPERIMENT METRICS
# ==========================================

group_rows = []

for group in ["free_delivery", "control"]:

    data = customer_metrics[
        customer_metrics["experiment_group"] == group
    ]

    users = len(data)
    converters = int(data["converted"].sum())
    total_orders = int(data["night_orders"].sum())
    total_gmv = data["night_gmv"].sum()
    total_cm = data["variable_cm"].sum()

    group_rows.append({
        "experiment_group": group,
        "assigned_users": users,
        "converted_users": converters,
        "conversion_rate_pct": converters / users * 100,
        "night_orders": total_orders,
        "orders_per_assigned_user": total_orders / users,
        "night_gmv": total_gmv,
        "aov": total_gmv / total_orders if total_orders else 0,
        "variable_contribution": total_cm,
        "variable_cm_per_order": (
            total_cm / total_orders if total_orders else 0
        ),
        "variable_cm_per_assigned_user": total_cm / users
    })

group_results = pd.DataFrame(group_rows)

group_results.to_csv(
    OUT / "m4_experiment_group_metrics.csv",
    index=False
)

# ==========================================
# 9. STATISTICAL TESTS
# ==========================================

def normal_p_value(z):
    return math.erfc(abs(z) / math.sqrt(2))


def welch_test(treatment, control):
    treatment = np.asarray(treatment, dtype=float)
    control = np.asarray(control, dtype=float)

    n1 = len(treatment)
    n2 = len(control)

    difference = treatment.mean() - control.mean()

    se = math.sqrt(
        np.var(treatment, ddof=1) / n1
        + np.var(control, ddof=1) / n2
    )

    if se == 0:
        return difference, difference, difference, 0.0, 1.0

    z = difference / se

    lower = difference - 1.96 * se
    upper = difference + 1.96 * se

    return (
        difference,
        lower,
        upper,
        z,
        normal_p_value(z)
    )


treatment = customer_metrics[
    customer_metrics["experiment_group"] == "free_delivery"
]

control = customer_metrics[
    customer_metrics["experiment_group"] == "control"
]

# Conversion rate: two-proportion z-test.
p1 = treatment["converted"].mean()
p2 = control["converted"].mean()

conversion_difference = p1 - p2

pooled = (
    treatment["converted"].sum()
    + control["converted"].sum()
) / (len(treatment) + len(control))

conversion_se = math.sqrt(
    pooled * (1 - pooled)
    * (1 / len(treatment) + 1 / len(control))
)

if conversion_se == 0:
    conversion_z = 0
    conversion_p = 1
else:
    conversion_z = conversion_difference / conversion_se
    conversion_p = normal_p_value(conversion_z)

conversion_ci = (
    conversion_difference - 1.96 * conversion_se,
    conversion_difference + 1.96 * conversion_se
)

# Frequency: all assigned customers included.
frequency_test = welch_test(
    treatment["night_orders"],
    control["night_orders"]
)

# AOV: average customer-level AOV among converting customers.
aov_test = welch_test(
    treatment.loc[
        treatment["night_orders"] > 0, "customer_aov"
    ],
    control.loc[
        control["night_orders"] > 0, "customer_aov"
    ]
)

# Contribution: all assigned customers included.
cm_test = welch_test(
    treatment["variable_cm"],
    control["variable_cm"]
)

statistical_results = pd.DataFrame([
    {
        "metric": "conversion_rate",
        "difference_free_minus_control": conversion_difference,
        "ci_95_lower": conversion_ci[0],
        "ci_95_upper": conversion_ci[1],
        "z_statistic": conversion_z,
        "p_value": conversion_p
    },
    {
        "metric": "orders_per_assigned_user",
        "difference_free_minus_control": frequency_test[0],
        "ci_95_lower": frequency_test[1],
        "ci_95_upper": frequency_test[2],
        "z_statistic": frequency_test[3],
        "p_value": frequency_test[4]
    },
    {
        "metric": "customer_level_aov",
        "difference_free_minus_control": aov_test[0],
        "ci_95_lower": aov_test[1],
        "ci_95_upper": aov_test[2],
        "z_statistic": aov_test[3],
        "p_value": aov_test[4]
    },
    {
        "metric": "variable_cm_per_assigned_user",
        "difference_free_minus_control": cm_test[0],
        "ci_95_lower": cm_test[1],
        "ci_95_upper": cm_test[2],
        "z_statistic": cm_test[3],
        "p_value": cm_test[4]
    }
])

statistical_results["significant_at_5_pct"] = (
    statistical_results["p_value"] < 0.05
)

statistical_results.to_csv(
    OUT / "m4_statistical_tests.csv",
    index=False
)

# ==========================================
# 10. WEEKLY NOVELTY ANALYSIS
# ==========================================

night_orders["week_start"] = (
    night_orders["created_at_ist"]
    .dt.to_period("W-SUN")
    .dt.start_time
)

weekly_users = (
    customer_metrics.groupby("experiment_group")
    ["customer_id"].nunique()
)

weekly_rows = []

for week in sorted(
    night_orders["week_start"].dropna().unique()
):

    week_data = night_orders[
        night_orders["week_start"] == week
    ]

    for group in ["free_delivery", "control"]:

        group_data = week_data[
            week_data["experiment_group"] == group
        ]

        users = int(weekly_users[group])
        orders_count = group_data["order_id"].nunique()
        converters = group_data["customer_id"].nunique()

        weekly_rows.append({
            "week_start": week,
            "experiment_group": group,
            "assigned_users": users,
            "night_orders": orders_count,
            "weekly_orders_per_assigned_user": (
                orders_count / users
            ),
            "weekly_conversion_pct": (
                converters / users * 100
            )
        })

weekly_results = pd.DataFrame(weekly_rows)

weekly_results.to_csv(
    OUT / "m4_weekly_novelty_analysis.csv",
    index=False
)

# ==========================================
# 11. FINAL SUMMARY
# ==========================================

free_frequency = group_results.loc[
    group_results["experiment_group"] == "free_delivery",
    "orders_per_assigned_user"
].iloc[0]

control_frequency = group_results.loc[
    group_results["experiment_group"] == "control",
    "orders_per_assigned_user"
].iloc[0]

frequency_lift = (
    (free_frequency / control_frequency) - 1
) * 100

print("\nRANDOMISATION CHECK")
print(randomisation_results.to_string(index=False))

print("\nCITY DISTRIBUTION (%)")
print(city_balance.round(2).to_string())

print("\nEXPERIMENT GROUP METRICS")
print(group_results.round(4).to_string(index=False))

print("\nFREQUENCY LIFT:", round(frequency_lift, 2), "%")

print("\nSTATISTICAL TESTS")
print(statistical_results.round(5).to_string(index=False))

print("\nWEEKLY NOVELTY ANALYSIS")
print(weekly_results.round(4).to_string(index=False))

print("\nSAVED OUTPUT FILES:")
for filename in [
    "m4_city_randomisation_check.csv",
    "m4_baseline_randomisation_check.csv",
    "m4_customer_level_metrics.csv",
    "m4_experiment_group_metrics.csv",
    "m4_statistical_tests.csv",
    "m4_weekly_novelty_analysis.csv"
]:
    print("processed/" + filename)

print("\nM4 ANALYSIS COMPLETED")
