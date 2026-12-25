import pandas as pd
import json
from pathlib import Path

# =====================================================
# M3: ZIPPT0 NIGHT OWL - 12 BUSINESS QUESTIONS
# =====================================================

Path("processed").mkdir(exist_ok=True)

LAUNCH_DATE = pd.Timestamp("2026-09-28")

# =====================================================
# 1. LOAD DATA
# =====================================================

all_orders = pd.read_csv(
    "processed/delivered_orders.csv",
    parse_dates=["created_at_ist"]
)

refunds = pd.read_csv("processed/refunds.csv")

raw = pd.read_csv("orders.csv")

customers = pd.read_csv("customers.csv")

assignments = pd.read_csv("experiment_assignment.csv")

rider_costs = pd.read_csv("cost_rider_by_hour.csv")

stores = pd.read_csv("stores.csv")

with open("cost_sheet.json", "r") as file:
    costs = json.load(file)

# =====================================================
# 2. PREPARE DELIVERED ORDERS
# =====================================================

orders = all_orders[
    all_orders["created_at_ist"] >= LAUNCH_DATE
].copy()

orders["hour"] = orders["created_at_ist"].dt.hour

orders["period"] = orders["hour"].apply(
    lambda h: "Night" if 0 <= h < 4 else "Day"
)

# =====================================================
# 3. PREPARE REFUNDS
# =====================================================

linked_refunds = refunds[
    refunds["is_linked"].astype(str).str.lower() == "true"
].copy()

original_order_info = all_orders[
    ["order_id", "city_clean", "created_at_ist"]
].rename(columns={
    "order_id": "original_order_id",
    "city_clean": "original_city_clean",
    "created_at_ist": "original_order_time"
})

linked_refunds = linked_refunds.merge(
    original_order_info,
    on="original_order_id",
    how="inner",
    validate="many_to_one"
)

linked_refunds = linked_refunds[
    linked_refunds["original_order_time"] >= LAUNCH_DATE
].copy()

linked_refunds["hour"] = (
    linked_refunds["original_order_time"].dt.hour
)

linked_refunds["period"] = linked_refunds["hour"].apply(
    lambda h: "Night" if 0 <= h < 4 else "Day"
)

# =====================================================
# 4. ANSWER STORAGE
# =====================================================

answers = []

def add_answer(question, metric, value, unit="", notes=""):
    answers.append({
        "question": question,
        "metric": metric,
        "value": value,
        "unit": unit,
        "notes": notes
    })

# =====================================================
# Q1. CLEANED DELIVERED ORDERS
# =====================================================

add_answer(
    "Q1",
    "Cleaned delivered orders across all 16 weeks",
    len(all_orders),
    "orders"
)

# =====================================================
# Q2. NET GMV BY CITY SINCE LAUNCH
# =====================================================

city_gmv = orders.groupby("city_clean")["gmv"].sum()

city_refunds = linked_refunds.groupby(
    "original_city_clean"
)["gmv"].sum()

city_net_gmv = (
    city_gmv.add(city_refunds, fill_value=0)
    .sort_values(ascending=False)
)

for rank, (city, value) in enumerate(city_net_gmv.items(), 1):
    add_answer(
        "Q2",
        f"{rank}. {city} net GMV",
        round(value, 2),
        "INR",
        "Delivered GMV plus negative linked refund GMV"
    )

# =====================================================
# Q3. NIGHT ORDER SHARE
# =====================================================

night_orders = orders[
    orders["period"] == "Night"
].copy()

day_orders = orders[
    orders["period"] == "Day"
].copy()

night_share = len(night_orders) / len(orders) * 100

add_answer(
    "Q3",
    "Night orders as a percentage of all delivered orders",
    round(night_share, 2),
    "%"
)

# =====================================================
# Q4. AVERAGE ORDER VALUE
# =====================================================

for period, subset in [
    ("Night", night_orders),
    ("Day", day_orders)
]:
    aov = subset["gmv"].sum() / len(subset)

    add_answer(
        "Q4",
        f"{period} average order value",
        round(aov, 2),
        "INR/order",
        "Delivered GMV divided by delivered orders"
    )

# =====================================================
# Q5. ON-TIME DELIVERY RATE
# =====================================================

for period in ["Night", "Day"]:

    subset = orders[
        orders["period"] == period
    ].copy()

    valid = subset.dropna(
        subset=["promised_minutes", "delivered_minutes"]
    )

    on_time = (
        valid["delivered_minutes"]
        <= valid["promised_minutes"]
    ).sum()

    percentage = on_time / len(valid) * 100

    add_answer(
        "Q5",
        f"{period} on-time delivery rate",
        round(percentage, 2),
        "%",
        f"{on_time} on-time deliveries out of {len(valid)} valid deliveries"
    )

# =====================================================
# Q6. CONTRIBUTION MARGIN PER ORDER
# =====================================================

gross_margin = costs["gross_margin_on_goods"]

packaging_cost = costs["packaging_cost_per_order"]

orders = orders.merge(
    rider_costs,
    on="hour",
    how="left",
    validate="many_to_one"
)

if orders["rider_cost_per_order"].isna().any():
    raise ValueError("Some orders have missing rider costs.")

orders["contribution"] = (
    gross_margin * (orders["gmv"] - orders["discount"])
    + orders["delivery_fee"]
    - orders["rider_cost_per_order"]
    - packaging_cost
)

# Apply refund effect to the original order.
# Refund GMV is negative, so it reduces goods margin.

refund_effect = (
    linked_refunds.groupby("original_order_id")["gmv"]
    .sum()
    .mul(gross_margin)
)

orders = orders.merge(
    refund_effect.rename("refund_effect"),
    left_on="order_id",
    right_index=True,
    how="left",
    validate="one_to_one"
)

orders["refund_effect"] = (
    orders["refund_effect"].fillna(0)
)

orders["contribution"] += orders["refund_effect"]

# =====================================================
# 7. FIXED NIGHT STORE COST
# =====================================================

stores["night_enabled"] = (
    stores["night_enabled"].astype(str).str.lower() == "true"
)

night_stores = stores[
    stores["night_enabled"]
].copy()

last_operating_date = (
    orders["created_at_ist"].max().normalize()
)

night_dates = pd.date_range(
    start=LAUNCH_DATE,
    end=last_operating_date,
    freq="D"
)

fixed_cost_per_store = costs[
    "night_store_cost_per_store_per_night_inr"
]

fixed_cost_by_city = (
    night_stores.groupby("city")["store_id"].nunique()
    * len(night_dates)
    * fixed_cost_per_store
)

total_fixed_cost = fixed_cost_by_city.sum()

# =====================================================
# Q6. NIGHT VS DAY CM
# =====================================================

for period in ["Night", "Day"]:

    subset = orders[
        orders["period"] == period
    ]

    contribution_before_fixed = (
        subset["contribution"].sum()
    )

    fixed_cost = (
        total_fixed_cost if period == "Night" else 0
    )

    total_contribution = (
        contribution_before_fixed - fixed_cost
    )

    cm_per_order = (
        total_contribution / len(subset)
    )

    add_answer(
        "Q6",
        f"{period} contribution margin per order",
        round(cm_per_order, 2),
        "INR/order",
        f"Orders: {len(subset)}; fixed store cost: ₹{fixed_cost:,.2f}"
    )

# =====================================================
# Q7. CITY WITH WORST NIGHT CM
# =====================================================

city_night_cm = {}

for city in sorted(orders["city_clean"].unique()):

    subset = orders[
        (orders["city_clean"] == city)
        & (orders["period"] == "Night")
    ]

    fixed_cost = fixed_cost_by_city.get(city, 0)

    if len(subset) == 0:
        continue

    cm = (
        subset["contribution"].sum() - fixed_cost
    ) / len(subset)

    city_night_cm[city] = cm

worst_city = min(
    city_night_cm,
    key=city_night_cm.get
)

add_answer(
    "Q7",
    "City with the most negative night CM per order",
    worst_city,
    "city",
    f"Night CM/order: ₹{city_night_cm[worst_city]:,.2f}"
)

# =====================================================
# Q8. NIGHT CUSTOMER REPEAT RATE
# =====================================================

night_customer_counts = (
    night_orders.groupby("customer_id")["order_id"].count()
)

customers_with_night_orders = len(
    night_customer_counts
)

repeat_customers = (
    night_customer_counts >= 2
).sum()

repeat_rate = (
    repeat_customers / customers_with_night_orders * 100
)

add_answer(
    "Q8",
    "Night customer repeat rate",
    round(repeat_rate, 2),
    "%",
    f"{repeat_customers} repeat customers out of "
    f"{customers_with_night_orders} customers with night orders"
)

# =====================================================
# Q9. REFUNDED GMV RATE
# =====================================================

for period in ["Night", "Day"]:

    period_orders = orders[
        orders["period"] == period
    ]

    period_refunds = linked_refunds[
        linked_refunds["period"] == period
    ]

    total_gmv = period_orders["gmv"].sum()

    refunded_gmv = abs(
        period_refunds["gmv"].sum()
    )

    refund_rate = (
        refunded_gmv / total_gmv * 100
    )

    add_answer(
        "Q9",
        f"{period} refunded GMV rate",
        round(refund_rate, 2),
        "%",
        f"Refunded GMV: ₹{refunded_gmv:,.2f}; "
        f"delivered GMV: ₹{total_gmv:,.2f}"
    )

# =====================================================
# Q10. DUPLICATE ORDER ROWS REMOVED
# =====================================================

duplicate_rows_removed = (
    raw["order_id"].duplicated().sum()
)

add_answer(
    "Q10",
    "Duplicate order rows removed",
    int(duplicate_rows_removed),
    "rows",
    "Duplicate order IDs removed during cleaning"
)

# =====================================================
# Q11. RAW UTC TIMESTAMP ROWS
# =====================================================

utc_rows = (
    raw["source_system"].astype(str).str.lower()
    == "legacy_pos"
).sum()

add_answer(
    "Q11",
    "Raw rows with UTC timestamps",
    int(utc_rows),
    "rows",
    "Legacy POS records stored in UTC"
)

# =====================================================
# Q12. EXPERIMENT NIGHT ORDERS PER ASSIGNED USER
# =====================================================

experiment_orders = night_orders.merge(
    assignments[
        ["customer_id", "experiment_group"]
    ],
    on="customer_id",
    how="inner",
    validate="many_to_one"
)

group_order_counts = (
    experiment_orders.groupby("experiment_group")["order_id"].count()
)

group_user_counts = (
    assignments.groupby("experiment_group")["customer_id"].nunique()
)

frequency = {}

for group in ["free_delivery", "control"]:

    assigned_users = group_user_counts[group]

    night_order_count = group_order_counts.get(group, 0)

    orders_per_user = (
        night_order_count / assigned_users
    )

    frequency[group] = orders_per_user

    add_answer(
        "Q12",
        f"{group} night orders per assigned user",
        round(orders_per_user, 4),
        "orders/user",
        f"{night_order_count} night orders / "
        f"{assigned_users} assigned users"
    )

lift = (
    (frequency["free_delivery"] / frequency["control"]) - 1
) * 100

add_answer(
    "Q12",
    "Free delivery night-order frequency lift",
    round(lift, 2),
    "%",
    "Relative change in night orders per assigned user"
)

# =====================================================
# 8. SAVE ANSWERS
# =====================================================

result = pd.DataFrame(answers)

output_path = "processed/m3_business_answers.csv"

result.to_csv(
    output_path,
    index=False
)

# =====================================================
# 9. PRINT RESULTS
# =====================================================

print("\n==========================================")
print("       M3 BUSINESS QUESTIONS")
print("==========================================")

for _, row in result.iterrows():

    print(
        f"\n{row['question']} | {row['metric']}"
    )

    print(
        f"Answer: {row['value']} {row['unit']}"
    )

    if row["notes"]:
        print("Notes:", row["notes"])

print("\n==========================================")
print("       AUDIT SUMMARY")
print("==========================================")

print("All 16-week delivered orders:", len(all_orders))

print("Delivered orders since launch:", len(orders))

print("Night orders:", len(night_orders))

print("Day orders:", len(day_orders))

print("Linked refund rows since launch:", len(linked_refunds))

print("Night-enabled stores:", len(night_stores))

print("Eligible night dates:", len(night_dates))

print("Total store-nights:", len(night_stores) * len(night_dates))

print("Total fixed night-store cost: ₹", f"{total_fixed_cost:,.2f}")

print("\nSaved successfully:", output_path)