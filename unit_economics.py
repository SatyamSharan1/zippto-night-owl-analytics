import pandas as pd
import json

# 1. Load cleaned data and cost assumptions
orders = pd.read_csv(
    "processed/delivered_orders.csv",
    parse_dates=["created_at_ist"]
)

refunds = pd.read_csv(
    "processed/refunds.csv",
    parse_dates=["original_created_at_ist"]
)

stores = pd.read_csv("stores.csv")
rider_costs = pd.read_csv("cost_rider_by_hour.csv")

with open("cost_sheet.json", "r") as file:
    costs = json.load(file)

# 2. Project launch date
launch_date = pd.Timestamp("2026-09-28")

orders = orders[orders["created_at_ist"] >= launch_date].copy()

# 3. Classify night and day orders
orders["hour"] = orders["created_at_ist"].dt.hour
orders["period"] = orders["hour"].apply(
    lambda h: "Night" if 0 <= h < 4 else "Day"
)

# 4. Calculate revenue from delivered orders
gross_margin = costs["gross_margin_on_goods"]
packaging_cost = costs["packaging_cost_per_order"]

orders["net_revenue"] = (
    gross_margin * (orders["gmv"] - orders["discount"])
    + orders["delivery_fee"]
)

# 5. Calculate rider cost using the order hour
orders = orders.merge(
    rider_costs,
    left_on="hour",
    right_on="hour",
    how="left"
)

orders["contribution_before_store_cost"] = (
    orders["net_revenue"]
    - orders["rider_cost_per_order"]
    - packaging_cost
)

# 6. Attribute refunds to their original delivered orders
linked_refunds = refunds[
    (refunds["is_linked"] == True)
    & (refunds["original_created_at_ist"] >= launch_date)
].copy()

refund_effect = (
    linked_refunds.groupby("original_order_id")["gmv"]
    .sum()
    .mul(gross_margin)
    .rename("refund_margin_effect")
)

orders = orders.merge(
    refund_effect,
    left_on="order_id",
    right_index=True,
    how="left"
)

orders["refund_margin_effect"] = (
    orders["refund_margin_effect"].fillna(0)
)

orders["contribution_before_store_cost"] += (
    orders["refund_margin_effect"]
)

# 7. Calculate eligible night-store fixed costs
stores["night_enabled"] = (
    stores["night_enabled"].astype(str).str.lower() == "true"
)

night_stores = stores[stores["night_enabled"] == True]

last_operating_date = orders["created_at_ist"].max().normalize()
night_dates = pd.date_range(
    start=launch_date,
    end=last_operating_date,
    freq="D"
)

night_cost_per_store = costs[
    "night_store_cost_per_store_per_night_inr"
]

fixed_cost_by_city = (
    night_stores.groupby("city")["store_id"].count()
    * len(night_dates)
    * night_cost_per_store
)

# 8. Calculate night and day contribution margin
print("\n========== UNIT ECONOMICS ==========")

for period in ["Night", "Day"]:
    subset = orders[orders["period"] == period]

    order_count = len(subset)
    contribution = subset[
        "contribution_before_store_cost"
    ].sum()

    if period == "Night":
        fixed_cost = fixed_cost_by_city.sum()
    else:
        fixed_cost = 0

    total_contribution = contribution - fixed_cost
    cm_per_order = total_contribution / order_count

    print(f"\n{period} orders: {order_count:,}")
    print(f"Contribution before store cost: ₹{contribution:,.2f}")
    print(f"Fixed store cost: ₹{fixed_cost:,.2f}")
    print(f"Total contribution: ₹{total_contribution:,.2f}")
    print(f"Contribution margin/order: ₹{cm_per_order:,.2f}")

# 9. Calculate contribution margin by city
print("\n========== CITY-WISE CONTRIBUTION MARGIN ==========")

for city in sorted(orders["city_clean"].unique()):
    print(f"\n{city}")

    city_orders = orders[orders["city_clean"] == city]

    for period in ["Night", "Day"]:
        subset = city_orders[city_orders["period"] == period]

        count = len(subset)
        contribution = subset[
            "contribution_before_store_cost"
        ].sum()

        fixed_cost = (
            fixed_cost_by_city.get(city, 0)
            if period == "Night"
            else 0
        )

        if count == 0:
            print(f"{period}: No orders")
            continue

        cm = (contribution - fixed_cost) / count

        print(
            f"{period}: {count:,} orders | "
            f"Fixed cost: ₹{fixed_cost:,.2f} | "
            f"CM/order: ₹{cm:,.2f}"
        )

# 10. Print audit information
print("\n========== AUDIT ==========")
print("Launch date:", launch_date.date())
print("Last operating date:", last_operating_date.date())
print("Number of night dates:", len(night_dates))
print("Night-enabled stores:", len(night_stores))
print("Total store-nights:", len(night_stores) * len(night_dates))
print(
    "Total fixed night-store cost: ₹",
    f"{fixed_cost_by_city.sum():,.2f}"
)
print(
    "Linked refund rows used:",
    len(linked_refunds)
)
print(
    "Refunds outside the launch period:",
    len(refunds) - len(linked_refunds)
)
