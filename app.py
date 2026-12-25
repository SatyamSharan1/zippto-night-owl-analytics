from pathlib import Path
import json

import pandas as pd
import streamlit as st


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Zippto | Night Owl Analytics",
    page_icon="🌙",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "processed"

LAUNCH_DATE = pd.Timestamp("2026-09-28")
GROSS_MARGIN = 0.22
PACKAGING_COST = 7.0


# ============================================================
# 2. CITY STANDARDISATION
# ============================================================

def standardise_city(value):

    if pd.isna(value):
        return None

    city = str(value).strip().lower()

    city_mapping = {
        "mumbai": "Mumbai",
        "bombay": "Mumbai",
        "bengaluru": "Bengaluru",
        "bangalore": "Bengaluru",
        "blr": "Bengaluru",
        "gurugram": "Gurugram",
        "gurgaon": "Gurugram",
        "hyderabad": "Hyderabad",
        "hyd": "Hyderabad"
    }

    return city_mapping.get(city, city.title())


# ============================================================
# 3. LOAD DATA
# ============================================================

@st.cache_data
def load_data():

    orders = pd.read_csv(
        PROCESSED_DIR / "delivered_orders.csv"
    )

    refunds = pd.read_csv(
        PROCESSED_DIR / "refunds.csv"
    )

    assignments = pd.read_csv(
        BASE_DIR / "experiment_assignment.csv"
    )

    customers = pd.read_csv(
        BASE_DIR / "customers.csv"
    )

    stores = pd.read_csv(
        BASE_DIR / "stores.csv"
    )

    rider_costs = pd.read_csv(
        BASE_DIR / "cost_rider_by_hour.csv"
    )

    with open(BASE_DIR / "cost_sheet.json", "r") as file:
        cost_sheet = json.load(file)

    return (
        orders,
        refunds,
        assignments,
        customers,
        stores,
        rider_costs,
        cost_sheet
    )


# ============================================================
# 4. PREPARE DATA
# ============================================================

@st.cache_data
def prepare_data():

    (
        orders,
        refunds,
        assignments,
        customers,
        stores,
        rider_costs,
        cost_sheet
    ) = load_data()

    # Standardise order dates.

    orders["created_at_ist"] = pd.to_datetime(
        orders["created_at_ist"],
        errors="coerce"
    )

    orders["hour"] = orders["created_at_ist"].dt.hour

    orders["order_date"] = orders["created_at_ist"].dt.date

    orders["hour_band"] = orders["hour"].apply(
        lambda h: "Night" if 0 <= h < 4 else "Day"
    )

    orders["week_start"] = (
        orders["created_at_ist"]
        .dt.to_period("W-SUN")
        .dt.start_time
    )

    orders["week_label"] = orders["week_start"].dt.strftime(
        "%d %b %Y"
    )

    # Keep orders from experiment launch onwards.

    orders = orders[
        orders["created_at_ist"] >= LAUNCH_DATE
    ].copy()

    # Standardise cities.

    orders["city_clean"] = orders["city_clean"].apply(
        standardise_city
    )

    customers["city_clean"] = customers["city"].apply(
        standardise_city
    )

    stores["city_clean"] = stores["city"].apply(
        standardise_city
    )

    # Attach experiment assignment.

    orders = orders.merge(
        assignments[["customer_id", "experiment_group"]],
        on="customer_id",
        how="left",
        validate="many_to_one"
    )

    orders["experiment_group"] = (
        orders["experiment_group"].fillna("Unassigned")
    )

    # Prepare store information.

    stores["night_enabled"] = (
        stores["night_enabled"]
        .astype(str)
        .str.lower()
        .isin(["true", "1", "yes"])
    )

    # Prepare rider cost.

    rider_costs = rider_costs.rename(
        columns={"rider_cost_per_order": "rider_cost"}
    )

    orders = orders.merge(
        rider_costs,
        on="hour",
        how="left",
        validate="many_to_one"
    )

    if orders["rider_cost"].isna().any():
        raise ValueError("Some orders have missing rider costs.")

    # Attribute refunds to original delivered orders.

    refunds["gmv"] = pd.to_numeric(
        refunds["gmv"],
        errors="coerce"
    ).fillna(0)

    linked_refunds = refunds[
        refunds["is_linked"].astype(str).str.lower().isin(
            ["true", "1"]
        )
    ]

    refund_summary = (
        linked_refunds
        .groupby("original_order_id", as_index=False)["gmv"]
        .sum()
        .rename(columns={
            "original_order_id": "order_id",
            "gmv": "refund_gmv"
        })
    )

    orders = orders.merge(
        refund_summary,
        on="order_id",
        how="left",
        validate="one_to_one"
    )

    orders["refund_gmv"] = orders["refund_gmv"].fillna(0)

    # Calculate variable contribution.

    orders["net_revenue_before_refunds"] = (
        GROSS_MARGIN * (orders["gmv"] - orders["discount"])
        + orders["delivery_fee"]
    )

    orders["refund_impact"] = (
        GROSS_MARGIN * orders["refund_gmv"]
    )

    orders["variable_contribution"] = (
        orders["net_revenue_before_refunds"]
        + orders["refund_impact"]
        - orders["rider_cost"]
        - PACKAGING_COST
    )

    # Calculate on-time delivery.
    # Missing delivery-time records are excluded from the denominator.

    valid_times = (
        orders["delivered_minutes"].notna()
        & orders["promised_minutes"].notna()
    )

    orders["on_time"] = pd.Series(
        pd.NA,
        index=orders.index,
        dtype="boolean"
    )

    orders.loc[valid_times, "on_time"] = (
        orders.loc[valid_times, "delivered_minutes"]
        <= orders.loc[valid_times, "promised_minutes"]
    )

    return orders, customers, stores, assignments, cost_sheet


# ============================================================
# 5. LOAD PREPARED DATA
# ============================================================

try:

    (
        orders,
        customers,
        stores,
        assignments,
        cost_sheet
    ) = prepare_data()

except Exception as error:

    st.error(f"Data loading failed: {error}")
    st.stop()


# ============================================================
# 6. DASHBOARD HEADER
# ============================================================

st.title("🌙 Zippto | Night Owl Analytics")

st.caption(
    "Business performance, unit economics and experiment analysis "
    "| Launch period: 28 September 2026 onwards"
)

st.divider()


# ============================================================
# 7. SIDEBAR FILTERS
# ============================================================

st.sidebar.title("Dashboard Filters")

cities = sorted(
    orders["city_clean"].dropna().unique()
)

selected_cities = st.sidebar.multiselect(
    "Select City",
    options=cities,
    default=cities
)

selected_hour_band = st.sidebar.selectbox(
    "Select Hour Band",
    options=["All", "Night", "Day"]
)

weeks = sorted(
    orders["week_start"].dropna().unique()
)

week_options = {
    pd.Timestamp(week).strftime("%d %b %Y"): pd.Timestamp(week)
    for week in weeks
}

selected_week_labels = st.sidebar.multiselect(
    "Select Week",
    options=list(week_options.keys()),
    default=list(week_options.keys())
)

experiment_options = sorted(
    orders["experiment_group"].dropna().unique()
)

selected_experiment = st.sidebar.selectbox(
    "Experiment Group",
    options=["All"] + experiment_options
)


# ============================================================
# 8. APPLY DASHBOARD FILTERS
# ============================================================

selected_week_starts = [
    week_options[label]
    for label in selected_week_labels
]

filtered = orders[
    orders["city_clean"].isin(selected_cities)
].copy()

if selected_hour_band != "All":

    filtered = filtered[
        filtered["hour_band"] == selected_hour_band
    ]

filtered = filtered[
    filtered["week_start"].isin(selected_week_starts)
]

if selected_experiment != "All":

    filtered = filtered[
        filtered["experiment_group"] == selected_experiment
    ]

if filtered.empty:

    st.warning("No orders match the selected filters.")
    st.stop()


# ============================================================
# 9. CALCULATE FIXED NIGHT STORE COST
# ============================================================

night_store_cost = float(
    cost_sheet["night_store_cost_per_store_per_night_inr"]
)

selected_store_count = stores[
    stores["city_clean"].isin(selected_cities)
    & stores["night_enabled"]
]["store_id"].nunique()

selected_night_dates = set()

for week_start in selected_week_starts:

    for day_offset in range(7):

        current_date = (
            week_start + pd.Timedelta(days=day_offset)
        ).date()

        if current_date >= LAUNCH_DATE.date():

            selected_night_dates.add(current_date)

# Night-store fixed costs must NOT be deducted from
# a Day-only selection.

if selected_hour_band == "Day":

    fixed_night_cost = 0

else:

    fixed_night_cost = (
        selected_store_count
        * len(selected_night_dates)
        * night_store_cost
    )


# ============================================================
# 10. KPI CALCULATIONS
# ============================================================

total_orders = len(filtered)

total_gmv = filtered["gmv"].sum()

total_refunds = abs(filtered["refund_gmv"].sum())

total_variable_contribution = (
    filtered["variable_contribution"].sum()
)

average_order_value = (
    total_gmv / total_orders
)

variable_cm_per_order = (
    total_variable_contribution / total_orders
)

night_order_count = (
    filtered["hour_band"] == "Night"
).sum()

day_order_count = (
    filtered["hour_band"] == "Day"
).sum()

all_experiment_groups = (
    selected_experiment == "All"
)

if all_experiment_groups:

    full_contribution = (
        total_variable_contribution - fixed_night_cost
    )

    full_cm_per_order = (
        full_contribution / total_orders
    )

else:

    full_contribution = None
    full_cm_per_order = None


# ============================================================
# 11. DISPLAY KPI CARDS
# ============================================================

st.subheader("Business Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Delivered Orders",
    f"{total_orders:,}"
)

col2.metric(
    "Gross Merchandise Value",
    f"₹{total_gmv:,.0f}"
)

col3.metric(
    "Average Order Value",
    f"₹{average_order_value:,.2f}"
)

col4.metric(
    "Refunded GMV",
    f"₹{total_refunds:,.0f}"
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Night Orders",
    f"{night_order_count:,}"
)

col2.metric(
    "Day Orders",
    f"{day_order_count:,}"
)

col3.metric(
    "Variable CM / Order",
    f"₹{variable_cm_per_order:,.2f}"
)

if full_cm_per_order is not None:

    col4.metric(
        "Full CM / Order",
        f"₹{full_cm_per_order:,.2f}"
    )

else:

    col4.metric(
        "Full CM / Order",
        "Not allocated"
    )

if all_experiment_groups:

    st.caption(
        f"Selected-period fixed night-store cost: "
        f"₹{fixed_night_cost:,.2f}. "
        "Includes zero-order store-nights."
    )

else:

    st.info(
        "Shared night-store costs are not allocated "
        "to individual experiment groups."
    )

st.divider()


# ============================================================
# 12. NIGHT VS DAY PERFORMANCE
# ============================================================

st.subheader("Night vs Day Performance")

period_summary = (
    filtered.groupby("hour_band")
    .agg(
        orders=("order_id", "count"),
        gmv=("gmv", "sum"),
        variable_contribution=("variable_contribution", "sum"),
        refund_gmv=("refund_gmv", "sum"),
        on_time_orders=("on_time", "sum"),
        valid_delivery_orders=("on_time", "count")
    )
    .reset_index()
)

period_summary["aov"] = (
    period_summary["gmv"] / period_summary["orders"]
)

period_summary["variable_cm_per_order"] = (
    period_summary["variable_contribution"]
    / period_summary["orders"]
)

period_summary["on_time_percentage"] = (
    period_summary["on_time_orders"]
    / period_summary["valid_delivery_orders"]
    * 100
)

left, right = st.columns(2)

with left:

    st.markdown("**Orders by Hour Band**")

    st.bar_chart(
        period_summary.set_index("hour_band")["orders"]
    )

with right:

    st.markdown("**Variable Contribution per Order**")

    st.bar_chart(
        period_summary.set_index("hour_band")[
            "variable_cm_per_order"
        ]
    )

st.dataframe(
    period_summary,
    width="stretch",
    hide_index=True
)

st.divider()


# ============================================================
# 13. CITY PERFORMANCE
# ============================================================

st.subheader("City-Level Performance")

city_summary = (
    filtered.groupby("city_clean")
    .agg(
        orders=("order_id", "count"),
        gmv=("gmv", "sum"),
        refunds=("refund_gmv", "sum"),
        variable_contribution=("variable_contribution", "sum")
    )
    .reset_index()
)

city_summary["aov"] = (
    city_summary["gmv"] / city_summary["orders"]
)

city_summary["variable_cm_per_order"] = (
    city_summary["variable_contribution"]
    / city_summary["orders"]
)

city_left, city_right = st.columns(2)

with city_left:

    st.markdown("**Delivered Orders by City**")

    st.bar_chart(
        city_summary.set_index("city_clean")["orders"]
    )

with city_right:

    st.markdown("**Variable CM per Order by City**")

    st.bar_chart(
        city_summary.set_index("city_clean")[
            "variable_cm_per_order"
        ]
    )

st.dataframe(
    city_summary,
    width="stretch",
    hide_index=True
)

st.divider()


# ============================================================
# 14. WEEKLY TRENDS
# ============================================================

st.subheader("Weekly Trends")

weekly_summary = (
    filtered.groupby("week_start")
    .agg(
        orders=("order_id", "count"),
        gmv=("gmv", "sum"),
        variable_contribution=("variable_contribution", "sum")
    )
    .sort_index()
)

weekly_summary.index = (
    weekly_summary.index.strftime("%d %b")
)

trend_left, trend_right = st.columns(2)

with trend_left:

    st.markdown("**Weekly Orders**")

    st.line_chart(
        weekly_summary[["orders"]]
    )

with trend_right:

    st.markdown("**Weekly GMV**")

    st.line_chart(
        weekly_summary[["gmv"]]
    )

st.divider()


# ============================================================
# 15. FREE DELIVERY EXPERIMENT
# ============================================================

st.subheader("Free Delivery Experiment")

st.caption(
    "This section always compares both experiment groups. "
    "It respects the selected city and week filters, "
    "but intentionally ignores the hour-band and "
    "experiment-group filters because the experiment "
    "analysis is specifically for night orders."
)

# Start with night orders only.

experiment_data = orders[
    orders["hour_band"] == "Night"
].copy()

# Apply selected city filter.

experiment_data = experiment_data[
    experiment_data["city_clean"].isin(selected_cities)
]

# Apply selected week filter.

experiment_data = experiment_data[
    experiment_data["week_start"].isin(selected_week_starts)
]

# Build the correct assigned-customer population.
# Customer city is used to restrict the denominator.

experiment_cohort = assignments.merge(
    customers[["customer_id", "city_clean"]],
    on="customer_id",
    how="left",
    validate="one_to_one"
)

experiment_cohort = experiment_cohort[
    experiment_cohort["city_clean"].isin(selected_cities)
].copy()

# Denominator: all assigned users in the selected cities,
# including users who placed zero night orders.

group_denominators = (
    experiment_cohort
    .groupby("experiment_group")["customer_id"]
    .nunique()
    .rename("assigned_users")
    .reset_index()
)

# Calculate observed night-order metrics.

if not experiment_data.empty:

    observed_metrics = (
        experiment_data
        .groupby("experiment_group")
        .agg(
            night_orders=("order_id", "count"),
            customers=("customer_id", "nunique"),
            night_gmv=("gmv", "sum"),
            variable_contribution=("variable_contribution", "sum")
        )
        .reset_index()
    )

else:

    observed_metrics = pd.DataFrame(
        columns=[
            "experiment_group",
            "night_orders",
            "customers",
            "night_gmv",
            "variable_contribution"
        ]
    )

# Start from all assigned groups so that a group with zero
# orders is not accidentally omitted.

group_summary = group_denominators.merge(
    observed_metrics,
    on="experiment_group",
    how="left"
)

for column in [
    "night_orders",
    "customers",
    "night_gmv",
    "variable_contribution"
]:

    group_summary[column] = (
        group_summary[column].fillna(0)
    )

# Calculate experiment metrics.

group_summary["orders_per_assigned_user"] = (
    group_summary["night_orders"]
    / group_summary["assigned_users"]
)

group_summary["aov"] = (
    group_summary["night_gmv"]
    / group_summary["night_orders"].replace(0, pd.NA)
)

group_summary["variable_cm_per_order"] = (
    group_summary["variable_contribution"]
    / group_summary["night_orders"].replace(0, pd.NA)
)

group_summary["variable_cm_per_assigned_user"] = (
    group_summary["variable_contribution"]
    / group_summary["assigned_users"]
)

group_summary = group_summary.sort_values(
    "experiment_group"
)

if not group_summary.empty:

    st.dataframe(
        group_summary,
        width="stretch",
        hide_index=True
    )

    experiment_left, experiment_right = st.columns(2)

    with experiment_left:

        st.markdown("**Night Orders per Assigned User**")

        st.bar_chart(
            group_summary.set_index("experiment_group")[
                "orders_per_assigned_user"
            ]
        )

    with experiment_right:

        st.markdown("**Variable CM per Assigned User**")

        st.bar_chart(
            group_summary.set_index("experiment_group")[
                "variable_cm_per_assigned_user"
            ]
        )

else:

    st.info(
        "No assigned customers found for the selected cities."
    )

st.divider()


# ============================================================
# 16. ORDER-LEVEL DRILL-DOWN
# ============================================================

st.subheader("Order-Level Drill-Down")

search_order = st.text_input(
    "Search by Order ID or Customer ID",
    placeholder="Enter an order ID or customer ID"
)

drill_data = filtered.copy()

if search_order.strip():

    search_value = search_order.strip()

    drill_data = drill_data[
        drill_data["order_id"].astype(str).str.contains(
            search_value,
            case=False,
            na=False
        )
        |
        drill_data["customer_id"].astype(str).str.contains(
            search_value,
            case=False,
            na=False
        )
    ]

display_columns = [
    "order_id",
    "customer_id",
    "city_clean",
    "created_at_ist",
    "hour_band",
    "experiment_group",
    "gmv",
    "discount",
    "delivery_fee",
    "refund_gmv",
    "rider_cost",
    "variable_contribution"
]

display_columns = [
    column for column in display_columns
    if column in drill_data.columns
]

st.write(
    f"Showing {len(drill_data):,} matching orders"
)

st.dataframe(
    drill_data[display_columns].head(500),
    width="stretch",
    hide_index=True
)

csv_data = drill_data[display_columns].to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download Filtered Orders CSV",
    data=csv_data,
    file_name="zippto_filtered_orders.csv",
    mime="text/csv"
)


# ============================================================
# 17. FOOTER
# ============================================================

st.divider()

st.caption(
    "Zippto Night Owl Analytics | Data Analyst Project | "
    "All monetary values are in INR. "
    "Contribution metrics use the supplied cost-sheet assumptions."
)