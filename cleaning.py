import pandas as pd
from pathlib import Path

# ==========================================
# 1. LOAD RAW DATA
# ==========================================

OUTPUT = Path("processed")
OUTPUT.mkdir(exist_ok=True)

df = pd.read_csv("orders.csv")

raw_rows = len(df)
exact_duplicates = int(df.duplicated().sum())
duplicate_id_rows = int(df.duplicated("order_id").sum())
duplicate_id_groups = int(df["order_id"].duplicated().sum())

# ==========================================
# 2. STANDARDIZE CITY NAMES
# ==========================================

city_map = {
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

df["city_clean"] = (
    df["city"].str.strip().str.lower().map(city_map)
)

unmapped_cities = df[df["city_clean"].isna()]["city"].unique()

if len(unmapped_cities) > 0:
    raise ValueError(f"Unmapped city names found: {unmapped_cities}")

# ==========================================
# 3. NORMALIZE TIMESTAMPS TO IST
# ==========================================

df["created_at_ist"] = pd.NaT

legacy = df["source_system"].eq("legacy_pos")
app = df["source_system"].eq("app")

# Legacy POS timestamps are UTC
df.loc[legacy, "created_at_ist"] = (
    pd.to_datetime(df.loc[legacy, "created_at"], utc=True)
    .dt.tz_convert("Asia/Kolkata")
    .dt.tz_localize(None)
)

# App timestamps are already local IST
df.loc[app, "created_at_ist"] = (
    pd.to_datetime(df.loc[app, "created_at"])
)

if df["created_at_ist"].isna().any():
    raise ValueError("Some timestamps could not be normalized.")

utc_rows = int(legacy.sum())

# ==========================================
# 4. REMOVE DUPLICATE ORDER IDs
# ==========================================

# Earlier audit confirmed zero business-field
# conflicts after city/time normalization.

df = df.drop_duplicates(
    subset="order_id",
    keep="first"
).copy()

unique_rows = len(df)

# ==========================================
# 5. STANDARDIZE TEST ORDER FLAG
# ==========================================

df["is_test"] = (
    df["is_test"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({"true": True, "false": False})
)

if df["is_test"].isna().any():
    raise ValueError("Invalid is_test values found.")

test_orders = df[df["is_test"]].copy()
non_test = df[~df["is_test"]].copy()

# ==========================================
# 6. SEPARATE DELIVERIES, REFUNDS, CANCELS
# ==========================================

delivered = non_test[
    non_test["status"] == "DELIVERED"
].copy()

refunds = non_test[
    non_test["status"] == "REFUNDED"
].copy()

cancelled = non_test[
    non_test["status"] == "CANCELLED"
].copy()

# ==========================================
# 7. LINK REFUNDS TO ORIGINAL ORDERS
# ==========================================

refunds["original_order_id"] = (
    refunds["order_id"].str.replace(r"-R$", "", regex=True)
)

delivered_lookup = delivered[
    ["order_id", "customer_id", "city_clean", "created_at_ist"]
].rename(columns={
    "order_id": "original_order_id",
    "city_clean": "original_city",
    "created_at_ist": "original_created_at_ist"
})

refunds = refunds.merge(
    delivered_lookup,
    on="original_order_id",
    how="left",
    validate="many_to_one"
)

refunds["is_linked"] = refunds["original_city"].notna()

unlinked_refunds = refunds[~refunds["is_linked"]].copy()

# ==========================================
# 8. SAVE CLEANED DATASETS
# ==========================================

delivered.to_csv(OUTPUT / "delivered_orders.csv", index=False)
refunds.to_csv(OUTPUT / "refunds.csv", index=False)
cancelled.to_csv(OUTPUT / "cancelled_orders.csv", index=False)
test_orders.to_csv(OUTPUT / "test_orders.csv", index=False)
unlinked_refunds.to_csv(OUTPUT / "unlinked_refunds.csv", index=False)

# ==========================================
# 9. DATA QUALITY AUDIT
# ==========================================

audit = pd.DataFrame([
    ["Raw order rows", raw_rows],
    ["Exact duplicate rows (diagnostic)", exact_duplicates],
    ["Duplicate order ID rows removed", duplicate_id_rows],
    ["Duplicate order ID groups", duplicate_id_groups],
    ["Rows after deduplication", unique_rows],
    ["Raw UTC timestamp rows", utc_rows],
    ["Test rows after deduplication", len(test_orders)],
    ["Non-test rows after deduplication", len(non_test)],
    ["Delivered non-test orders", len(delivered)],
    ["Refund rows after deduplication", len(refunds)],
    ["Linked refund rows", int(refunds["is_linked"].sum())],
    ["Unlinked refund rows", len(unlinked_refunds)],
    ["Cancelled non-test rows", len(cancelled)]
], columns=["Metric", "Count"])

audit.to_csv(OUTPUT / "data_quality_audit.csv", index=False)

# ==========================================
# 10. PRINT RESULTS
# ==========================================

print("\n========== CLEANING COMPLETE ==========")
print(audit.to_string(index=False))

print("\nCanonical city counts:")
print(df["city_clean"].value_counts().to_string())

print("\nOutput files saved in:", OUTPUT.resolve())