import pandas as pd

df = pd.read_csv("orders.csv")

# Normalize city names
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

# Normalize timestamps to IST
df["created_at_clean"] = pd.NaT

legacy = df["source_system"] == "legacy_pos"
app = df["source_system"] == "app"

df.loc[legacy, "created_at_clean"] = (
    pd.to_datetime(df.loc[legacy, "created_at"], utc=True)
    .dt.tz_convert("Asia/Kolkata")
    .dt.tz_localize(None)
)

df.loc[app, "created_at_clean"] = (
    pd.to_datetime(df.loc[app, "created_at"])
)

# Compare actual order attributes, not source-system metadata
business_columns = [
    "customer_id",
    "store_id",
    "rider_id",
    "status",
    "gmv",
    "discount",
    "delivery_fee",
    "promo_code",
    "promised_minutes",
    "delivered_minutes",
    "is_test",
    "city_clean",
    "created_at_clean"
]

duplicates = df[df.duplicated("order_id", keep=False)].copy()

conflicts = (
    duplicates.groupby("order_id")[business_columns]
    .nunique(dropna=False)
    .gt(1)
    .any(axis=1)
)

print("Duplicate order ID groups:", len(conflicts))
print("Groups with genuine business-field conflicts:", conflicts.sum())
print("Groups without business-field conflicts:", (~conflicts).sum())

print("\nDuplicate group sizes:")
print(duplicates.groupby("order_id").size().value_counts().sort_index())

if conflicts.sum() > 0:
    conflicting_ids = conflicts[conflicts].index
    print("\nExamples of conflicting records:")
    print(
        duplicates[duplicates["order_id"].isin(conflicting_ids)]
        .sort_values("order_id")
        .head(20)[["order_id"] + business_columns]
        .to_string(index=False)
    )

print("\nAudit finished.")