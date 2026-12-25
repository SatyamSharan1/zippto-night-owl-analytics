import pandas as pd

# Load the raw dataset
df = pd.read_csv("orders.csv")

print("\n========== BASIC COUNTS ==========")
print("Total rows:", len(df))
print("Exact duplicate rows:", df.duplicated().sum())
print("Duplicate order_id rows:", df.duplicated("order_id").sum())
print("Unique order IDs:", df["order_id"].nunique())

print("\n========== CITY SPELLINGS ==========")
print(df["city"].value_counts(dropna=False).to_string())

print("\n========== TEST ORDERS ==========")
print("Test rows:", df["is_test"].sum())
print("\nTest rows by status:")
print(df[df["is_test"] == True]["status"].value_counts())

print("\n========== REFUND RECORDS ==========")
refunds = df[df["status"] == "REFUNDED"]
print("Refund rows:", len(refunds))
print("\nRefund examples:")
print(refunds[[
    "order_id", "customer_id", "city",
    "created_at", "gmv", "discount", "delivery_fee"
]].head(10).to_string(index=False))

print("\n========== DUPLICATE ID INSPECTION ==========")
duplicate_ids = df[df.duplicated("order_id", keep=False)]
print("Rows belonging to duplicate IDs:", len(duplicate_ids))
print("Duplicate ID groups:", duplicate_ids["order_id"].nunique())

if len(duplicate_ids):
    print("\nExample duplicate records:")
    print(
        duplicate_ids.sort_values("order_id")
        .head(12)
        .to_string(index=False)
    )

    print("\nDuplicate groups with conflicting values:")
    compare_cols = [
        col for col in df.columns if col != "order_id"
    ]
    conflicts = (
        duplicate_ids.groupby("order_id")[compare_cols]
        .nunique(dropna=False)
        .gt(1)
        .any(axis=1)
    )
    print("Conflicting groups:", conflicts.sum())

print("\n========== TIMESTAMP INSPECTION ==========")
print("Legacy POS rows:", (df["source_system"] == "legacy_pos").sum())
print("App rows:", (df["source_system"] == "app").sum())

print("\nUTC timestamp examples:")
print(
    df.loc[df["source_system"] == "legacy_pos", "created_at"]
    .head(5).to_string(index=False)
)

print("\nApp timestamp examples:")
print(
    df.loc[df["source_system"] == "app", "created_at"]
    .head(5).to_string(index=False)
)

print("\n========== REFUND LINK CHECK ==========")
refunds = refunds.copy()
refunds["original_order_id"] = refunds["order_id"].str.replace(
    r"-R$", "", regex=True
)

delivered_ids = set(
    df.loc[df["status"] == "DELIVERED", "order_id"]
)

refunds["linked"] = refunds["original_order_id"].isin(delivered_ids)

print("Refunds linked to delivered order IDs:", refunds["linked"].sum())
print("Refunds not linked:", (~refunds["linked"]).sum())

print("\n========== AUDIT COMPLETE ==========")
