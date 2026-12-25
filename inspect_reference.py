import pandas as pd
import json

files = [
    "customers.csv",
    "stores.csv",
    "riders.csv",
    "experiment_assignment.csv",
    "cost_rider_by_hour.csv"
]

for file in files:
    data = pd.read_csv(file)

    print("\n" + "=" * 55)
    print("FILE:", file)
    print("Shape:", data.shape)
    print("Columns:", data.columns.tolist())
    print("\nFirst 5 rows:")
    print(data.head().to_string(index=False))

    if "night_enabled" in data.columns:
        print("\nNight-enabled store counts:")
        print(data["night_enabled"].value_counts(dropna=False))

    if "hour" in data.columns:
        print("\nRider cost by hour:")
        print(data.sort_values("hour").to_string(index=False))

print("\n========== COST SHEET ==========")

with open("cost sheet.json", "r") as f:
    cost = json.load(f)

print(json.dumps(cost, indent=4))

print("\n========== DELIVERED ORDER DATE RANGE ==========")

orders = pd.read_csv("processed/delivered_orders.csv")

orders["created_at_ist"] = pd.to_datetime(
    orders["created_at_ist"]
)

print("Earliest:", orders["created_at_ist"].min())
print("Latest:", orders["created_at_ist"].max())

print("\nInspection complete.")