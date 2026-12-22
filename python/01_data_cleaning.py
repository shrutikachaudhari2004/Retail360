
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# RETAIL360 - SALES PERFORMANCE ANALYTICS
# DAY 1: DATA CLEANING AND KPI ANALYSIS
# ==========================================

# 1. Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_FILE = BASE_DIR / "data" / "raw" / "superstore.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("\n====================================")
print("       RETAIL360 PROJECT")
print("====================================")

# 2. Check dataset
if not RAW_FILE.exists():
    print("\nERROR: Dataset not found!")
    print("Please place superstore.csv inside data/raw folder.")
    raise SystemExit

# 3. Load dataset
print("\nSTEP 1: Loading Dataset...")

df = pd.read_csv(RAW_FILE, encoding="latin1")

print("Dataset loaded successfully!")
print("Original Rows and Columns:", df.shape)

# 4. Clean column names
df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_", regex=False)
)

print("\nSTEP 2: Column Names")
print(df.columns.tolist())

# 5. Check required columns
required_columns = [
    "order_id",
    "order_date",
    "ship_date",
    "product_name",
    "sales",
    "profit",
    "quantity",
    "discount"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    print("\nMissing required columns:", missing_columns)
    raise SystemExit

# 6. Remove duplicate records
print("\nSTEP 3: Removing Duplicates")

before_duplicates = len(df)

df = df.drop_duplicates()

after_duplicates = len(df)

print("Duplicate Rows Removed:", before_duplicates - after_duplicates)

# 7. Convert date columns
print("\nSTEP 4: Converting Date Columns")

df["order_date"] = pd.to_datetime(
    df["order_date"], errors="coerce"
)

df["ship_date"] = pd.to_datetime(
    df["ship_date"], errors="coerce"
)

# 8. Convert numeric columns
numeric_columns = [
    "sales",
    "profit",
    "quantity",
    "discount"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 9. Handle missing values
print("\nSTEP 5: Checking Missing Values")

print(df.isnull().sum())

critical_columns = [
    "order_id",
    "order_date",
    "product_name",
    "sales",
    "profit",
    "quantity"
]

before_missing = len(df)

df = df.dropna(subset=critical_columns).copy()

print("Rows Removed Due to Missing Critical Values:",
      before_missing - len(df))

# Fill missing discount with zero
df["discount"] = df["discount"].fillna(0)

# 10. Identify invalid records
print("\nSTEP 6: Checking Invalid Records")

invalid_condition = (
    (df["sales"] < 0) |
    (df["quantity"] <= 0) |
    (df["discount"] < 0) |
    (df["discount"] > 1)
)

invalid_records = df[invalid_condition].copy()

invalid_records.to_csv(
    REPORT_DIR / "invalid_records.csv",
    index=False
)

print("Invalid Records Found:", len(invalid_records))

# Remove invalid records
df = df[~invalid_condition].copy()

# Negative profit is valid and is not removed.

# 11. Create new columns
print("\nSTEP 7: Creating New Columns")

df["order_year"] = df["order_date"].dt.year

df["order_month"] = df["order_date"].dt.month

df["month_name"] = df["order_date"].dt.month_name()

df["year_month"] = df["order_date"].dt.to_period("M").astype(str)

df["shipping_days"] = (
    df["ship_date"] - df["order_date"]
).dt.days

df["profit_margin"] = np.where(
    df["sales"] != 0,
    (df["profit"] / df["sales"]) * 100,
    0
)

df["sales_per_unit"] = np.where(
    df["quantity"] != 0,
    df["sales"] / df["quantity"],
    0
)

df["profit_status"] = np.where(
    df["profit"] >= 0,
    "Profitable",
    "Loss"
)

# 12. KPI Analysis
print("\n====================================")
print("          SALES KPI REPORT")
print("====================================")

total_sales = df["sales"].sum()

total_profit = df["profit"].sum()

total_orders = df["order_id"].nunique()

total_quantity = df["quantity"].sum()

average_order_value = total_sales / total_orders if total_orders else 0

overall_profit_margin = (
    total_profit / total_sales * 100
    if total_sales != 0 else 0
)

print(f"Total Sales: ${total_sales:,.2f}")
print(f"Total Profit: ${total_profit:,.2f}")
print(f"Total Orders: {total_orders:,}")
print(f"Total Quantity: {total_quantity:,}")
print(f"Average Order Value: ${average_order_value:,.2f}")
print(f"Profit Margin: {overall_profit_margin:.2f}%")

# 13. Category-wise Sales Analysis
print("\nSTEP 8: Category Analysis")

if "category" in df.columns:

    category_sales = (
        df.groupby("category")["sales"]
        .sum()
        .sort_values(ascending=False)
    )

    print(category_sales)

    plt.figure(figsize=(9, 5))

    category_sales.plot(kind="bar")

    plt.title("Category-wise Sales")

    plt.xlabel("Category")

    plt.ylabel("Total Sales")

    plt.xticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "category_sales.png",
        dpi=300
    )

    plt.close()

# 14. Monthly Sales Trend
print("\nSTEP 9: Monthly Sales Analysis")

monthly_sales = (
    df.groupby("year_month")["sales"]
    .sum()
    .sort_index()
)

plt.figure(figsize=(12, 5))

monthly_sales.plot(kind="line", marker="o")

plt.title("Monthly Sales Trend")

plt.xlabel("Year-Month")

plt.ylabel("Total Sales")

plt.xticks(rotation=45)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "monthly_sales_trend.png",
    dpi=300
)

plt.close()

# 15. Profit Analysis
if "category" in df.columns:

    category_profit = (
        df.groupby("category")["profit"]
        .sum()
        .sort_values(ascending=False)
    )

    print("\nCategory-wise Profit:")
    print(category_profit)

# 16. Export Cleaned Dataset
print("\nSTEP 10: Exporting Cleaned Dataset")

csv_path = PROCESSED_DIR / "retail_sales_cleaned.csv"

excel_path = PROCESSED_DIR / "retail_sales_cleaned.xlsx"

df.to_csv(csv_path, index=False)

df.to_excel(excel_path, index=False)

# 17. Save KPI Report
report_path = REPORT_DIR / "day1_kpi_report.txt"

with open(report_path, "w", encoding="utf-8") as file:

    file.write("RETAIL360 - DAY 1 KPI REPORT\n")

    file.write("============================\n\n")

    file.write(f"Total Sales: {total_sales:.2f}\n")

    file.write(f"Total Profit: {total_profit:.2f}\n")

    file.write(f"Total Orders: {total_orders}\n")

    file.write(f"Total Quantity: {total_quantity}\n")

    file.write(f"Average Order Value: {average_order_value:.2f}\n")

    file.write(f"Profit Margin: {overall_profit_margin:.2f}%\n")

    file.write(f"Cleaned Rows: {len(df)}\n")

# 18. Final Output
print("\n====================================")
print("       DAY 1 COMPLETED!")
print("====================================")

print("Final Dataset Shape:", df.shape)

print("Cleaned CSV:", csv_path)

print("Cleaned Excel:", excel_path)

print("KPI Report:", report_path)

print("\nAll tasks completed successfully!")
