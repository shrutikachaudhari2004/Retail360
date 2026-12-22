02_eda_anlysis.py

# ==========================================================
# RETAIL360 PROJECT
# DAY 2: EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("\n========================================")
print("       RETAIL360 - DAY 2 EDA")
print("========================================")

# 1. PROJECT PATHS
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FILE = os.path.join(
    BASE_DIR, "data", "processed", "retail_sales_cleaned.csv"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "reports", "day2")
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")
ANALYSIS_DIR = os.path.join(OUTPUT_DIR, "analysis")

os.makedirs(FIGURE_DIR, exist_ok=True)
os.makedirs(ANALYSIS_DIR, exist_ok=True)

# 2. LOAD DATASET
print("\nSTEP 1: Loading Cleaned Dataset...")

if not os.path.exists(INPUT_FILE):
    print("ERROR: Cleaned dataset not found!")
    print("Run Day 1 script first.")
    raise SystemExit(1)

df = pd.read_csv(INPUT_FILE)

df["order_date"] = pd.to_datetime(df["order_date"])
df["ship_date"] = pd.to_datetime(df["ship_date"])

print("Dataset loaded successfully!")
print("Rows and Columns:", df.shape)

# 3. BASIC EXPLORATORY ANALYSIS
print("\nSTEP 2: Basic Dataset Information")

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nUnique Categories:")
print(df["category"].unique())

print("\nUnique Regions:")
print(df["region"].unique())

# 4. CREATE MONTH AND YEAR COLUMNS
df["year"] = df["order_date"].dt.year
df["month"] = df["order_date"].dt.month
df["month_year"] = df["order_date"].dt.to_period("M").astype(str)

# 5. SALES BY REGION
print("\nSTEP 3: Sales by Region")

region_sales = (
    df.groupby("region")["sales"]
    .sum()
    .sort_values(ascending=False)
)

print(region_sales)

region_sales.to_csv(
    os.path.join(ANALYSIS_DIR, "sales_by_region.csv")
)

plt.figure(figsize=(10, 6))
region_sales.plot(kind="bar")
plt.title("Total Sales by Region")
plt.xlabel("Region")
plt.ylabel("Sales ($)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, "01_sales_by_region.png"))
plt.close()

# 6. SALES BY CATEGORY
print("\nSTEP 4: Sales by Category")

category_sales = (
    df.groupby("category")["sales"]
    .sum()
    .sort_values(ascending=False)
)

print(category_sales)

category_sales.to_csv(
    os.path.join(ANALYSIS_DIR, "sales_by_category.csv")
)

plt.figure(figsize=(8, 6))
category_sales.plot(kind="bar")
plt.title("Sales by Product Category")
plt.xlabel("Category")
plt.ylabel("Sales ($)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, "02_sales_by_category.png"))
plt.close()

# 7. PROFIT BY SUB-CATEGORY
print("\nSTEP 5: Profit by Sub-Category")

subcategory_profit = (
    df.groupby("sub-category")["profit"]
    .sum()
    .sort_values(ascending=False)
)

print(subcategory_profit)

subcategory_profit.to_csv(
    os.path.join(ANALYSIS_DIR, "profit_by_subcategory.csv")
)

plt.figure(figsize=(12, 7))
subcategory_profit.sort_values().plot(kind="barh")
plt.title("Profit by Sub-Category")
plt.xlabel("Profit ($)")
plt.ylabel("Sub-Category")
plt.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, "03_profit_by_subcategory.png"))
plt.close()

# 8. MONTHLY SALES TREND
print("\nSTEP 6: Monthly Sales Trend")

monthly_sales = (
    df.groupby("month_year")["sales"]
    .sum()
    .sort_index()
)

print(monthly_sales)

monthly_sales.to_csv(
    os.path.join(ANALYSIS_DIR, "monthly_sales.csv")
)

plt.figure(figsize=(14, 6))
plt.plot(monthly_sales.index, monthly_sales.values, marker="o")
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales ($)")
plt.xticks(rotation=90)
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, "04_monthly_sales_trend.png"))
plt.close()

# 9. TOP 10 CUSTOMERS
print("\nSTEP 7: Top 10 Customers")

top_customers = (
    df.groupby("customer_name")["sales"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print(top_customers)

top_customers.to_csv(
    os.path.join(ANALYSIS_DIR, "top_10_customers.csv")
)

plt.figure(figsize=(12, 6))
top_customers.sort_values().plot(kind="barh")
plt.title("Top 10 Customers by Sales")
plt.xlabel("Sales ($)")
plt.ylabel("Customer")
plt.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, "05_top_10_customers.png"))
plt.close()

# 10. TOP 10 PRODUCTS
print("\nSTEP 8: Top 10 Products")

top_products = (
    df.groupby("product_name")["sales"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print(top_products)

top_products.to_csv(
    os.path.join(ANALYSIS_DIR, "top_10_products.csv")
)

plt.figure(figsize=(13, 7))
top_products.sort_values().plot(kind="barh")
plt.title("Top 10 Products by Sales")
plt.xlabel("Sales ($)")
plt.ylabel("Product")
plt.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, "06_top_10_products.png"))
plt.close()

# 11. LOSS-MAKING PRODUCTS
print("\nSTEP 9: Loss-Making Products")

product_profit = (
    df.groupby("product_name")["profit"]
    .sum()
    .sort_values()
)

loss_products = product_profit[product_profit < 0]

print("Total Loss-Making Products:", len(loss_products))
print(loss_products.head(10))

loss_products.to_csv(
    os.path.join(ANALYSIS_DIR, "loss_making_products.csv")
)

plt.figure(figsize=(12, 7))
loss_products.head(10).sort_values().plot(kind="barh")
plt.title("Top 10 Loss-Making Products")
plt.xlabel("Profit ($)")
plt.ylabel("Product")
plt.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, "07_loss_making_products.png"))
plt.close()

# 12. SALES AND PROFIT HEATMAP
print("\nSTEP 10: Sales and Profit Heatmap")

heatmap_data = df.pivot_table(
    index="region",
    columns="category",
    values="profit",
    aggfunc="sum"
)

print(heatmap_data)

heatmap_data.to_csv(
    os.path.join(ANALYSIS_DIR, "region_category_profit.csv")
)

plt.figure(figsize=(10, 6))
sns.heatmap(heatmap_data, annot=True, fmt=".0f", cmap="YlGnBu")
plt.title("Region vs Category Profit Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, "08_profit_heatmap.png"))
plt.close()

# 13. EXPORT ALL ANALYSIS TO EXCEL
print("\nSTEP 11: Exporting Excel Report")

EXCEL_FILE = os.path.join(
    OUTPUT_DIR, "retail_day2_analysis.xlsx"
)

with pd.ExcelWriter(EXCEL_FILE) as writer:
    region_sales.rename("sales").to_frame().to_excel(
        writer, sheet_name="Region Sales"
    )
    category_sales.rename("sales").to_frame().to_excel(
        writer, sheet_name="Category Sales"
    )
    subcategory_profit.rename("profit").to_frame().to_excel(
        writer, sheet_name="Subcategory Profit"
    )
    monthly_sales.rename("sales").to_frame().to_excel(
        writer, sheet_name="Monthly Sales"
    )
    top_customers.rename("sales").to_frame().to_excel(
        writer, sheet_name="Top Customers"
    )
    top_products.rename("sales").to_frame().to_excel(
        writer, sheet_name="Top Products"
    )
    loss_products.rename("profit").to_frame().to_excel(
        writer, sheet_name="Loss Products"
    )
    heatmap_data.to_excel(writer, sheet_name="Profit Heatmap")

# 14. BUSINESS INSIGHTS REPORT
print("\nSTEP 12: Creating Business Insights")

best_region = region_sales.idxmax()
best_category = category_sales.idxmax()
best_subcategory = subcategory_profit.idxmax()
worst_subcategory = subcategory_profit.idxmin()
best_month = monthly_sales.idxmax()

total_sales = df["sales"].sum()
total_profit = df["profit"].sum()

insights = f"""
=========================================
       RETAIL360 BUSINESS INSIGHTS
                 DAY 2
=========================================

1. TOTAL SALES: ${total_sales:,.2f}

2. TOTAL PROFIT: ${total_profit:,.2f}

3. BEST PERFORMING REGION:
   {best_region}
   Sales: ${region_sales.max():,.2f}

4. BEST PERFORMING CATEGORY:
   {best_category}
   Sales: ${category_sales.max():,.2f}

5. MOST PROFITABLE SUB-CATEGORY:
   {best_subcategory}
   Profit: ${subcategory_profit.max():,.2f}

6. LOWEST PROFIT SUB-CATEGORY:
   {worst_subcategory}
   Profit: ${subcategory_profit.min():,.2f}

7. BEST SALES MONTH:
   {best_month}
   Sales: ${monthly_sales.max():,.2f}

8. LOSS-MAKING PRODUCTS:
   {len(loss_products)} products have negative total profit.

=========================================
          DAY 2 COMPLETED
=========================================
"""

REPORT_FILE = os.path.join(
    ANALYSIS_DIR, "business_insights.txt"
)

with open(REPORT_FILE, "w", encoding="utf-8") as file:
    file.write(insights)

print(insights)

# 15. FINAL STATUS
print("\n========================================")
print("       DAY 2 COMPLETED SUCCESSFULLY!")
print("========================================")

print("Charts saved in:", FIGURE_DIR)
print("Analysis saved in:", ANALYSIS_DIR)
print("Excel Report:", EXCEL_FILE)
print("Business Insights:", REPORT_FILE)

print("\nTotal Charts Generated: 8")
print("Total Analysis Tasks: 8")
print("All tasks completed successfully!")
