#!/usr/bin/env python3
"""
Script to analyze categories from the Excel file
"""

import sys
import os
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))


def analyze_categories():
    print("=== ANALYZING CATEGORIES FROM EXCEL FILE ===\n")

    try:
        excel_file = "data/products/BH_PD.xlsx"

        # Read all sheet names
        xl_file = pd.ExcelFile(excel_file)
        print(f"📊 Excel file: {excel_file}")
        print(f"📋 Available sheets: {xl_file.sheet_names}")

        # Analyze each sheet
        for sheet_name in xl_file.sheet_names:
            print(f"\n=== SHEET: {sheet_name} ===")

            try:
                df = pd.read_excel(excel_file, sheet_name=sheet_name)
                print(f"Rows: {len(df)}, Columns: {len(df.columns)}")
                print(f"Columns: {list(df.columns)}")

                # Look for category-related columns
                category_cols = [col for col in df.columns if "categor" in col.lower()]
                if category_cols:
                    print(f"Category columns found: {category_cols}")

                    for col in category_cols:
                        unique_vals = df[col].dropna().unique()
                        print(f"\n{col} - Unique values ({len(unique_vals)}):")
                        for val in sorted(unique_vals):
                            print(f"  - {val}")

                # Show first few rows
                print(f"\nFirst 3 rows:")
                print(df.head(3).to_string())

            except Exception as e:
                print(f"Error reading sheet {sheet_name}: {e}")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    analyze_categories()
