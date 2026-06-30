#!/usr/bin/env python3
"""
Product Data Analysis Script
Analyzes BH_PD.xlsx to understand data quality, completeness, and schema requirements.
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")


def analyze_excel_structure(file_path):
    """Analyze the structure of the Excel file"""
    print("=" * 60)
    print("EXCEL FILE STRUCTURE ANALYSIS")
    print("=" * 60)

    try:
        # Read Excel file
        xl_file = pd.ExcelFile(file_path)
        print(f"File: {file_path}")
        print(f"Number of sheets: {len(xl_file.sheet_names)}")
        print(f"Sheet names: {xl_file.sheet_names}")

        # Analyze each sheet
        for sheet_name in xl_file.sheet_names:
            print(f"\n--- Sheet: {sheet_name} ---")
            df = pd.read_excel(file_path, sheet_name=sheet_name)
            print(f"Shape: {df.shape} (rows, columns)")
            print(f"Columns: {list(df.columns)}")

        return xl_file
    except Exception as e:
        print(f"Error reading Excel file: {e}")
        return None


def analyze_data_quality(df, sheet_name):
    """Analyze data quality for a specific sheet"""
    print(f"\n{'='*60}")
    print(f"DATA QUALITY ANALYSIS - {sheet_name}")
    print(f"{'='*60}")

    # Basic info
    print(f"Dataset shape: {df.shape}")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

    # Column analysis
    print(f"\n--- COLUMN COMPLETENESS ---")
    completeness = df.notna().sum()
    completeness_pct = (completeness / len(df)) * 100

    # Create completeness report
    completeness_report = []
    for col in df.columns:
        non_null = completeness[col]
        pct = completeness_pct[col]
        completeness_report.append(
            {
                "column": col,
                "non_null_count": int(non_null),
                "null_count": int(len(df) - non_null),
                "completeness_pct": round(pct, 2),
                "data_type": str(df[col].dtype),
            }
        )

    # Sort by completeness
    completeness_report.sort(key=lambda x: x["completeness_pct"], reverse=True)

    print(
        f"{'Column':<30} {'Non-Null':<10} {'Null':<10} {'Complete%':<12} {'Type':<15}"
    )
    print("-" * 85)

    for item in completeness_report:
        print(
            f"{item['column']:<30} {item['non_null_count']:<10} {item['null_count']:<10} "
            f"{item['completeness_pct']:<12} {item['data_type']:<15}"
        )

    # Categorize columns by completeness
    high_completeness = [
        item for item in completeness_report if item["completeness_pct"] >= 80
    ]
    medium_completeness = [
        item for item in completeness_report if 50 <= item["completeness_pct"] < 80
    ]
    low_completeness = [
        item for item in completeness_report if item["completeness_pct"] < 50
    ]

    print(f"\n--- COMPLETENESS CATEGORIES ---")
    print(f"High completeness (≥80%): {len(high_completeness)} columns")
    print(f"Medium completeness (50-79%): {len(medium_completeness)} columns")
    print(f"Low completeness (<50%): {len(low_completeness)} columns")

    return {
        "completeness_report": completeness_report,
        "high_completeness": high_completeness,
        "medium_completeness": medium_completeness,
        "low_completeness": low_completeness,
    }


def analyze_data_patterns(df, sheet_name):
    """Analyze data patterns and quality issues"""
    print(f"\n--- DATA PATTERNS & QUALITY ISSUES ---")

    issues = []

    # Check for duplicate rows
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        issues.append(f"Duplicate rows: {duplicates}")

    # Check for completely empty rows
    empty_rows = df.isnull().all(axis=1).sum()
    if empty_rows > 0:
        issues.append(f"Completely empty rows: {empty_rows}")

    # Check for columns with all nulls
    all_null_cols = df.columns[df.isnull().all()].tolist()
    if all_null_cols:
        issues.append(f"Columns with all nulls: {all_null_cols}")

    # Check for columns with only one unique value
    single_value_cols = []
    for col in df.columns:
        if df[col].nunique() <= 1:
            single_value_cols.append(col)
    if single_value_cols:
        issues.append(f"Columns with single/constant value: {single_value_cols}")

    # Check for potential ID columns
    potential_ids = []
    for col in df.columns:
        if df[col].nunique() == len(df) and df[col].notna().sum() == len(df):
            potential_ids.append(col)
    if potential_ids:
        issues.append(f"Potential unique ID columns: {potential_ids}")

    if issues:
        for issue in issues:
            print(f"⚠️  {issue}")
    else:
        print("✅ No major data quality issues detected")

    return issues


def analyze_categorical_data(df, sheet_name):
    """Analyze categorical columns for consistency"""
    print(f"\n--- CATEGORICAL DATA ANALYSIS ---")

    categorical_cols = df.select_dtypes(include=["object"]).columns

    for col in categorical_cols[:10]:  # Limit to first 10 categorical columns
        if df[col].notna().sum() > 0:  # Only analyze if column has data
            print(f"\nColumn: {col}")
            print(f"Unique values: {df[col].nunique()}")
            print(f"Top 10 values:")
            value_counts = df[col].value_counts().head(10)
            for val, count in value_counts.items():
                print(f"  {val}: {count}")

            # Check for potential inconsistencies
            if df[col].nunique() > 20:  # High cardinality
                print(f"  ⚠️  High cardinality - may need standardization")

            # Check for similar values that might be duplicates
            if df[col].dtype == "object":
                sample_values = df[col].dropna().unique()[:20]
                print(f"  Sample values: {sample_values}")


def analyze_numerical_data(df, sheet_name):
    """Analyze numerical columns"""
    print(f"\n--- NUMERICAL DATA ANALYSIS ---")

    numerical_cols = df.select_dtypes(include=[np.number]).columns

    if len(numerical_cols) > 0:
        print(f"Numerical columns: {list(numerical_cols)}")

        for col in numerical_cols:
            if df[col].notna().sum() > 0:
                print(f"\nColumn: {col}")
                print(f"  Min: {df[col].min()}")
                print(f"  Max: {df[col].max()}")
                print(f"  Mean: {df[col].mean():.2f}")
                print(f"  Median: {df[col].median():.2f}")
                print(f"  Std: {df[col].std():.2f}")
                print(f"  Non-null count: {df[col].notna().sum()}")

                # Check for outliers
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                outliers = df[(df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)][
                    col
                ]
                if len(outliers) > 0:
                    print(f"  ⚠️  Potential outliers: {len(outliers)} values")


def generate_recommendations(analysis_results):
    """Generate recommendations based on analysis"""
    print(f"\n{'='*60}")
    print("RECOMMENDATIONS")
    print(f"{'='*60}")

    high_complete = analysis_results["high_completeness"]
    medium_complete = analysis_results["medium_completeness"]
    low_complete = analysis_results["low_completeness"]

    print("1. RELIABLE FIELDS (Use for indexing and filtering):")
    for item in high_complete:
        print(f"   ✅ {item['column']} ({item['completeness_pct']}% complete)")

    print("\n2. CONDITIONAL FIELDS (Use with caution, handle nulls):")
    for item in medium_complete:
        print(f"   ⚠️  {item['column']} ({item['completeness_pct']}% complete)")

    print("\n3. UNRELIABLE FIELDS (Avoid or use only for optional features):")
    for item in low_complete:
        print(f"   ❌ {item['column']} ({item['completeness_pct']}% complete)")

    print("\n4. MINIMAL VIABLE SCHEMA SUGGESTION:")
    print("   Core fields for product search and filtering:")
    for item in high_complete[:8]:  # Top 8 most complete fields
        print(f"   - {item['column']}")


def main():
    """Main analysis function"""
    file_path = "backend/data/products/BH_PD.xlsx"

    print("PRODUCT DATA ANALYSIS REPORT")
    print("=" * 60)
    print(f"Analyzing: {file_path}")
    print(f"Timestamp: {pd.Timestamp.now()}")

    # Step 1: Analyze Excel structure
    xl_file = analyze_excel_structure(file_path)
    if not xl_file:
        return

    # Step 2: Analyze each sheet
    all_analysis = {}

    for sheet_name in xl_file.sheet_names:
        print(f"\n{'='*80}")
        print(f"ANALYZING SHEET: {sheet_name}")
        print(f"{'='*80}")

        df = pd.read_excel(file_path, sheet_name=sheet_name)

        # Run all analyses
        quality_analysis = analyze_data_quality(df, sheet_name)
        issues = analyze_data_patterns(df, sheet_name)
        analyze_categorical_data(df, sheet_name)
        analyze_numerical_data(df, sheet_name)

        all_analysis[sheet_name] = {
            "quality": quality_analysis,
            "issues": issues,
            "shape": df.shape,
        }

        # Generate recommendations for this sheet
        generate_recommendations(quality_analysis)

    # Step 3: Save detailed report
    report_path = "product_analysis_report.json"
    with open(report_path, "w") as f:
        json.dump(all_analysis, f, indent=2, default=str)

    print(f"\n{'='*60}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*60}")
    print(f"Detailed report saved to: {report_path}")
    print("Next steps:")
    print("1. Review the recommendations above")
    print("2. Define minimal viable schema based on reliable fields")
    print("3. Plan data cleaning pipeline for medium-completeness fields")


if __name__ == "__main__":
    main()
