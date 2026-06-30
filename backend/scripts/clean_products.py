#!/usr/bin/env python3
"""
Product Data Cleaning Script

Cleans and normalizes BH_PD.xlsx according to Product Schema Spec.
Implements price normalization, category standardization, material/color normalization,
size/room inference, and generates cleaned artifacts ready for indexing.
"""

import pandas as pd
import re
import json
import warnings
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import logging

warnings.filterwarnings("ignore")

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class ProductDataCleaner:
    def __init__(self, excel_path: str):
        self.excel_path = excel_path
        self.cleaned_data = None
        self.cleaning_stats = {}

        # Category mappings
        self.category_mappings = {
            "main_category": {
                "bed room": "bedroom",
                "living room": "living_room",
                "dining room": "dining_room",
                "bath room": "bathroom",
                "study room": "study",
                "balcony": "balcony",
                "garden": "garden",
            },
            "sub_category": {
                "bed room furniture": "bedroom_furniture",
                "living room furniture": "living_room_furniture",
                "dining room furniture": "dining_room_furniture",
                "bath room accessories": "bathroom_accessories",
            },
        }

        # Material mappings
        self.material_mappings = {
            "ss": "stainless_steel",
            "stainless steel": "stainless_steel",
            "ply": "plywood",
            "plywood": "plywood",
            "engineered wood": "engineered_wood",
            "mdf": "mdf",
            "wood": "wood",
            "metal": "metal",
            "fabric": "fabric",
            "glass": "glass",
            "stone": "stone",
            "ceramic": "ceramic",
            "plastic": "plastic",
        }

        # Color family mappings
        self.color_family_mappings = {
            "neutral": [
                "white",
                "black",
                "grey",
                "gray",
                "beige",
                "cream",
                "ivory",
                "tan",
            ],
            "warm": [
                "red",
                "orange",
                "yellow",
                "brown",
                "burgundy",
                "maroon",
                "gold",
                "copper",
            ],
            "cool": ["blue", "green", "purple", "teal", "navy", "mint", "aqua"],
            "pastel": ["pink", "lavender", "mint", "peach", "sky blue", "light green"],
            "bold": ["bright red", "electric blue", "lime green", "hot pink", "neon"],
        }

        # Room inference keywords
        self.room_keywords = {
            "bedroom": ["bed", "bedroom", "sleep", "mattress", "wardrobe", "dressing"],
            "living_room": [
                "sofa",
                "tv",
                "coffee table",
                "living",
                "lounge",
                "entertainment",
            ],
            "kitchen": [
                "kitchen",
                "cook",
                "dining",
                "cabinet",
                "stove",
                "refrigerator",
            ],
            "bathroom": ["bathroom", "toilet", "shower", "bath", "vanity", "mirror"],
            "dining_room": ["dining", "table", "chair", "eat", "meal"],
            "study": ["study", "desk", "office", "work", "computer", "book"],
            "balcony": ["balcony", "terrace", "outdoor", "patio", "veranda"],
            "garden": ["garden", "outdoor", "plant", "flower", "lawn"],
        }

    def load_data(self) -> pd.DataFrame:
        """Load Excel data from all sheets"""
        logger.info(f"Loading data from {self.excel_path}")

        try:
            xl_file = pd.ExcelFile(self.excel_path)
            all_data = []

            for sheet_name in xl_file.sheet_names:
                df = pd.read_excel(self.excel_path, sheet_name=sheet_name)
                df["source_sheet"] = sheet_name
                all_data.append(df)
                logger.info(f"Loaded {len(df)} rows from sheet: {sheet_name}")

            combined_df = pd.concat(all_data, ignore_index=True)
            logger.info(f"Total combined rows: {len(combined_df)}")
            return combined_df

        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise

    def normalize_price(self, price_str: str) -> Tuple[Optional[float], bool]:
        """Normalize price string to float"""
        if pd.isna(price_str) or price_str == "" or str(price_str).lower() in ["n/a", "-", "nan"]:
            return None, False

        try:
            # Convert to string and clean
            price_str = str(price_str).strip()

            # Remove currency symbols and common text
            price_str = re.sub(r"[₹Rs\.INR, ]", "", price_str)
            price_str = re.sub(r"[^\d.]", "", price_str)

            if not price_str:
                return None, False

            price = float(price_str)
            return price if price >= 0 else None, False

        except (ValueError, TypeError):
            return None, False

    def get_price_band(self, price: Optional[float]) -> str:
        """Determine price band based on price"""
        if price is None:
            return "unknown"
        elif price < 1000:
            return "budget"
        elif price < 5000:
            return "mid"
        elif price < 20000:
            return "premium"
        else:
            return "luxury"

    def normalize_category(self, category: str, category_type: str) -> str:
        """Normalize category using mappings"""
        if pd.isna(category) or category == "":
            return "unknown"

        category = str(category).strip().lower()
        mappings = self.category_mappings.get(category_type, {})
        return mappings.get(category, category)

    def normalize_material(self, material: str) -> Tuple[str, str]:
        """Normalize material and derive material category"""
        if pd.isna(material) or material == "":
            return "unknown", "unknown"

        material = str(material).strip().lower()

        # Check for exact matches first
        for key, value in self.material_mappings.items():
            if key in material:
                return value, value

        # Check for partial matches
        for key, value in self.material_mappings.items():
            if any(word in material for word in key.split()):
                return value, value

        return material, "mixed"

    def get_color_family(self, color: str) -> str:
        """Determine color family from color string"""
        if pd.isna(color) or color == "":
            return "unknown"

        color = str(color).strip().lower()

        for family, colors in self.color_family_mappings.items():
            if any(c in color for c in colors):
                return family

        return "neutral"  # Default fallback

    def infer_room(self, title: str, description: str) -> str:
        """Infer room type from title and description"""
        text = f"{title} {description}".lower()

        room_scores = {}
        for room, keywords in self.room_keywords.items():
            score = sum(1 for keyword in keywords if keyword in text)
            if score > 0:
                room_scores[room] = score

        if room_scores:
            return max(room_scores, key=room_scores.get)
        return "unknown"

    def extract_size(self, title: str, description: str) -> Optional[str]:
        """Extract size information from title and description"""
        text = f"{title} {description}"

        # Common size patterns
        size_patterns = [
            r"(\d+)\s*[x×]\s*(\d+)\s*(?:cm|inch|in|ft|feet)?",
            r"(\d+)\s*cm\s*[x×]\s*(\d+)\s*cm",
            r"(\d+)\s*inch\s*[x×]\s*(\d+)\s*inch",
            r"(\d+)\s*ft\s*[x×]\s*(\d+)\s*ft",
        ]

        for pattern in size_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return f"{match.group(1)}x{match.group(2)}"

        return None

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Main data cleaning pipeline"""
        logger.info("Starting data cleaning pipeline")

        # Initialize stats
        self.cleaning_stats = {
            "total_rows": len(df),
            "price_parse_errors": 0,
            "category_normalizations": 0,
            "material_normalizations": 0,
            "room_inferences": 0,
            "size_extractions": 0,
        }

        # Create cleaned dataframe with core fields
        cleaned_df = pd.DataFrame()

        # Core fields (required)
        cleaned_df["product_id"] = df["base_product_id"].astype(str)
        cleaned_df["sku"] = df["sku_code"].astype(str)
        cleaned_df["title"] = df["title"].astype(str)
        cleaned_df["description"] = df["sku_description"].fillna("").astype(str)
        cleaned_df["detailed_description"] = (
            df["detailed_product_description"].fillna("").astype(str)
        )
        cleaned_df["main_category"] = df["main_category"].fillna("unknown").astype(str)
        cleaned_df["sub_category"] = df["sub_category"].fillna("unknown").astype(str)
        cleaned_df["brand"] = df["brand_name"].fillna("unknown").astype(str)
        cleaned_df["mrp_raw"] = df["mrp"].astype(str)
        cleaned_df["product_url"] = df["url"].fillna("").astype(str)
        cleaned_df["image_url"] = df["featuredImg"].fillna("").astype(str)

        # Optional fields (nullable)
        cleaned_df["primary_material"] = df["primary_material"].fillna("").astype(str)
        cleaned_df["pattern"] = df["pattern"].fillna("").astype(str)
        cleaned_df["colour"] = df["colour"].fillna("").astype(str)
        cleaned_df["end_use"] = df["end_use"].fillna("").astype(str)
        cleaned_df["manufacture_details"] = df["manufacture_details"].fillna("").astype(str)
        cleaned_df["country_of_origin"] = df["country_of_origin"].fillna("").astype(str)
        cleaned_df["discount_percentage"] = df["discount_percentage"].fillna("").astype(str)

        # Price normalization
        logger.info("Normalizing prices...")
        price_data = []
        price_parsed_flags = []

        for price_str in cleaned_df["mrp_raw"]:
            price, parsed = self.normalize_price(price_str)
            price_data.append(price)
            price_parsed_flags.append(parsed)
            if not parsed and price_str not in ["", "nan", "N/A"]:
                self.cleaning_stats["price_parse_errors"] += 1

        cleaned_df["price"] = price_data
        cleaned_df["price_band"] = [self.get_price_band(p) for p in price_data]

        # Category normalization
        logger.info("Normalizing categories...")
        for category_type in ["main_category", "sub_category"]:
            original = cleaned_df[category_type].copy()
            cleaned_df[category_type] = [
                self.normalize_category(cat, category_type) for cat in original
            ]
            self.cleaning_stats["category_normalizations"] += sum(
                1 for o, n in zip(original, cleaned_df[category_type]) if o != n
            )

        # Material normalization
        logger.info("Normalizing materials...")
        material_data = []
        material_categories = []

        for material in cleaned_df["primary_material"]:
            norm_material, material_cat = self.normalize_material(material)
            material_data.append(norm_material)
            material_categories.append(material_cat)
            if norm_material != material and material != "":
                self.cleaning_stats["material_normalizations"] += 1

        cleaned_df["primary_material"] = material_data
        cleaned_df["material_category"] = material_categories

        # Color normalization
        logger.info("Normalizing colors...")
        cleaned_df["color_family"] = [self.get_color_family(c) for c in cleaned_df["colour"]]

        # Room inference
        logger.info("Inferring room types...")
        room_inferences = []
        for _, row in cleaned_df.iterrows():
            room = self.infer_room(row["title"], row["detailed_description"])
            room_inferences.append(room)
            if room != "unknown":
                self.cleaning_stats["room_inferences"] += 1

        cleaned_df["inferred_room"] = room_inferences

        # Size extraction
        logger.info("Extracting sizes...")
        sizes = []
        for _, row in cleaned_df.iterrows():
            size = self.extract_size(row["title"], row["detailed_description"])
            sizes.append(size)
            if size is not None:
                self.cleaning_stats["size_extractions"] += 1

        cleaned_df["inferred_size"] = sizes

        # Reliability flags
        cleaned_df["reliability_flags"] = [
            {
                "price_parsed": price_parsed_flags[i],
                "room_inferred": room_inferences[i] != "unknown",
                "size_inferred": sizes[i] is not None,
            }
            for i in range(len(cleaned_df))
        ]

        # Remove duplicates by SKU
        logger.info("Removing duplicates...")
        initial_count = len(cleaned_df)
        cleaned_df = cleaned_df.drop_duplicates(subset=["sku"], keep="first")
        duplicates_removed = initial_count - len(cleaned_df)
        self.cleaning_stats["duplicates_removed"] = duplicates_removed

        # URL validation - keep relative URLs for images and product pages
        logger.info("Validating URLs...")
        url_errors = 0

        # For product URLs, keep relative paths (they're valid for the website)
        for i, url in enumerate(cleaned_df["product_url"]):
            if url and not (url.startswith(("http://", "https://", "/content/"))):
                cleaned_df.at[i, "product_url"] = ""
                url_errors += 1

        # For image URLs, keep relative paths (they're valid for the CDN)
        for i, url in enumerate(cleaned_df["image_url"]):
            if url and not (url.startswith(("http://", "https://", "/content/"))):
                cleaned_df.at[i, "image_url"] = ""
                url_errors += 1

        self.cleaning_stats["url_errors"] = url_errors

        logger.info("Data cleaning completed")
        return cleaned_df

    def generate_report(self) -> Dict[str, Any]:
        """Generate cleaning report"""
        report = {
            "cleaning_stats": self.cleaning_stats,
            "success_rate": {
                "price_parsing": (
                    self.cleaning_stats["total_rows"] - self.cleaning_stats["price_parse_errors"]
                )
                / self.cleaning_stats["total_rows"]
                * 100,
                "category_normalization": self.cleaning_stats["category_normalizations"]
                / self.cleaning_stats["total_rows"]
                * 100,
                "material_normalization": self.cleaning_stats["material_normalizations"]
                / self.cleaning_stats["total_rows"]
                * 100,
                "room_inference": self.cleaning_stats["room_inferences"]
                / self.cleaning_stats["total_rows"]
                * 100,
                "size_extraction": self.cleaning_stats["size_extractions"]
                / self.cleaning_stats["total_rows"]
                * 100,
            },
            "final_row_count": (len(self.cleaned_data) if self.cleaned_data is not None else 0),
        }
        return report

    def save_cleaned_data(self, output_path: str):
        """Save cleaned data and report"""
        if self.cleaned_data is None:
            raise ValueError("No cleaned data to save. Run clean_data() first.")

        # Save cleaned data as JSON
        cleaned_json_path = output_path.replace(".json", "_cleaned.json")
        self.cleaned_data.to_json(cleaned_json_path, orient="records", indent=2)
        logger.info(f"Cleaned data saved to: {cleaned_json_path}")

        # Save report
        report_path = output_path.replace(".json", "_cleaning_report.json")
        report = self.generate_report()
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        logger.info(f"Cleaning report saved to: {report_path}")

        return cleaned_json_path, report_path


def main():
    """Main execution function"""
    excel_path = "data/products/BH_PD.xlsx"
    output_path = "data/products/cleaned_products.json"

    logger.info("Starting product data cleaning")

    # Initialize cleaner
    cleaner = ProductDataCleaner(excel_path)

    # Load and clean data
    raw_data = cleaner.load_data()
    cleaned_data = cleaner.clean_data(raw_data)
    cleaner.cleaned_data = cleaned_data

    # Save results
    cleaned_json_path, report_path = cleaner.save_cleaned_data(output_path)

    # Print summary
    report = cleaner.generate_report()
    print("\n" + "=" * 60)
    print("PRODUCT DATA CLEANING SUMMARY")
    print("=" * 60)
    print(f"Total rows processed: {report['cleaning_stats']['total_rows']}")
    print(f"Final rows after deduplication: {report['final_row_count']}")
    print(f"Duplicates removed: {report['cleaning_stats']['duplicates_removed']}")
    print(f"Price parsing success rate: {report['success_rate']['price_parsing']:.1f}%")
    print(f"Room inference success rate: {report['success_rate']['room_inference']:.1f}%")
    print(f"Size extraction success rate: {report['success_rate']['size_extraction']:.1f}%")
    print(f"URL errors: {report['cleaning_stats']['url_errors']}")
    print("=" * 60)
    print(f"Cleaned data: {cleaned_json_path}")
    print(f"Cleaning report: {report_path}")


if __name__ == "__main__":
    main()
