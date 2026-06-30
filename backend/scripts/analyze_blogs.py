#!/usr/bin/env python3
"""
Blog Data Analysis Script
Analyzes 1136 markdown blog files to understand content quality, duplication, and metadata richness.
"""

import os
import re
import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict
import pandas as pd
from datasketch import MinHashLSH, MinHash
import warnings

warnings.filterwarnings("ignore")


def extract_markdown_metadata(content):
    """Extract metadata from markdown content"""
    metadata = {
        "title": "",
        "headings": [],
        "word_count": 0,
        "image_count": 0,
        "list_count": 0,
        "code_blocks": 0,
        "has_intro": False,
        "has_conclusion": False,
        "actionable_score": 0,
    }

    lines = content.split("\n")
    metadata["word_count"] = len(content.split())

    # Extract title (first # heading)
    for line in lines[:10]:  # Check first 10 lines
        if line.strip().startswith("# "):
            metadata["title"] = line.strip()[2:].strip()
            break

    # Extract headings
    for line in lines:
        if line.strip().startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            heading = line.strip("#").strip()
            metadata["headings"].append({"level": level, "text": heading})

    # Count images
    metadata["image_count"] = len(re.findall(r"!\[.*?\]\(.*?\)", content))

    # Count lists
    metadata["list_count"] = len(re.findall(r"^\s*[-*+]\s+", content, re.MULTILINE))

    # Count code blocks
    metadata["code_blocks"] = len(re.findall(r"```", content)) // 2

    # Check for intro/conclusion patterns
    intro_keywords = ["introduction", "overview", "getting started", "welcome"]
    conclusion_keywords = ["conclusion", "summary", "wrap up", "final thoughts"]

    content_lower = content.lower()
    metadata["has_intro"] = any(keyword in content_lower for keyword in intro_keywords)
    metadata["has_conclusion"] = any(
        keyword in content_lower for keyword in conclusion_keywords
    )

    # Calculate actionable score (step-by-step content)
    step_indicators = [
        r"step \d+",
        r"step \d+:",
        r"first,",
        r"second,",
        r"third,",
        r"next,",
        r"then,",
        r"1\.",
        r"2\.",
        r"3\.",
        r"4\.",
        r"5\.",
        r"6\.",
        r"7\.",
        r"8\.",
        r"9\.",
        r"10\.",
        r"how to",
        r"tutorial",
        r"guide",
        r"instructions",
        r"directions",
    ]

    actionable_matches = 0
    for pattern in step_indicators:
        actionable_matches += len(re.findall(pattern, content_lower))

    metadata["actionable_score"] = actionable_matches

    return metadata


def extract_domain_metadata(content, title):
    """Extract home decor specific metadata"""
    domain_metadata = {
        "room_types": [],
        "styles": [],
        "materials": [],
        "colors": [],
        "budget_indicators": [],
        "diy_indicators": [],
        "seasonal": [],
        "maintenance_level": "unknown",
    }

    content_lower = content.lower()
    title_lower = title.lower()

    # Room types
    room_keywords = {
        "bedroom": [
            "bedroom",
            "bed room",
            "sleeping",
            "master bedroom",
            "guest bedroom",
        ],
        "living_room": ["living room", "lounge", "sitting room", "family room"],
        "kitchen": ["kitchen", "cooking", "dining", "dining room"],
        "bathroom": ["bathroom", "bath room", "washroom", "toilet"],
        "dining_room": ["dining room", "dining area", "eating area"],
        "study": ["study", "office", "workspace", "home office"],
        "balcony": ["balcony", "terrace", "patio", "outdoor"],
        "garden": ["garden", "yard", "outdoor", "landscaping"],
    }

    for room, keywords in room_keywords.items():
        if any(
            keyword in content_lower or keyword in title_lower for keyword in keywords
        ):
            domain_metadata["room_types"].append(room)

    # Styles
    style_keywords = {
        "modern": ["modern", "contemporary", "minimalist", "sleek"],
        "traditional": ["traditional", "classic", "vintage", "antique"],
        "bohemian": ["bohemian", "boho", "eclectic", "free-spirited"],
        "scandinavian": ["scandinavian", "scandi", "nordic", "hygge"],
        "industrial": ["industrial", "urban", "loft", "warehouse"],
        "rustic": ["rustic", "farmhouse", "country", "cottage"],
        "mid_century": ["mid-century", "mid century", "retro", "50s", "60s"],
        "mediterranean": ["mediterranean", "tuscan", "spanish", "moorish"],
    }

    for style, keywords in style_keywords.items():
        if any(
            keyword in content_lower or keyword in title_lower for keyword in keywords
        ):
            domain_metadata["styles"].append(style)

    # Materials
    material_keywords = {
        "wood": ["wood", "wooden", "oak", "pine", "mahogany", "teak", "bamboo"],
        "metal": ["metal", "steel", "iron", "brass", "copper", "aluminum"],
        "fabric": ["fabric", "cotton", "linen", "silk", "wool", "leather"],
        "glass": ["glass", "crystal", "mirror", "transparent"],
        "stone": ["stone", "marble", "granite", "slate", "limestone"],
        "ceramic": ["ceramic", "pottery", "porcelain", "earthenware"],
        "plastic": ["plastic", "acrylic", "resin", "pvc"],
    }

    for material, keywords in material_keywords.items():
        if any(keyword in content_lower for keyword in keywords):
            domain_metadata["materials"].append(material)

    # Colors
    color_keywords = {
        "neutral": ["neutral", "beige", "cream", "white", "gray", "grey", "black"],
        "warm": ["warm", "red", "orange", "yellow", "brown", "terracotta"],
        "cool": ["cool", "blue", "green", "purple", "teal", "navy"],
        "pastel": ["pastel", "soft", "light", "pale", "muted"],
        "bold": ["bold", "bright", "vibrant", "vivid", "saturated"],
    }

    for color, keywords in color_keywords.items():
        if any(keyword in content_lower for keyword in keywords):
            domain_metadata["colors"].append(color)

    # Budget indicators
    budget_keywords = {
        "budget": ["budget", "affordable", "cheap", "inexpensive", "low cost"],
        "luxury": ["luxury", "premium", "high-end", "expensive", "deluxe"],
        "mid_range": ["mid-range", "moderate", "reasonable", "standard"],
    }

    for budget, keywords in budget_keywords.items():
        if any(keyword in content_lower for keyword in keywords):
            domain_metadata["budget_indicators"].append(budget)

    # DIY indicators
    diy_keywords = [
        "diy",
        "do it yourself",
        "handmade",
        "craft",
        "build",
        "make",
        "create",
    ]
    if any(keyword in content_lower for keyword in diy_keywords):
        domain_metadata["diy_indicators"].append("diy")

    # Seasonal
    seasonal_keywords = {
        "spring": ["spring", "fresh", "renewal", "bloom"],
        "summer": ["summer", "bright", "light", "airy"],
        "fall": ["fall", "autumn", "cozy", "warm"],
        "winter": ["winter", "holiday", "festive", "warm"],
    }

    for season, keywords in seasonal_keywords.items():
        if any(keyword in content_lower for keyword in keywords):
            domain_metadata["seasonal"].append(season)

    # Maintenance level
    maintenance_keywords = {
        "low": ["low maintenance", "easy care", "minimal upkeep"],
        "medium": ["moderate maintenance", "regular care"],
        "high": ["high maintenance", "requires care", "delicate"],
    }

    for level, keywords in maintenance_keywords.items():
        if any(keyword in content_lower for keyword in keywords):
            domain_metadata["maintenance_level"] = level
            break

    return domain_metadata


def calculate_content_quality_score(metadata):
    """Calculate overall content quality score"""
    score = 0

    # Word count score (0-20 points)
    word_count = metadata["word_count"]
    if word_count >= 1000:
        score += 20
    elif word_count >= 500:
        score += 15
    elif word_count >= 300:
        score += 10
    elif word_count >= 100:
        score += 5

    # Structure score (0-20 points)
    heading_count = len(metadata["headings"])
    if heading_count >= 5:
        score += 20
    elif heading_count >= 3:
        score += 15
    elif heading_count >= 2:
        score += 10
    elif heading_count >= 1:
        score += 5

    # Actionability score (0-20 points)
    actionable_score = metadata["actionable_score"]
    if actionable_score >= 10:
        score += 20
    elif actionable_score >= 5:
        score += 15
    elif actionable_score >= 3:
        score += 10
    elif actionable_score >= 1:
        score += 5

    # Visual content score (0-10 points)
    if metadata["image_count"] > 0:
        score += 5
    if metadata["list_count"] > 0:
        score += 3
    if metadata["code_blocks"] > 0:
        score += 2

    # Organization score (0-10 points)
    if metadata["has_intro"]:
        score += 3
    if metadata["has_conclusion"]:
        score += 3
    if len(metadata["headings"]) > 0:
        score += 4

    # Domain relevance score (0-20 points)
    domain_metadata = metadata.get("domain_metadata", {})
    if len(domain_metadata.get("room_types", [])) > 0:
        score += 5
    if len(domain_metadata.get("styles", [])) > 0:
        score += 5
    if len(domain_metadata.get("materials", [])) > 0:
        score += 5
    if len(domain_metadata.get("colors", [])) > 0:
        score += 5

    return min(score, 100)  # Cap at 100


def find_duplicate_content(blog_data, threshold=0.8):
    """Find duplicate or near-duplicate content using MinHash LSH"""
    lsh = MinHashLSH(threshold=threshold, num_perm=128)
    minhashes = {}

    for file_path, data in blog_data.items():
        # Create MinHash from content
        content = data["content"]
        minhash = MinHash(num_perm=128)

        # Add shingles to MinHash
        words = content.lower().split()
        for i in range(len(words) - 2):
            shingle = " ".join(words[i : i + 3])
            minhash.update(shingle.encode("utf8"))

        minhashes[file_path] = minhash
        lsh.insert(file_path, minhash)

    # Find duplicates
    duplicates = defaultdict(list)
    for file_path in minhashes:
        results = lsh.query(minhashes[file_path])
        if len(results) > 1:
            duplicates[file_path] = results

    return duplicates


def analyze_blog_corpus(blog_dir):
    """Analyze the entire blog corpus"""
    print("=" * 60)
    print("BLOG CORPUS ANALYSIS")
    print("=" * 60)

    blog_data = {}
    quality_scores = []
    word_counts = []
    heading_counts = []
    actionable_scores = []

    # Process each markdown file
    markdown_files = list(Path(blog_dir).glob("*.md"))
    print(f"Found {len(markdown_files)} markdown files")

    for i, file_path in enumerate(markdown_files):
        if i % 100 == 0:
            print(f"Processing {i}/{len(markdown_files)} files...")

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            # Extract metadata
            metadata = extract_markdown_metadata(content)
            domain_metadata = extract_domain_metadata(content, metadata["title"])
            metadata["domain_metadata"] = domain_metadata

            # Calculate quality score
            quality_score = calculate_content_quality_score(metadata)
            metadata["quality_score"] = quality_score

            # Store data
            blog_data[str(file_path)] = {"content": content, "metadata": metadata}

            # Collect statistics
            quality_scores.append(quality_score)
            word_counts.append(metadata["word_count"])
            heading_counts.append(len(metadata["headings"]))
            actionable_scores.append(metadata["actionable_score"])

        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            continue

    print(f"Successfully processed {len(blog_data)} files")

    # Calculate corpus statistics
    print(f"\n--- CORPUS STATISTICS ---")
    print(f"Total files processed: {len(blog_data)}")
    print(f"Average quality score: {sum(quality_scores) / len(quality_scores):.2f}")
    print(f"Average word count: {sum(word_counts) / len(word_counts):.0f}")
    print(f"Average headings per file: {sum(heading_counts) / len(heading_counts):.1f}")
    print(
        f"Average actionable score: {sum(actionable_scores) / len(actionable_scores):.1f}"
    )

    # Quality distribution
    high_quality = sum(1 for score in quality_scores if score >= 70)
    medium_quality = sum(1 for score in quality_scores if 40 <= score < 70)
    low_quality = sum(1 for score in quality_scores if score < 40)

    print(f"\n--- QUALITY DISTRIBUTION ---")
    print(
        f"High quality (≥70): {high_quality} ({high_quality/len(quality_scores)*100:.1f}%)"
    )
    print(
        f"Medium quality (40-69): {medium_quality} ({medium_quality/len(quality_scores)*100:.1f}%)"
    )
    print(
        f"Low quality (<40): {low_quality} ({low_quality/len(quality_scores)*100:.1f}%)"
    )

    # Find duplicates
    print(f"\n--- DUPLICATE DETECTION ---")
    duplicates = find_duplicate_content(blog_data)
    print(f"Duplicate groups found: {len(duplicates)}")

    # Domain metadata analysis
    print(f"\n--- DOMAIN METADATA ANALYSIS ---")
    room_counts = Counter()
    style_counts = Counter()
    material_counts = Counter()
    color_counts = Counter()

    for data in blog_data.values():
        domain_meta = data["metadata"]["domain_metadata"]
        room_counts.update(domain_meta["room_types"])
        style_counts.update(domain_meta["styles"])
        material_counts.update(domain_meta["materials"])
        color_counts.update(domain_meta["colors"])

    print(f"Most common rooms: {dict(room_counts.most_common(5))}")
    print(f"Most common styles: {dict(style_counts.most_common(5))}")
    print(f"Most common materials: {dict(material_counts.most_common(5))}")
    print(f"Most common colors: {dict(color_counts.most_common(5))}")

    return blog_data, quality_scores, duplicates


def generate_blog_recommendations(blog_data, quality_scores, duplicates):
    """Generate recommendations for blog corpus"""
    print(f"\n{'='*60}")
    print("BLOG CORPUS RECOMMENDATIONS")
    print(f"{'='*60}")

    # Quality-based filtering
    high_quality_files = [
        path
        for path, data in blog_data.items()
        if data["metadata"]["quality_score"] >= 70
    ]
    medium_quality_files = [
        path
        for path, data in blog_data.items()
        if 40 <= data["metadata"]["quality_score"] < 70
    ]
    low_quality_files = [
        path
        for path, data in blog_data.items()
        if data["metadata"]["quality_score"] < 40
    ]

    print("1. QUALITY-BASED FILTERING")
    print(f"   ✅ High quality files: {len(high_quality_files)} (use as-is)")
    print(
        f"   ⚠️  Medium quality files: {len(medium_quality_files)} (review and improve)"
    )
    print(f"   ❌ Low quality files: {len(low_quality_files)} (consider removing)")

    # Duplicate handling
    print(f"\n2. DUPLICATE HANDLING")
    print(f"   Found {len(duplicates)} duplicate groups")
    print(f"   Recommendation: Keep highest quality version from each group")

    # Content gaps
    print(f"\n3. CONTENT GAPS")
    print(f"   - Ensure coverage across all room types")
    print(f"   - Balance different style categories")
    print(f"   - Include both DIY and purchase-focused content")
    print(f"   - Add seasonal and maintenance content")

    # Chunking strategy
    print(f"\n4. CHUNKING STRATEGY")
    print(f"   - Use heading-based chunking for structured content")
    print(f"   - Preserve parent-child relationships")
    print(f"   - Add overlap for context preservation")
    print(f"   - Extract metadata for each chunk")

    return {
        "high_quality": high_quality_files,
        "medium_quality": medium_quality_files,
        "low_quality": low_quality_files,
        "duplicates": duplicates,
    }


def main():
    """Main analysis function"""
    blog_dir = "backend/data/blogs"

    print("BLOG DATA ANALYSIS REPORT")
    print("=" * 60)
    print(f"Analyzing: {blog_dir}")
    print(f"Timestamp: {pd.Timestamp.now()}")

    # Run analysis
    blog_data, quality_scores, duplicates = analyze_blog_corpus(blog_dir)

    # Generate recommendations
    recommendations = generate_blog_recommendations(
        blog_data, quality_scores, duplicates
    )

    # Save detailed report
    report_data = {
        "summary": {
            "total_files": len(blog_data),
            "avg_quality_score": sum(quality_scores) / len(quality_scores),
            "high_quality_count": len(recommendations["high_quality"]),
            "medium_quality_count": len(recommendations["medium_quality"]),
            "low_quality_count": len(recommendations["low_quality"]),
            "duplicate_groups": len(duplicates),
        },
        "recommendations": recommendations,
        "quality_scores": quality_scores,
    }

    with open("blog_analysis_report.json", "w") as f:
        json.dump(report_data, f, indent=2, default=str)

    print(f"\n{'='*60}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*60}")
    print(f"Detailed report saved to: blog_analysis_report.json")
    print("Next steps:")
    print("1. Review quality distribution and filtering recommendations")
    print("2. Plan content curation strategy")
    print("3. Design chunking and metadata extraction pipeline")


if __name__ == "__main__":
    main()
