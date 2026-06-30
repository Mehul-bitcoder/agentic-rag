#!/usr/bin/env python3
"""
Blog Curation and Chunking Script

Curates markdown blogs based on quality scores and creates retrieval-ready chunks
with heading-based segmentation, metadata extraction, and citation anchors.
"""

import os
import re
import json
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import logging
import warnings

warnings.filterwarnings("ignore")

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class BlogCurator:
    def __init__(self, blog_dir: str, quality_report_path: str):
        self.blog_dir = Path(blog_dir)
        self.quality_report_path = quality_report_path
        self.quality_data = None
        self.curated_blogs = []
        self.chunks = []
        self.curation_stats = {}

        # Domain-specific keywords for metadata extraction
        self.room_keywords = {
            "bedroom": [
                "bed",
                "bedroom",
                "sleep",
                "mattress",
                "wardrobe",
                "dressing",
                "nightstand",
            ],
            "living_room": [
                "sofa",
                "tv",
                "coffee table",
                "living",
                "lounge",
                "entertainment",
                "seating",
            ],
            "kitchen": [
                "kitchen",
                "cook",
                "dining",
                "cabinet",
                "stove",
                "refrigerator",
                "counter",
            ],
            "bathroom": [
                "bathroom",
                "toilet",
                "shower",
                "bath",
                "vanity",
                "mirror",
                "sink",
            ],
            "dining_room": ["dining", "table", "chair", "eat", "meal", "dinner"],
            "study": [
                "study",
                "desk",
                "office",
                "work",
                "computer",
                "book",
                "workspace",
            ],
            "balcony": ["balcony", "terrace", "outdoor", "patio", "veranda", "deck"],
            "garden": ["garden", "outdoor", "plant", "flower", "lawn", "landscape"],
        }

        self.style_keywords = {
            "modern": ["modern", "contemporary", "minimalist", "sleek", "clean"],
            "traditional": ["traditional", "classic", "vintage", "antique", "heritage"],
            "bohemian": ["bohemian", "boho", "eclectic", "vibrant", "colorful"],
            "scandinavian": ["scandinavian", "scandi", "nordic", "hygge", "cozy"],
            "industrial": ["industrial", "urban", "exposed", "metal", "concrete"],
            "rustic": ["rustic", "farmhouse", "country", "wooden", "natural"],
        }

        self.material_keywords = {
            "wood": ["wood", "wooden", "oak", "pine", "teak", "mahogany", "bamboo"],
            "metal": ["metal", "steel", "iron", "brass", "copper", "aluminum"],
            "fabric": [
                "fabric",
                "textile",
                "cotton",
                "linen",
                "silk",
                "velvet",
                "leather",
            ],
            "glass": ["glass", "crystal", "mirror", "transparent"],
            "stone": ["stone", "marble", "granite", "limestone", "slate"],
            "ceramic": ["ceramic", "tile", "porcelain", "pottery"],
            "plastic": ["plastic", "acrylic", "vinyl", "pvc"],
        }

        self.budget_keywords = {
            "budget": [
                "budget",
                "affordable",
                "cheap",
                "inexpensive",
                "low-cost",
                "economical",
            ],
            "luxury": [
                "luxury",
                "premium",
                "high-end",
                "expensive",
                "deluxe",
                "opulent",
            ],
            "mid_range": ["mid-range", "moderate", "reasonable", "standard"],
        }

        self.diy_keywords = [
            "diy",
            "do it yourself",
            "handmade",
            "craft",
            "build",
            "make",
            "create",
        ]
        self.seasonal_keywords = [
            "spring",
            "summer",
            "autumn",
            "winter",
            "seasonal",
            "holiday",
            "festive",
        ]
        self.maintenance_keywords = [
            "maintenance",
            "care",
            "clean",
            "maintain",
            "durable",
            "long-lasting",
        ]

    def load_quality_report(self):
        """Load quality assessment report"""
        logger.info(f"Loading quality report from {self.quality_report_path}")

        with open(self.quality_report_path, "r") as f:
            self.quality_data = json.load(f)

        logger.info(
            f"Loaded quality data for {self.quality_data['summary']['total_files']} files"
        )

    def resolve_file_path(self, path_str: str) -> Path:
        """Resolve a path from the report to an actual file under blog_dir.
        Handles entries that already include 'backend/data/blogs/' by stripping the prefix.
        """
        p = Path(path_str)
        if p.is_absolute():
            return p
        s = str(path_str).replace("\\", "/")
        prefix = "backend/data/blogs/"
        idx = s.lower().find(prefix)
        if idx != -1:
            s = s[idx + len(prefix) :]
        return self.blog_dir / s

    def extract_metadata(self, content: str) -> Dict[str, Any]:
        """Extract domain-specific metadata from blog content"""
        content_lower = content.lower()

        # Extract room types
        room_types = []
        for room, keywords in self.room_keywords.items():
            if any(keyword in content_lower for keyword in keywords):
                room_types.append(room)

        # Extract styles
        styles = []
        for style, keywords in self.style_keywords.items():
            if any(keyword in content_lower for keyword in keywords):
                styles.append(style)

        # Extract materials
        materials = []
        for material, keywords in self.material_keywords.items():
            if any(keyword in content_lower for keyword in keywords):
                materials.append(material)

        # Extract budget indicators
        budget_indicators = []
        for budget, keywords in self.budget_keywords.items():
            if any(keyword in content_lower for keyword in keywords):
                budget_indicators.append(budget)

        # Extract other indicators
        diy_indicators = any(keyword in content_lower for keyword in self.diy_keywords)
        seasonal_indicators = any(
            keyword in content_lower for keyword in self.seasonal_keywords
        )
        maintenance_indicators = any(
            keyword in content_lower for keyword in self.maintenance_keywords
        )

        return {
            "room_types": room_types,
            "styles": styles,
            "materials": materials,
            "budget_indicators": budget_indicators,
            "diy_indicators": diy_indicators,
            "seasonal_indicators": seasonal_indicators,
            "maintenance_indicators": maintenance_indicators,
        }

    def extract_headings(self, content: str) -> List[Dict[str, str]]:
        """Extract heading hierarchy from markdown content"""
        headings = []
        lines = content.split("\n")

        for i, line in enumerate(lines):
            # Match markdown headings (# ## ###)
            heading_match = re.match(r"^(#{1,6})\s+(.+)$", line.strip())
            if heading_match:
                level = len(heading_match.group(1))
                text = heading_match.group(2).strip()
                anchor = self.generate_anchor(text)
                headings.append(
                    {"level": level, "text": text, "anchor": anchor, "line_number": i}
                )

        return headings

    def generate_anchor(self, text: str) -> str:
        """Generate URL-friendly anchor from heading text"""
        # Convert to lowercase and replace spaces/special chars with hyphens
        anchor = re.sub(r"[^\w\s-]", "", text.lower())
        anchor = re.sub(r"[-\s]+", "-", anchor)
        return anchor.strip("-")

    def chunk_by_headings(
        self, content: str, headings: List[Dict[str, str]], file_path: str
    ) -> List[Dict[str, Any]]:
        """Create chunks based on heading structure"""
        chunks = []
        lines = content.split("\n")

        # Add document start as implicit heading
        headings_with_start = [
            {
                "level": 0,
                "text": "Introduction",
                "anchor": "introduction",
                "line_number": 0,
            }
        ] + headings

        for i, heading in enumerate(headings_with_start):
            start_line = heading["line_number"]

            # Find end line (next heading or end of document)
            if i + 1 < len(headings_with_start):
                end_line = headings_with_start[i + 1]["line_number"]
            else:
                end_line = len(lines)

            # Extract chunk content
            chunk_lines = lines[start_line:end_line]
            chunk_text = "\n".join(chunk_lines).strip()

            # Skip very short chunks unless they contain important info
            if len(chunk_text.split()) < 50 and not any(
                keyword in chunk_text.lower()
                for keyword in ["tip", "note", "important", "warning"]
            ):
                continue

            # Create heading path
            heading_path = self.build_heading_path(heading, headings_with_start[:i])

            # Generate chunk ID
            chunk_id = f"{Path(file_path).stem}_{heading['anchor']}_{i}"

            chunk = {
                "chunk_id": chunk_id,
                "doc_id": str(file_path),
                "title": heading["text"],
                "heading_path": heading_path,
                "anchor": heading["anchor"],
                "chunk_text": chunk_text,
                "token_count": len(chunk_text.split()),
                "line_start": start_line,
                "line_end": end_line - 1,
            }

            chunks.append(chunk)

        return chunks

    def build_heading_path(
        self, current_heading: Dict[str, str], previous_headings: List[Dict[str, str]]
    ) -> List[str]:
        """Build hierarchical path to current heading"""
        path = []
        current_level = current_heading["level"]

        # Find parent headings (higher level, most recent)
        for heading in reversed(previous_headings):
            if heading["level"] < current_level:
                path.insert(0, heading["text"])
                current_level = heading["level"]

        path.append(current_heading["text"])
        return path

    def process_blog_file(self, file_path: Path) -> Optional[Dict[str, Any]]:
        """Process a single blog file"""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            # Extract title (first H1 or filename)
            title_match = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
            title = (
                title_match.group(1)
                if title_match
                else file_path.stem.replace("_", " ").title()
            )

            # Extract headings
            headings = self.extract_headings(content)

            # Extract metadata
            metadata = self.extract_metadata(content)

            # Calculate basic stats
            word_count = len(content.split())
            image_count = len(re.findall(r"!\[.*?\]\(.*?\)", content))
            list_count = len(re.findall(r"^\s*[-*+]\s+", content, re.MULTILINE))

            # Calculate actionable score (presence of actionable content)
            actionable_indicators = [
                "how to",
                "step",
                "guide",
                "tip",
                "trick",
                "idea",
                "way to",
                "method",
            ]
            actionable_score = sum(
                1 for indicator in actionable_indicators if indicator in content.lower()
            )

            # Determine quality band
            quality_score = (
                self.quality_data.get("quality_scores", [])[
                    self.curation_stats.get("processed_files", 0)
                ]
                if "quality_scores" in self.quality_data
                else 50
            )
            quality_band = (
                "high"
                if quality_score >= 70
                else "medium" if quality_score >= 40 else "low"
            )

            blog_data = {
                "file_path": str(file_path),
                "title": title,
                "headings": headings,
                "metadata": metadata,
                "stats": {
                    "word_count": word_count,
                    "image_count": image_count,
                    "list_count": list_count,
                    "actionable_score": actionable_score,
                },
                "quality_score": quality_score,
                "quality_band": quality_band,
                "content": content,
            }

            return blog_data

        except Exception as e:
            logger.error(f"Error processing {file_path}: {e}")
            return None

    def curate_blogs(self):
        """Curate blogs based on quality scores"""
        logger.info("Starting blog curation")

        # Load quality report
        self.load_quality_report()

        # Get high and medium quality files
        high_quality_files = self.quality_data["recommendations"]["high_quality"]
        medium_quality_files = self.quality_data["recommendations"]["medium_quality"]

        # Normalize and resolve paths
        all_quality_files = high_quality_files + medium_quality_files
        file_paths = [self.resolve_file_path(p) for p in all_quality_files]

        # Process files
        self.curated_blogs = []
        self.curation_stats = {
            "total_files": len(file_paths),
            "processed_files": 0,
            "successful_files": 0,
            "failed_files": 0,
            "high_quality_count": 0,
            "medium_quality_count": 0,
        }

        for file_path in file_paths:
            if file_path.exists():
                blog_data = self.process_blog_file(file_path)
                if blog_data:
                    self.curated_blogs.append(blog_data)
                    self.curation_stats["successful_files"] += 1

                    if blog_data["quality_band"] == "high":
                        self.curation_stats["high_quality_count"] += 1
                    else:
                        self.curation_stats["medium_quality_count"] += 1
                else:
                    self.curation_stats["failed_files"] += 1

                self.curation_stats["processed_files"] += 1
            else:
                logger.warning(f"File not found: {file_path}")
                self.curation_stats["failed_files"] += 1

        logger.info(
            f"Curation completed: {self.curation_stats['successful_files']} successful, {self.curation_stats['failed_files']} failed"
        )

    def create_chunks(self):
        """Create chunks from curated blogs"""
        logger.info("Creating chunks from curated blogs")

        self.chunks = []
        chunk_stats = {
            "total_chunks": 0,
            "chunks_by_quality": {"high": 0, "medium": 0},
            "chunks_by_size": {"small": 0, "medium": 0, "large": 0},
            "duplicate_chunks": 0,
        }

        chunk_hashes = set()

        for blog in self.curated_blogs:
            # Create chunks for this blog
            blog_chunks = self.chunk_by_headings(
                blog["content"], blog["headings"], blog["file_path"]
            )

            for chunk in blog_chunks:
                # Add blog metadata to chunk
                chunk.update(
                    {
                        "quality_score": blog["quality_score"],
                        "quality_band": blog["quality_band"],
                        "domain_metadata": blog["metadata"],
                    }
                )

                # Check for duplicates
                chunk_hash = hashlib.md5(chunk["chunk_text"].encode()).hexdigest()
                if chunk_hash in chunk_hashes:
                    chunk_stats["duplicate_chunks"] += 1
                    continue

                chunk_hashes.add(chunk_hash)
                self.chunks.append(chunk)
                chunk_stats["total_chunks"] += 1
                chunk_stats["chunks_by_quality"][chunk["quality_band"]] += 1

                # Categorize by size
                token_count = chunk["token_count"]
                if token_count < 100:
                    chunk_stats["chunks_by_size"]["small"] += 1
                elif token_count < 300:
                    chunk_stats["chunks_by_size"]["medium"] += 1
                else:
                    chunk_stats["chunks_by_size"]["large"] += 1

        self.curation_stats["chunk_stats"] = chunk_stats
        logger.info(
            f"Created {chunk_stats['total_chunks']} chunks ({chunk_stats['duplicate_chunks']} duplicates removed)"
        )

    def save_artifacts(self, output_dir: str):
        """Save curated blogs and chunks"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        # Save curated blogs
        blogs_path = output_path / "curated_blogs.json"
        with open(blogs_path, "w", encoding="utf-8") as f:
            json.dump(self.curated_blogs, f, indent=2, ensure_ascii=False)
        logger.info(f"Curated blogs saved to: {blogs_path}")

        # Save chunks
        chunks_path = output_path / "blog_chunks.json"
        with open(chunks_path, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, indent=2, ensure_ascii=False)
        logger.info(f"Blog chunks saved to: {chunks_path}")

        # Save curation report
        report_path = output_path / "curation_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(self.curation_stats, f, indent=2)
        logger.info(f"Curation report saved to: {report_path}")

        return blogs_path, chunks_path, report_path


def main():
    """Main execution function"""
    blog_dir = "data/blogs"
    quality_report_path = "reports/blog_analysis_report.json"
    output_dir = "data/artifacts"

    logger.info("Starting blog curation and chunking")

    # Initialize curator
    curator = BlogCurator(blog_dir, quality_report_path)

    # Curate blogs
    curator.curate_blogs()

    # Create chunks
    curator.create_chunks()

    # Save artifacts
    blogs_path, chunks_path, report_path = curator.save_artifacts(output_dir)

    # Print summary
    print("\n" + "=" * 60)
    print("BLOG CURATION AND CHUNKING SUMMARY")
    print("=" * 60)
    print(f"Total files processed: {curator.curation_stats['total_files']}")
    print(f"Successful files: {curator.curation_stats['successful_files']}")
    print(f"Failed files: {curator.curation_stats['failed_files']}")
    print(f"High quality blogs: {curator.curation_stats['high_quality_count']}")
    print(f"Medium quality blogs: {curator.curation_stats['medium_quality_count']}")
    print(
        f"Total chunks created: {curator.curation_stats['chunk_stats']['total_chunks']}"
    )
    print(
        f"Duplicate chunks removed: {curator.curation_stats['chunk_stats']['duplicate_chunks']}"
    )
    print(
        f"Chunks by quality - High: {curator.curation_stats['chunk_stats']['chunks_by_quality']['high']}, Medium: {curator.curation_stats['chunk_stats']['chunks_by_quality']['medium']}"
    )
    print("=" * 60)
    print(f"Curated blogs: {blogs_path}")
    print(f"Blog chunks: {chunks_path}")
    print(f"Curation report: {report_path}")


if __name__ == "__main__":
    main()
