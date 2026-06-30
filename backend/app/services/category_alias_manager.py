from __future__ import annotations

import yaml
from typing import Dict, List, Any
from pathlib import Path

from app.config import get_settings


class CategoryAliasManager:
    """Manages category aliases for domain-agnostic product retrieval."""

    def __init__(self):
        self.settings = get_settings()
        self._aliases: Dict[str, List[str]] = {}
        self._load_aliases()

    def _load_aliases(self) -> None:
        """Load category aliases from domain config."""
        try:
            # Path: backend/app/services/category_alias_manager.py -> backend/domains/home_decor/
            domain_path = Path(__file__).parent.parent / "domains" / self.settings.domain
            aliases_file = domain_path / "category_aliases.yaml"

            if aliases_file.exists():
                with open(aliases_file, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)
                    self._aliases = data.get("category_aliases", {})
            else:
                # Fallback to empty aliases
                self._aliases = {}
        except Exception:
            self._aliases = {}

    def get_available_categories(self) -> List[str]:
        """Get list of all available category names."""
        return list(self._aliases.keys())

    def expand_category(self, category: str) -> List[str]:
        """Expand user category to actual collection categories."""
        category_lower = category.lower().strip()
        return self._aliases.get(category_lower, [category_lower])

    def get_category_examples(self) -> str:
        """Get formatted string of available categories for LLM prompts."""
        available = [cat for cat, subcats in self._aliases.items() if subcats]
        return ", ".join(available)

    def is_category_available(self, category: str) -> bool:
        """Check if a category has available products."""
        category_lower = category.lower().strip()
        return bool(self._aliases.get(category_lower, []))

    def get_room_categories(self, room: str) -> List[str]:
        """Get relevant categories for a specific room."""
        room_lower = room.lower().strip()

        # Room-specific category mapping
        room_mappings = {
            "bathroom": ["bath", "bathroom", "faucets", "shower"],
            "living room": ["furniture", "sofas", "tables", "lights", "rugs"],
            "bedroom": ["furniture", "beds", "storage", "lamps"],
            "kitchen": ["furniture", "tables", "chairs", "lights"],
            "dining room": ["furniture", "tables", "chairs", "lights"],
        }

        relevant_categories = room_mappings.get(room_lower, [])
        expanded_categories = []

        for cat in relevant_categories:
            expanded_categories.extend(self.expand_category(cat))

        return expanded_categories
