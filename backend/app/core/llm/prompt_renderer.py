from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from jinja2 import Environment, FileSystemLoader, StrictUndefined


@dataclass(frozen=True)
class PromptSpec:
    system: str
    user: str
    name: Optional[str] = None


class PromptNotFoundError(FileNotFoundError):
    pass


class PromptRenderer:
    """Loads versioned YAML prompt assets and renders with Jinja2.

    Primary domain path:
        app/domains/<domain>/prompts/<namespace>/<name>/<version>.yaml
    Fallback global path:
        backend/prompts/<namespace>/<name>/<version>.yaml
    """

    def __init__(self, prompts_root: Optional[str] = None, *, domain: Optional[str] = None) -> None:
        self._domain = domain
        # Determine candidate search roots
        fallback_root = Path(prompts_root or self._default_prompts_root())
        domain_root = self._domain_prompts_root() if self._domain else None

        search_dirs = []
        if domain_root and domain_root.exists():
            search_dirs.append(str(domain_root))
        if fallback_root.exists():
            search_dirs.append(str(fallback_root))

        if not search_dirs:
            # Neither domain nor fallback exists; raise clear error
            raise PromptNotFoundError(
                f"No prompt roots found. Checked domain={domain_root} and fallback={fallback_root}"
            )

        self._root = fallback_root  # kept for backward-compat file calculations
        self._jinja = Environment(
            loader=FileSystemLoader(search_dirs),
            undefined=StrictUndefined,
            autoescape=False,
            trim_blocks=True,
            lstrip_blocks=True,
        )

    def _default_prompts_root(self) -> str:
        return str(Path(__file__).resolve().parents[3] / "prompts")

    def _domain_prompts_root(self) -> Path:
        if not self._domain:
            return Path("/non-existent-domain-root")
        return Path(__file__).resolve().parents[2] / "domains" / str(self._domain) / "prompts"

    def load(self, namespace: str, name: str, version: str) -> PromptSpec:
        # Preferred: flat domain-scoped file (per plan): prompts/<name>.yaml
        if self._domain:
            flat_domain = self._domain_prompts_root() / f"{name}.yaml"
            if flat_domain.exists():
                selected = flat_domain
            else:
                # Legacy domain-scoped versioned path: prompts/<namespace>/<name>/<version>.yaml
                domain_path = self._domain_prompts_root() / namespace / name / f"{version}.yaml"
                if domain_path.exists():
                    selected = domain_path
                else:
                    # Global legacy path under backend/prompts
                    global_path = self._root / namespace / name / f"{version}.yaml"
                    if not global_path.exists():
                        raise PromptNotFoundError(str(flat_domain))
                    selected = global_path
        else:
            # No domain provided; use global legacy path only
            selected = self._root / namespace / name / f"{version}.yaml"
            if not selected.exists():
                raise PromptNotFoundError(str(selected))
        with selected.open("r", encoding="utf-8") as f:
            data: Dict[str, Any] = yaml.safe_load(f) or {}
        system_tmpl = str(data.get("system", "")).rstrip()
        user_tmpl = str(data.get("user", "")).rstrip()
        return PromptSpec(system=system_tmpl, user=user_tmpl, name=data.get("name"))

    def render(self, spec: PromptSpec, context: Dict[str, Any]) -> PromptSpec:
        system = self._jinja.from_string(spec.system).render(**context)
        user = self._jinja.from_string(spec.user).render(**context)
        return PromptSpec(system=system, user=user, name=spec.name)
