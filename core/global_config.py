"""
Utility helpers for loading shared configuration defaults used across the project.
"""

from functools import lru_cache
from typing import Any, Dict, List, Mapping, Optional

from core.GlobalParameter import GlobalParameter

__all__ = [
    "load_global_config",
    "get_global_section",
    "merge_with_global_section",
    "dbm_to_watt",
    "get_default_service_categories",
    "get_service_sizes",
]


@lru_cache(maxsize=1)
def load_global_config() -> Dict[str, Any]:
    """Return composed configuration from GlobalParameter (cached)."""
    return GlobalParameter.get_config()


def get_global_section(section: str, default: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Retrieve a subsection from GlobalParameter."""
    return GlobalParameter.get_global_section(section, default)


def merge_with_global_section(section: str, overrides: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Merge overrides with GlobalParameter section."""
    return GlobalParameter.merge_with_global_section(section, overrides)


def dbm_to_watt(dbm: float) -> float:
    """Convert a power value from dBm to watts."""
    return GlobalParameter.dbm_to_watt(dbm)


def get_default_service_categories() -> List[str]:
    """Return the default service category list defined in the global configuration."""
    return GlobalParameter.get_default_service_categories()


def get_service_sizes() -> Dict[str, float]:
    """Return a mapping of service category to its configured cache size footprint."""
    return GlobalParameter.get_service_sizes()
