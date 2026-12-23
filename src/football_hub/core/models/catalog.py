"""Versioned model catalog loader and SHA-256 artifact verifier."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from football_hub.core.hardware.schemas import HardwareTier
from football_hub.core.security.validators import verify_sha256


DEFAULT_CATALOG_PATH = Path(__file__).resolve().parents[4] / "models" / "catalog.json"


@dataclass(frozen=True)
class ModelSpec:
    """Declarative specification for a local AI model in models/catalog.json."""

    id: str
    tier: HardwareTier
    provider: str
    model_tag: str
    role: str
    size_gb: float
    min_vram_gb: float
    min_ram_gb: float
    min_disk_gb: float
    supports_vision: bool
    supports_tool_use: bool
    sha256: str
    human_name: str
    human_description: str
    recipe: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "tier": int(self.tier),
            "provider": self.provider,
            "model_tag": self.model_tag,
            "role": self.role,
            "size_gb": self.size_gb,
            "min_vram_gb": self.min_vram_gb,
            "min_ram_gb": self.min_ram_gb,
            "min_disk_gb": self.min_disk_gb,
            "supports_vision": self.supports_vision,
            "supports_tool_use": self.supports_tool_use,
            "sha256": self.sha256,
            "human_name": self.human_name,
            "human_description": self.human_description,
            "recipe": dict(self.recipe),
        }


@dataclass(frozen=True)
class CloudFallbackSpec:
    """Declarative specification for an optional BYOK cloud provider."""

    id: str
    provider: str
    model_tag: str
    endpoint_host: str
    supports_vision: bool
    supports_tool_use: bool
    requires_privacy_gate: bool
    human_name: str
    human_description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "provider": self.provider,
            "model_tag": self.model_tag,
            "endpoint_host": self.endpoint_host,
            "supports_vision": self.supports_vision,
            "supports_tool_use": self.supports_tool_use,
            "requires_privacy_gate": self.requires_privacy_gate,
            "human_name": self.human_name,
            "human_description": self.human_description,
        }


class ModelCatalog:
    """Loads and queries models/catalog.json deterministically."""

    def __init__(
        self,
        *,
        schema_version: str,
        local_models: tuple[ModelSpec, ...],
        cloud_fallbacks: tuple[CloudFallbackSpec, ...],
    ) -> None:
        self.schema_version = schema_version
        self.local_models = local_models
        self.cloud_fallbacks = cloud_fallbacks

    @classmethod
    def load(cls, path: str | Path | None = None) -> ModelCatalog:
        catalog_path = Path(path) if path is not None else DEFAULT_CATALOG_PATH
        raw = json.loads(catalog_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "local_models" not in raw:
            raise ValueError(f"Catálogo de modelos inválido: {catalog_path}")

        local_models = tuple(
            ModelSpec(
                id=str(item["id"]),
                tier=HardwareTier(int(item["tier"])),
                provider=str(item["provider"]),
                model_tag=str(item["model_tag"]),
                role=str(item["role"]),
                size_gb=float(item["size_gb"]),
                min_vram_gb=float(item["min_vram_gb"]),
                min_ram_gb=float(item["min_ram_gb"]),
                min_disk_gb=float(item["min_disk_gb"]),
                supports_vision=bool(item.get("supports_vision", False)),
                supports_tool_use=bool(item.get("supports_tool_use", False)),
                sha256=str(item["sha256"]),
                human_name=str(item["human_name"]),
                human_description=str(item["human_description"]),
                recipe=dict(item.get("recipe", {})),
            )
            for item in raw.get("local_models", [])
        )

        cloud_fallbacks = tuple(
            CloudFallbackSpec(
                id=str(item["id"]),
                provider=str(item["provider"]),
                model_tag=str(item["model_tag"]),
                endpoint_host=str(item["endpoint_host"]),
                supports_vision=bool(item.get("supports_vision", False)),
                supports_tool_use=bool(item.get("supports_tool_use", False)),
                requires_privacy_gate=bool(item.get("requires_privacy_gate", True)),
                human_name=str(item["human_name"]),
                human_description=str(item["human_description"]),
            )
            for item in raw.get("cloud_fallbacks", [])
        )

        return cls(
            schema_version=str(raw.get("schema_version", "unknown")),
            local_models=local_models,
            cloud_fallbacks=cloud_fallbacks,
        )

    def recommend_for_tier(self, tier: HardwareTier) -> ModelSpec | None:
        """Return the highest-tier local model supported by the given hardware tier."""
        if tier == HardwareTier.TIER_0:
            return None
        eligible = [model for model in self.local_models if model.tier <= tier]
        if not eligible:
            return None
        return max(eligible, key=lambda item: int(item.tier))

    def get_by_tag(self, model_tag: str) -> ModelSpec | None:
        for model in self.local_models:
            if model.model_tag == model_tag:
                return model
        return None

    @staticmethod
    def verify_downloaded_artifact(file_path: str | Path, spec: ModelSpec) -> bool:
        """Verify a local model artifact against its catalog SHA-256 digest."""
        return verify_sha256(file_path, spec.sha256)
