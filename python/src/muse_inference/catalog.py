"""Resolve released Muse model names, aliases and checkpoint variants."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator

from .config import ReasoningEffort
from .resources import resource_path

# A .pte runs on its exported backend; a .ptn runs on any device of the native ggml engine.
MODEL_SUFFIXES = (".pte", ".ptn")
# DFlash drafts that sit next to a .ptn model, in order of preference.
DFLASH_DRAFTS = ("dflash.ptn", "dflash2.ptn")


def is_model(name: str) -> bool:
    # A DFlash draft is a .ptn too, but it accompanies the model rather than replacing it.
    path = PurePosixPath(name)
    return path.suffix in MODEL_SUFFIXES and path.name not in DFLASH_DRAFTS


class ServingProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str | None = None
    tokenizer: str | None = None
    worker: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]+$")
    tool_parser: str | None = None
    reasoning_efforts: list[ReasoningEffort] | None = None


class ModelExport(ServingProfile):
    dflash: bool = False
    dflash_n_draft: int | None = Field(default=None, ge=0)
    context: int | None = Field(default=None, gt=1)
    files: list[str] | None = None

    @field_validator("files")
    @classmethod
    def export_filenames(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and (
            len(value) != len(set(value))
            or sum(is_model(name) for name in value) != 1
            or any(name != PurePosixPath(name).name or name in {"", ".", ".."} for name in value)
        ):
            raise ValueError("export files must be unique filenames including exactly one .pte or .ptn")
        return value


class ModelSource(ModelExport):
    repo_id: str
    revision: str
    directory: str

    @field_validator("directory")
    @classmethod
    def relative_directory(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("export directory must stay inside the repository")
        return value


class BackendVariants(BaseModel):
    model_config = ConfigDict(extra="forbid")

    platform: str
    default_variant: str
    variants: dict[str, ModelSource]


class ModelVersion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    serving: ServingProfile = Field(default_factory=ServingProfile)
    default_variant: str | dict[str, str]
    variants: dict[str, dict[str, ModelSource]]

    @model_validator(mode="before")
    @classmethod
    def read_backend_groups(cls, data):
        if not isinstance(data, dict) or "backends" not in data:
            return data  # Legacy catalogs group platform locations under each variant.
        if "default_variant" in data or "variants" in data:
            raise ValueError("Use either backends or top-level variants per model")
        data = data.copy()
        groups = TypeAdapter(dict[str, BackendVariants]).validate_python(data.pop("backends"))
        defaults: dict[str, str] = {}
        variants: dict[str, dict[str, ModelSource]] = {}
        for name, group in groups.items():
            if group.platform in defaults:
                raise ValueError(f"Multiple backends configured for {group.platform}")
            if group.default_variant not in group.variants:
                raise ValueError(f"Unknown default variant {group.default_variant!r} for {name}")
            defaults[group.platform] = group.default_variant
            for variant, source in group.variants.items():
                variants.setdefault(variant, {})[group.platform] = source
        return {**data, "default_variant": defaults, "variants": variants}

    def default_for(self, target: str) -> str | None:
        if isinstance(self.default_variant, str):
            return self.default_variant
        return self.default_variant.get(target)


@dataclass
class ModelCatalog:
    models: dict[str, ModelVersion]
    aliases: dict[str, str]

    def serving_ids(self) -> set[str]:
        ids = {model.serving.model_id or name for name, model in self.models.items() if model.variants}
        for model in self.models.values():
            for locations in model.variants.values():
                ids.update(source.model_id for source in locations.values() if source.model_id)
        return ids

    def resolve(self, name: str) -> str:
        canonical = self.aliases.get(name, name)
        if canonical not in self.models:
            names = ", ".join(sorted(key for key, model in self.models.items() if model.variants))
            raise ValueError(f"Unknown model {name!r}. Available models: {names}.")
        return canonical


def catalog_path() -> Path:
    # A local catalog replaces the bundled one, e.g. to try .ptn variants before a release lists them.
    override = os.environ.get("MUSE_INFERENCE_CATALOG")
    if not override:
        return resource_path("models.yaml")
    path = Path(override).expanduser()
    if not path.is_file():
        raise ValueError(f"MUSE_INFERENCE_CATALOG names a missing file: {path}")
    return path


def load_catalog() -> ModelCatalog:
    try:
        contents = yaml.safe_load(catalog_path().read_text())
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid model catalog: {error}") from error
    entries = TypeAdapter(dict[str, ModelVersion | str]).validate_python(contents)
    models = {name: entry for name, entry in entries.items() if isinstance(entry, ModelVersion)}
    aliases = {name: entry for name, entry in entries.items() if isinstance(entry, str)}
    for alias, target in aliases.items():
        if target not in models:
            raise ValueError(f"Model alias {alias!r} points to unknown model {target!r}.")
    return ModelCatalog(models, aliases)
