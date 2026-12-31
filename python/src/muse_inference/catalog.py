# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Resolve released Muse model names, aliases and checkpoint variants."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationInfo,
    field_validator,
    model_validator,
)

from .config import ReasoningEffort
from .resources import resource_path

# A .pte runs on its exported backend; a .ptn runs on any device of the native ggml engine.
MODEL_SUFFIXES = (".pte", ".ptn")
# DFlash drafts that sit next to a .ptn model, in order of preference.
DFLASH_DRAFTS = ("dflash.ptn", "dflash2.ptn")
# The engine that runs an export: "native" for a .ptn, "pte" for the platform's exported backend.
ENGINES = ("pte", "native")


def engine_of(files: list[str] | None, vision: str | None = None) -> str | None:
    """A variant's engine from its declared files, or None when it declares none. A vision package is a .ptn
    too, but not the export's model, so it never decides the engine."""
    models = [name for name in files or () if is_model(name) and name != vision]
    if not models:
        return None
    return "native" if PurePosixPath(models[0]).suffix == ".ptn" else "pte"


def is_model(name: str) -> bool:
    # A DFlash draft is a .ptn too, but it accompanies the model rather than replacing it.
    path = PurePosixPath(name)
    return path.suffix in MODEL_SUFFIXES and path.name not in DFLASH_DRAFTS


# A lowercase hex SHA-256 digest, as the catalog pins files.
SHA256_DIGEST = re.compile(r"[0-9a-f]{64}")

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
    native_kv_storage: Literal["fp16", "q4_1"] | None = None
    # False serves a variant with a vision encoder as text only unless the user asks for images.
    image: bool | None = None
    # A .ptn variant's vision package, relative to the model directory.
    vision: str | None = None
    files: list[str] | None = None
    # Optional SHA-256 per declared file; pull refuses a file whose bytes differ.
    sha256: dict[str, str] | None = None
    # The DFlash draft this variant serves with, when its folder may hold more than one.
    dflash_draft: str | None = None

    @field_validator("files")
    @classmethod
    def export_filenames(cls, value: list[str] | None, info: ValidationInfo) -> list[str] | None:
        if value is None:
            return value
        vision = info.data.get("vision")
        unique = len(value) == len(set(value))
        # A vision package is a .ptn too, but not the export's model.
        one_model = len([name for name in value if is_model(name) and name != vision]) == 1
        for name in value:
            path = PurePosixPath(name)
            # Only the vision package may live in a subdirectory. Keep snapshot paths canonical.
            if (not path.parts or path.is_absolute() or ".." in path.parts or name != str(path)
                    or "\\" in name or "\x00" in name or (name != vision and name != path.name)):
                raise ValueError("export files must stay inside the model directory; only vision may be nested")
        if not (unique and one_model):
            raise ValueError("export files must be unique filenames including exactly one .pte or .ptn")
        return value

    @model_validator(mode="after")
    def declared_digests(self):
        if self.sha256 is not None and (
            self.files is None
            or not set(self.sha256) <= set(self.files)
            or not all(isinstance(v, str) and SHA256_DIGEST.fullmatch(v) for v in self.sha256.values())
        ):
            raise ValueError("sha256 must map declared export files to lowercase SHA-256 digests")
        if self.dflash_draft is not None and (
            self.dflash_draft not in DFLASH_DRAFTS
            or not self.dflash
            or (self.files is not None and self.dflash_draft not in self.files)
        ):
            raise ValueError(f"dflash_draft must be one of {', '.join(DFLASH_DRAFTS)}, declared in files, with dflash: true")
        if self.vision is not None and (
            PurePosixPath(self.vision).suffix != ".ptn"
            or PurePosixPath(self.vision).name in DFLASH_DRAFTS
            or self.files is None
            or self.vision not in self.files
            or engine_of(self.files, self.vision) != "native"
        ):
            raise ValueError("vision must be declared in the files of a .ptn export, as a .ptn other than a DFlash draft")
        return self


class ModelSource(ModelExport):
    repo_id: str
    revision: str
    directory: str
    # Selection preference is separate from the kernels' compatibility limits.
    prefer_from_sm: int | None = Field(default=None, gt=0)
    min_sm: int | None = Field(default=None, gt=0)
    max_sm: int | None = Field(default=None, gt=0)
    # Set from the backend group; a variant's declared files must agree with it.
    engine: Literal["pte", "native"] | None = None

    @model_validator(mode="after")
    def validate_source(self):
        if self.min_sm is not None and self.max_sm is not None and self.min_sm > self.max_sm:
            raise ValueError("min_sm cannot exceed max_sm")
        declared = engine_of(self.files, self.vision)
        if self.engine is not None and declared is not None and declared != self.engine:
            raise ValueError(f"A {self.engine} variant cannot export a {'.ptn' if declared == 'native' else '.pte'}")
        return self

    def runs_on(self) -> str:
        """The engine this export needs; undeclared legacy exports are .pte."""
        return self.engine or engine_of(self.files, self.vision) or "pte"

    def sm_mismatch(self, sm: int | None) -> str | None:
        """Describe an incompatible CUDA device. Unknown hardware keeps the catalog fallback."""
        if sm is None:
            return None
        if self.min_sm is not None and sm < self.min_sm:
            return f"minimum SM{self.min_sm}"
        if self.max_sm is not None and sm > self.max_sm:
            return f"maximum SM{self.max_sm}"
        return None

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
    # One default per platform, or one per engine on that platform in catalog order.
    default_variant: str | dict[str, str | list[str]]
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
        defaults: dict[str, list[str]] = {}
        engines: set[tuple[str, str]] = set()
        variants: dict[str, dict[str, ModelSource]] = {}
        for name, group in groups.items():
            # A group serves one engine, so a platform can offer a .pte and a .ptn group side by side.
            # Variants that declare no files take the engine of those that do.
            kinds = {engine_of(source.files, source.vision) for source in group.variants.values()} - {None}
            if len(kinds) > 1:
                raise ValueError(f"Backend {name} mixes .pte and .ptn exports; give each engine its own group")
            engine = kinds.pop() if kinds else "pte"
            key = (group.platform, engine)
            if key in engines:
                raise ValueError(f"Multiple {key[1]} backends configured for {group.platform}")
            engines.add(key)
            if group.default_variant not in group.variants:
                raise ValueError(f"Unknown default variant {group.default_variant!r} for {name}")
            defaults.setdefault(group.platform, []).append(group.default_variant)
            for variant, source in group.variants.items():
                if group.platform in variants.get(variant, {}):
                    raise ValueError(f"Variant {variant!r} appears in two backends for {group.platform}")
                variants.setdefault(variant, {})[group.platform] = source.model_copy(update={"engine": engine})
        return {**data, "default_variant": defaults, "variants": variants}

    def defaults_for(self, target: str) -> list[str]:
        """The platform's default variants, one per engine, in catalog order."""
        if isinstance(self.default_variant, str):
            return [self.default_variant]
        defaults = self.default_variant.get(target)
        return [defaults] if isinstance(defaults, str) else list(defaults or [])

    def default_for(self, target: str, engines: tuple[str, ...] | set[str] = ENGINES) -> str | None:
        """The first default variant for the platform whose engine is one of these."""
        for variant in self.defaults_for(target):
            source = self.variants.get(variant, {}).get(target)
            if source is None or source.runs_on() in engines:
                return variant
        return None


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

    def efforts_for_tokenizer(self, tokenizer: str) -> list[ReasoningEffort] | None:
        """The reasoning levels of the release profiles that serve this tokenizer folder, when they agree."""
        folder = resource_path(tokenizer).resolve()
        found = {
            tuple(model.serving.reasoning_efforts)
            for model in self.models.values()
            if model.serving.tokenizer and model.serving.reasoning_efforts is not None
            and resource_path(model.serving.tokenizer).resolve() == folder
        }
        return list(found.pop()) if len(found) == 1 else None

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
