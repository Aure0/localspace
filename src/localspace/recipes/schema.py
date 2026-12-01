"""Strict Pydantic v2 schema for declarative LocalSpace YAML recipes."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from localspace.paths import validate_space_id

CategoryType = Literal[
    "llm",
    "image",
    "vision",
    "video",
    "speech",
    "audio",
    "3d",
    "ocr",
    "agents",
]


class RequirementsSpec(BaseModel):
    min_vram_gb: float = 0.0
    recommended_vram_gb: float = 4.0
    min_ram_gb: float = 4.0
    disk_gb: float = 2.0
    cpu_supported: bool = True
    cpu_fast: bool = False
    platforms: list[Literal["linux", "windows", "macos"]] = Field(
        default_factory=lambda: ["linux", "windows"]
    )
    system_tools: list[str] = Field(default_factory=lambda: ["uv"])


class PatchRule(BaseModel):
    """Declarative zero-error patch applied to cloned repositories before installation."""

    description: str = ""
    kind: Literal["replace_text", "regex_replace", "write_file", "strip_requirement"] = "replace_text"
    target: str
    pattern: str | None = None
    replacement: str = ""
    content: str | None = None
    only_if_backend: Literal["cuda", "cpu"] | None = None


class GitHubReleaseSpec(BaseModel):
    """Prebuilt native binary release installation (archives like llama.cpp or single binaries like koboldcpp)."""

    repo: str
    release_tag_regex: str = r".*"
    binary_name: str
    supports_cuda_runtime: bool = True
    single_binary: bool = False
    asset_patterns: dict[str, str] = Field(default_factory=dict)


class InstallSpec(BaseModel):
    strategy: Literal["python_git", "python_pkg", "github_release"] = "python_pkg"
    python_version: str = "3.11"
    git_repo: str | None = None
    git_ref: str | None = None
    git_submodules: bool = False
    torch_required: bool = False
    torch_packages: list[str] = Field(default_factory=lambda: ["torch", "torchvision", "torchaudio"])
    torch_version_spec: str | None = None
    onnxruntime_required: bool = False
    requirements_files: list[str] = Field(default_factory=list)
    extra_packages: list[str] = Field(default_factory=list)
    skip_packages: list[str] = Field(default_factory=list)
    editable_no_deps: bool = False
    patches: list[PatchRule] = Field(default_factory=list)
    bundled_runner: str | None = None
    github_release: GitHubReleaseSpec | None = None
    verify_command: list[str] = Field(default_factory=list)
    post_install_notes: str | None = None


class ModelSpec(BaseModel):
    id: str
    name: str
    source: Literal["huggingface", "url"] = "huggingface"
    repo_id: str | None = None
    filename: str | None = None
    allow_patterns: list[str] = Field(default_factory=list)
    url: str | None = None
    dest_subdir: str | None = None
    size_gb: float = 0.5
    min_vram_gb: float = 0.0
    min_ram_gb: float = 4.0
    default_for_tiers: list[str] = Field(default_factory=list)
    description: str = ""


class InputFieldSpec(BaseModel):
    name: str
    label: str
    type: Literal["text", "textarea", "file", "select", "number", "bool"] = "text"
    default: Any = ""
    placeholder: str = ""
    options: list[str] = Field(default_factory=list)
    required: bool = False
    flag: str | None = None
    help: str = ""


class LaunchModeSpec(BaseModel):
    kind: Literal["webui", "native_runner", "native_chat"] = "webui"
    label: str = "Launch"
    description: str = ""
    command: list[str] = Field(default_factory=list)
    working_dir: Literal["repo", "space", "outputs"] = "space"
    default_port: int | None = None
    ready_pattern: str | None = None
    health_path: str = "/"
    inputs: list[InputFieldSpec] = Field(default_factory=list)
    output_type: Literal["text", "image", "audio", "mesh", "files"] = "text"


class LaunchSpec(BaseModel):
    default_mode: str = "webui"
    modes: dict[str, LaunchModeSpec] = Field(default_factory=dict)
    tier_args: dict[str, list[str]] = Field(default_factory=dict)
    env: dict[str, str] = Field(default_factory=dict)


class Recipe(BaseModel):
    """Complete declarative manifest for an open-source Local AI Space."""

    id: str
    name: str
    tagline: str
    description: str
    category: CategoryType
    icon: str = "✦"
    tags: list[str] = Field(default_factory=list)
    homepage: str = ""
    repo_url: str = ""
    license: str = "Open Source"
    requirements: RequirementsSpec = Field(default_factory=RequirementsSpec)
    install: InstallSpec = Field(default_factory=InstallSpec)
    models: list[ModelSpec] = Field(default_factory=list)
    launch: LaunchSpec = Field(default_factory=LaunchSpec)
    source_path: str | None = None
    is_custom: bool = False

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        return validate_space_id(value)
