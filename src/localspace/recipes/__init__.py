"""Declarative recipe schema and catalog loader."""

from localspace.recipes.loader import (
    CATEGORY_META,
    get_recipe,
    import_recipe,
    load_all_recipes,
    load_recipe_file,
    load_recipe_from_text,
    scaffold_recipe,
)
from localspace.recipes.schema import (
    CategoryType,
    GitHubReleaseSpec,
    InputFieldSpec,
    InstallSpec,
    LaunchModeSpec,
    LaunchSpec,
    ModelSpec,
    PatchRule,
    Recipe,
    RequirementsSpec,
)

__all__ = [
    "CATEGORY_META",
    "CategoryType",
    "GitHubReleaseSpec",
    "InputFieldSpec",
    "InstallSpec",
    "LaunchModeSpec",
    "LaunchSpec",
    "ModelSpec",
    "PatchRule",
    "Recipe",
    "RequirementsSpec",
    "get_recipe",
    "import_recipe",
    "load_all_recipes",
    "load_recipe_file",
    "load_recipe_from_text",
    "scaffold_recipe",
]
