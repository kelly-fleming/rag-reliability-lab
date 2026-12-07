"""Check declared metadata without building or importing the application."""

import ast
import fnmatch
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_project_metadata():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = metadata["project"]

    assert project["name"] == "rag-reliability-lab"
    assert re.fullmatch(r"\d+\.\d+\.\d+", project["version"])
    assert project["requires-python"] == ">=3.12"
    assert project["scripts"] == {"rag-lab": "rag_reliability_lab.cli:main"}
    assert metadata["build-system"]["build-backend"] == "hatchling.build"
    assert any(
        requirement.startswith("hatchling>=")
        for requirement in metadata["build-system"]["requires"]
    )
    assert metadata["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == [
        "src/rag_reliability_lab"
    ]


def test_dependencies_and_tool_configuration():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    runtime_names = {
        requirement.split(">=")[0]
        for requirement in metadata["project"]["dependencies"]
    }
    dev_names = {
        requirement.split(">=")[0]
        for requirement in metadata["dependency-groups"]["dev"]
    }

    assert {"fastapi", "uvicorn"} <= runtime_names
    assert {"pytest", "httpx", "ruff"} <= dev_names
    assert metadata["tool"]["pytest"]["ini_options"]["testpaths"] == ["tests"]
    assert metadata["tool"]["ruff"]["target-version"] == "py312"
    assert "F" in metadata["tool"]["ruff"]["lint"]["select"]
    assert metadata["tool"]["ruff"]["format"]["line-ending"] == "lf"
    assert (ROOT / ".python-version").read_text(encoding="utf-8").strip() == "3.12"
    assert "charset = utf-8" in (ROOT / ".editorconfig").read_text(encoding="utf-8")


def test_source_version_matches_distribution_metadata():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    source = ROOT / "src" / "rag_reliability_lab" / "__init__.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    versions = [
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "__version__"
            for target in node.targets
        )
    ]
    assert versions == [metadata["project"]["version"]]


def test_generated_models_and_caches_are_excluded_from_source_inventories():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    targets = metadata["tool"]["hatch"]["build"]["targets"]
    git_rules = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    docker_rules = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    for name, artifact in (
        (".rag-cache", "entry.json"),
        (".rag-models", "model.safetensors"),
    ):
        assert name + "/" in git_rules
        assert name + "/" in docker_rules
        assert "**/" + name + "/" in docker_rules
        # Synthetic inventory paths exercise exclusions without creating weights
        # or invoking a build. Cover the root and package-nested locations.
        root_artifact = name + "/" + artifact
        nested_artifact = "src/rag_reliability_lab/" + root_artifact
        assert any(
            fnmatch.fnmatchcase(root_artifact, rule)
            for rule in targets["sdist"]["exclude"]
        )
        for target in ("sdist", "wheel"):
            assert any(
                fnmatch.fnmatchcase(nested_artifact, rule)
                for rule in targets[target]["exclude"]
            )
    assert "/todos*.md" in targets["sdist"]["exclude"]
    assert "/docs/verification-log.md" in targets["sdist"]["exclude"]
    assert "/AGENTS.md" in git_rules and "/AGENTS.md" in docker_rules


def test_semantic_dependencies_are_optional_bounded_and_use_cpu_torch():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extra = metadata["project"]["optional-dependencies"]["semantic"]
    for package in (
        "sentence-transformers",
        "transformers",
        "torch",
        "numpy",
        "huggingface-hub",
    ):
        requirement = next(item for item in extra if item.startswith(package + ">="))
        assert ",<" in requirement
        assert not any(
            item.startswith(package) for item in metadata["project"]["dependencies"]
        )
        assert not any(
            item.startswith(package) for item in metadata["dependency-groups"]["dev"]
        )
    uv = metadata["tool"]["uv"]
    assert uv["sources"]["torch"] == [{"index": "pytorch-cpu", "extra": "semantic"}]
    cpu_index = next(index for index in uv["index"] if index["name"] == "pytorch-cpu")
    assert cpu_index["url"] == "https://download.pytorch.org/whl/cpu"
    assert cpu_index["explicit"] is True
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    base_stages, semantic_stage = dockerfile.split("FROM runtime AS semantic", 1)
    dependency_stage, base_stages = base_stages.split("FROM dependencies AS base", 1)
    assert "--extra semantic" not in base_stages
    assert "--no-install-project --extra semantic" in dependency_stage
    assert "uv sync --locked --no-dev --no-editable --extra semantic" in semantic_stage
    assert "--all-extras" not in dockerfile


def test_model_preparation_staging_is_excluded_from_public_inventories():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    targets = metadata["tool"]["hatch"]["build"]["targets"]
    git_rules = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    docker_rules = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert ".rag-model-*/" in git_rules
    assert ".rag-model-*/" in docker_rules
    assert "**/.rag-model-*/" in docker_rules
    for relative in (
        ".rag-model-interrupted/downloads/model.safetensors",
        ".rag-model-active/model/rag-lab-model.json",
    ):
        assert any(
            fnmatch.fnmatchcase(relative, rule) for rule in targets["sdist"]["exclude"]
        )
        for target in ("sdist", "wheel"):
            assert any(
                fnmatch.fnmatchcase("src/rag_reliability_lab/" + relative, rule)
                for rule in targets[target]["exclude"]
            )
