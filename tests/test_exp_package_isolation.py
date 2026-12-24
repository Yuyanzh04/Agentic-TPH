"""Contract tests verifying `exp/` layout, decoupling, and internal import integrity."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_ROOT = REPO_ROOT / "exp"
TOP_PACKAGES = {"connectors", "core_engine", "pipeline", "scripts", "exp"}


def _module_exists(mod_name: str) -> bool:
    parts = mod_name.split(".")
    p = REPO_ROOT.joinpath(*parts)
    if p.with_suffix(".py").is_file() or (p / "__init__.py").is_file():
        return True
    if len(parts) > 1:
        parent = REPO_ROOT.joinpath(*parts[:-1])
        if parent.with_suffix(".py").is_file() or (parent / "__init__.py").is_file():
            return True
    return False


def test_exp_layout_and_readme() -> None:
    assert (EXP_ROOT / "README.md").is_file()
    for subdir in ("curator", "trainer", "recommender"):
        assert (EXP_ROOT / subdir).is_dir(), f"missing exp/{subdir}/"
    assert not (EXP_ROOT / "recommender_holdout_eval.py").exists()


def test_exp_ast_and_no_broken_paths() -> None:
    py_files = [p for p in sorted(EXP_ROOT.rglob("*.py")) if "__pycache__" not in p.parts]
    assert len(py_files) >= 30
    bad_path_re = re.compile(r"\.-runtime|/dev/shm/")
    for path in py_files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        ast.parse(text, filename=rel)
        assert not bad_path_re.search(text), f"{rel} contains hardcoded or corrupted path"


def test_framework_does_not_import_exp() -> None:
    targets: list[Path] = []
    for folder in ("core_engine", "pipeline", "connectors"):
        base = REPO_ROOT / folder
        if base.is_dir():
            targets.extend(sorted(base.rglob("*.py")))
    native_cli = REPO_ROOT / "scripts" / "run_trainer_native.py"
    if native_cli.is_file():
        targets.append(native_cli)

    for path in targets:
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "exp" and not alias.name.startswith("exp."), (
                        f"{rel} imports {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "exp" and not mod.startswith("exp."), f"{rel} imports from {mod}"


def test_no_broken_internal_imports() -> None:
    broken: list[str] = []
    for folder in ("connectors", "core_engine", "pipeline", "scripts", "exp"):
        base = REPO_ROOT / folder
        if not base.is_dir():
            continue
        for py in sorted(base.rglob("*.py")):
            if "__pycache__" in py.parts:
                continue
            rel = py.relative_to(REPO_ROOT).as_posix()
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split(".")[0] in TOP_PACKAGES and not _module_exists(
                            alias.name
                        ):
                            broken.append(f"{rel}:{node.lineno} -> import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    if (
                        node.level == 0
                        and node.module
                        and node.module.split(".")[0] in TOP_PACKAGES
                        and not _module_exists(node.module)
                    ):
                        broken.append(f"{rel}:{node.lineno} -> from {node.module} import ...")
    assert not broken, "Broken internal imports detected:\n  " + "\n  ".join(broken)


def test_cpu_safe_exp_modules_import() -> None:
    modules = (
        "exp.curator.score_curator_workbook_run",
        "exp.curator.curator_benchmark_score",
        "exp.trainer.build_balanced_unseen_test",
        "exp.trainer.data.pair_identity",
        "exp.recommender.run_research_direction",
        "exp.recommender.direction_evaluation",
        "exp.recommender.run_hgb_representation_controls",
        "exp.recommender.run_hgb_attribution_controls",
        "exp.recommender.research_direction_prior",
        "exp.recommender.research_direction_rank",
        "exp.recommender.report_eval_protocol",
    )
    for mod_name in modules:
        mod = importlib.import_module(mod_name)
        assert mod is not None
