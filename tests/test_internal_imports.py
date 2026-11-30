"""Every import of a repo package resolves to a module and name that exist (read from the AST, nothing imported)."""
from __future__ import annotations

import ast
import os
import pathlib
import sys


def _repo_root() -> pathlib.Path:
    for parent in pathlib.Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "raag").is_dir():
            return parent
    raise RuntimeError("repo root not found (looked for pyproject.toml + raag/)")


ROOT = _repo_root()
OURS = {"scripts", "raag", "analysis", "config", "real_robot"}
SKIP = {"third_party", ".git", "__pycache__", "outputs", "node_modules", "viz", "requirements"}


def _resolve(dotted: str) -> tuple[str, pathlib.Path] | None:
    """('module', file) | ('package', dir) | None."""
    parts = dotted.split(".")
    f = ROOT.joinpath(*parts).with_suffix(".py")
    if f.is_file():
        return "module", f
    d = ROOT.joinpath(*parts)
    if (d / "__init__.py").is_file():
        return "package", d
    return None


def _toplevel_names(f: pathlib.Path) -> set[str]:
    """Names a module binds at import time — defs, classes, assignments, and its own imports."""
    try:
        tree = ast.parse(f.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return set()
    out: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(node.name)
        elif isinstance(node, ast.Assign):
            out.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            out.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom, ast.Try)):
            for sub in ast.walk(node):
                if isinstance(sub, (ast.Import, ast.ImportFrom)):
                    out.update(a.asname or a.name.split(".")[0] for a in sub.names)
    return out


def _python_files() -> list[pathlib.Path]:
    files = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames
                       if d not in SKIP and not d.startswith(".venv") and not d.startswith(".")]
        files += [pathlib.Path(dirpath) / f for f in filenames if f.endswith(".py")]
    return files


def find_broken_imports() -> list[str]:
    """One message per unresolvable internal import."""
    broken: list[str] = []
    for path in _python_files():
        rel = str(path.relative_to(ROOT)).replace(os.sep, "/")
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError as e:
            broken.append(f"{rel}: SyntaxError: {e}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in OURS and _resolve(alias.name) is None:
                        broken.append(f"{rel}: import {alias.name} -> no such module")
            elif isinstance(node, ast.ImportFrom):
                if node.level or not node.module or node.module.split(".")[0] not in OURS:
                    continue
                target = _resolve(node.module)
                if target is None:
                    broken.append(f"{rel}: from {node.module} import ... -> no such module")
                    continue
                kind, where = target
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    if kind == "module":
                        if alias.name not in _toplevel_names(where):
                            broken.append(f"{rel}: from {node.module} import {alias.name} -> undefined")
                    elif (_resolve(f"{node.module}.{alias.name}") is None
                          and alias.name not in _toplevel_names(where / "__init__.py")):
                        broken.append(f"{rel}: from {node.module} import {alias.name} "
                                      "-> not a submodule and not re-exported")
    return broken


def test_internal_imports_resolve():
    broken = find_broken_imports()
    assert not broken, "unresolvable internal imports:\n  " + "\n  ".join(broken)


if __name__ == "__main__":
    problems = find_broken_imports()
    print(f"scanned {len(_python_files())} files under {ROOT}")
    if problems:
        print(f"\n{len(problems)} unresolvable internal imports:")
        for p in problems:
            print(f"  {p}")
        sys.exit(1)
    print("all internal imports resolve")
