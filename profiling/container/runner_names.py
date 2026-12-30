"""Which names of the installed engines a runner uses that this image does not have.

A runner imports its engine inside its functions, so loading the module proves
nothing about them: a function the engine renamed fails only on a GPU. This
reads the runner's source instead. From the registered function it follows every
function of `profiling.runners` that is named on the way, and checks, for a
package this image installs,

- each imported module and name,
- each `module.attribute`,
- the arguments of each direct call against the function's signature.

It cannot follow a method of an object, and a name that its own module binds
only under a condition (no GPU at build time) counts as present.
"""

from __future__ import annotations

import ast
import functools
import importlib
import importlib.util
import inspect
import types
from collections.abc import Iterator

RUNNERS = "profiling.runners"
# Ours, or not an engine: these do not change with the image.
_NOT_CHECKED = {"profiling", "launcher", "gpu", "reference_engines", "alignment"}


class _Source:
    """One runner module: its top-level definitions and its imports by local name."""

    def __init__(self, module_name: str) -> None:
        spec = importlib.util.find_spec(module_name)
        if spec is None or spec.origin is None:
            raise ModuleNotFoundError(module_name)
        self.package = spec.parent or ""
        with open(spec.origin, encoding="utf-8") as file:
            tree = ast.parse(file.read())
        self.definitions = {
            node.name: node
            for node in tree.body
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
        }
        self.module_level = [node for node in tree.body if node not in self.definitions.values()]
        self.optional = set(_nodes_with_fallback(tree))
        self.guarded = {
            node.args[1].value
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("hasattr", "getattr")
            and len(node.args) > 1
            and isinstance(node.args[1], ast.Constant)
        }
        # local name -> (module, name in it, or None for the module itself)
        self.imports: dict[str, tuple[str, str | None]] = {}
        for node in ast.walk(tree):
            for module, name, local in self.imported(node):
                self.imports[local] = (module, name)

    def imported(self, node: ast.AST) -> Iterator[tuple[str, str | None, str]]:
        """(module, name, local name) of an import statement."""
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, None, alias.asname or alias.name
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                module = importlib.util.resolve_name("." * node.level + module, self.package)
            for alias in node.names:
                yield module, alias.name, alias.asname or alias.name


def _nodes_with_fallback(tree: ast.AST) -> Iterator[ast.AST]:
    """Nodes in a `try` that goes on without them when the import fails."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try):
            continue
        for handler in node.handlers:
            caught = (
                {n.id for n in ast.walk(handler.type) if isinstance(n, ast.Name)}
                if handler.type
                else {"Exception"}
            )
            handles = caught & {"ImportError", "ModuleNotFoundError", "AttributeError", "Exception"}
            if handles and not any(isinstance(n, ast.Raise) for n in ast.walk(handler)):
                for statement in node.body:
                    yield from ast.walk(statement)


_source = functools.cache(_Source)


@functools.cache
def _bound_names(module: types.ModuleType) -> frozenset[str]:
    """Every name the module's source binds, under a condition or not."""
    try:
        tree = ast.parse(inspect.getsource(module))
    except (OSError, TypeError, SyntaxError):
        return frozenset()
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, ast.alias):
            names.add(node.asname or node.name)
    return frozenset(names)


@functools.cache
def _installed(package: str) -> bool:
    return importlib.util.find_spec(package) is not None


@functools.cache
def _resolve(module: str, name: str | None) -> tuple[object | None, str | None]:
    """(the object, None), (None, why it is missing), or (None, None): cannot tell."""
    package = module.split(".")[0]
    if package in _NOT_CHECKED or not _installed(package):
        return None, None
    try:
        loaded = importlib.import_module(module)
    except ModuleNotFoundError as error:
        # Another package's absence is that package's matter, not this name's.
        ours = error.name is not None and (
            module == error.name or module.startswith(f"{error.name}.")
        )
        return None, f"no module {module}" if ours else None
    except Exception:  # needs a GPU or its driver
        return None, None
    if name is None:
        return loaded, None
    if hasattr(loaded, name):
        return getattr(loaded, name), None
    try:
        return importlib.import_module(f"{module}.{name}"), None
    except ModuleNotFoundError:
        return None, None if name in _bound_names(loaded) else f"{module} has no {name}"
    except Exception:
        return None, None


def _call_error(function: object, call: ast.Call) -> str | None:
    """Why the signature refuses the call's arguments."""
    unpacks = any(isinstance(a, ast.Starred) for a in call.args) or any(
        k.arg is None for k in call.keywords
    )
    if unpacks or not callable(function):
        return None
    # torch wraps its operators; their Python signatures say nothing.
    if str(getattr(function, "__module__", "")).split(".")[0] == "torch":
        return None
    try:
        signature = inspect.signature(function)
    # NameError: a msgspec struct evaluates its annotations here, and they may name
    # types its module imports only for the type checker.
    except (TypeError, ValueError, NameError):
        return None
    try:
        signature.bind(*call.args, **{k.arg: k.value for k in call.keywords if k.arg})
    except TypeError as error:
        return str(error)
    return None


def missing_names(module_name: str, function_name: str) -> list[str]:
    """What the runner `module_name.function_name` uses that its engine does not have."""
    missing: dict[str, None] = {}
    seen: set[tuple[str, str]] = set()
    todo: list[tuple[str, str]] = [(module_name, function_name)]

    def check(source: _Source, where: str, node: ast.AST) -> None:
        if node in source.optional:
            return
        for module, name, _ in source.imported(node):
            if module.startswith(RUNNERS):
                continue
            _, problem = _resolve(module, name)
            if problem:
                missing[f"{where}: {problem}"] = None
        if isinstance(node, ast.Name):
            todo.append((where, node.id))
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            module, name = source.imports.get(node.value.id, ("", None))
            if f"{module}.{name}".startswith(RUNNERS):
                todo.append((f"{module}.{name}", node.attr))
                return
            owner = _resolve(module, name)[0] if module else None
            if (
                isinstance(owner, types.ModuleType)
                and node.attr not in source.guarded
                and not hasattr(owner, node.attr)
            ):
                _, problem = _resolve(owner.__name__, node.attr)
                if problem:
                    missing[f"{where}: {problem}"] = None
        elif isinstance(node, ast.Call):
            called = None
            if isinstance(node.func, ast.Name) and node.func.id in source.imports:
                called = _resolve(*source.imports[node.func.id])[0]
            elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id in source.imports:
                    owner = _resolve(*source.imports[node.func.value.id])[0]
                    called = (
                        getattr(owner, node.func.attr, None)
                        if isinstance(owner, types.ModuleType)
                        else None
                    )
            problem = _call_error(called, node) if called is not None else None
            if problem:
                missing[f"{where}:{node.lineno}: {ast.unparse(node.func)}(): {problem}"] = None

    while todo:
        module, name = todo.pop()
        if (module, name) in seen:
            continue
        seen.add((module, name))
        try:
            source = _source(module)
        except ModuleNotFoundError:
            continue
        if (module, "") not in seen:
            seen.add((module, ""))
            for statement in source.module_level:
                for node in ast.walk(statement):
                    check(source, module, node)
        if name in source.definitions:
            for node in ast.walk(source.definitions[name]):
                check(source, module, node)
        elif name in source.imports and source.imports[name][0].startswith(RUNNERS):
            imported_module, imported_name = source.imports[name]
            todo.append((imported_module, imported_name or ""))
    return list(missing)
