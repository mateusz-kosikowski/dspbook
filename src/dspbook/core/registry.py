"""Plugin registry.

Built-in plugins register themselves with ``@register`` when their module is
imported. Plugins from elsewhere are found in three ways:

* installed packages: the ``dspbook.plugins`` entry-point group (an entry
  point may name a plugin class or a module whose import registers plugins);
* plain files: ``load_plugin_file("my_effect.py")`` or the CLI option
  ``--plugins my_effect.py``;
* the ``DSPBOOK_PLUGINS`` environment variable: a list of such files
  separated by ``os.pathsep`` (``:`` on macOS/Linux, ``;`` on Windows).

A third-party plugin that fails to load produces a warning naming its
package and never breaks the built-in plugins.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import os
import sys
import traceback
import warnings
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

from .plugin import Plugin

ENTRY_POINT_GROUP = "dspbook.plugins"
ENV_VAR = "DSPBOOK_PLUGINS"

BUILTIN_MODULES = (
    "dspbook.plugins.generators",
    "dspbook.plugins.synth",
    "dspbook.plugins.filters",
    "dspbook.plugins.effects",
    "dspbook.plugins.dynamics",
    "dspbook.plugins.spatial",
    "dspbook.plugins.transforms",
    "dspbook.plugins.analysis",
)


class PluginError(ValueError):
    """A plugin could not be registered or loaded."""


class UnknownPluginError(LookupError):
    """No plugin with the requested name."""


_registry: dict[str, type[Plugin]] = {}
_discovered = False


def _origin(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def register(cls: type[Plugin]) -> type[Plugin]:
    """Class decorator that makes a plugin available by its ``name``.

    Re-running a cell that defines the same class (same module and qualified
    name) replaces the old definition; any other clash is an error.
    """
    if not (inspect.isclass(cls) and issubclass(cls, Plugin)):
        raise PluginError(f"{cls!r} is not a Plugin subclass")
    name = getattr(cls, "name", None)
    if not name or not isinstance(name, str):
        raise PluginError(f"{cls.__qualname__} has no 'name'")
    existing = _registry.get(name)
    if existing is not None and existing is not cls and _origin(existing) != _origin(cls):
        raise PluginError(
            f"plugin name {name!r} is already used by {_origin(existing)}; "
            f"{_origin(cls)} needs a different name"
        )
    _registry[name] = cls
    return cls


def unregister(name: str) -> None:
    _registry.pop(name, None)


def _module_name(path: Path) -> str:
    return f"dspbook_user_plugin_{abs(hash(str(path.resolve())))}"


def _line_in(path: Path, error: BaseException) -> str:
    """' (line N)': where in the plugin file the error happened, if it did."""
    if isinstance(error, SyntaxError) and error.lineno:
        return ""                                   # the message already names the line
    frames = [f for f in traceback.extract_tb(error.__traceback__)
              if Path(f.filename).resolve() == path.resolve()]
    return f" (line {frames[-1].lineno})" if frames else ""


def load_plugin_file(path: str | Path) -> list[str]:
    """Import a .py file so its ``@register`` decorators run.

    Returns the names of the plugins the file defines. Loading the same file
    again reloads it: its plugins are replaced by the new definitions and
    those no longer in the file are removed. If the file fails to load, the
    registry is put back as it was, so the previous version keeps working.
    (Plugins registered by other modules the file imports stay registered:
    those modules are imported once, like any Python import.)
    """
    path = Path(path)
    if not path.is_file():
        raise PluginError(f"plugin file {str(path)!r} does not exist")
    module_name = _module_name(path)
    before = dict(_registry)
    # The previous version's plugins leave first, so a renamed class may keep
    # its plugin name (register would see a clash otherwise).
    for n in [n for n, c in _registry.items() if c.__module__ == module_name]:
        del _registry[n]
    old_module = sys.modules.get(module_name)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None:
        _registry.update(before)
        raise PluginError(f"cannot import {str(path)!r}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        # Compiled from the source each time: the import system's bytecode
        # cache trusts the file's mtime in whole seconds and its size, and two
        # saves within a second would run the old code.
        code = compile(path.read_bytes(), str(path), "exec")
        exec(code, module.__dict__)
    except BaseException as e:                      # SystemExit from a plugin too
        _registry.clear()
        _registry.update(before)
        if old_module is not None:
            sys.modules[module_name] = old_module
        else:
            sys.modules.pop(module_name, None)
        if not isinstance(e, Exception):
            raise
        raise PluginError(f"error while loading plugin file {str(path)!r}"
                          f"{_line_in(path, e)}: {e}") from e
    new = {n for n, c in _registry.items() if before.get(n) is not c}
    return sorted(new | {n for n, c in _registry.items() if c.__module__ == module_name})


def _load_entry_points() -> None:
    for ep in entry_points(group=ENTRY_POINT_GROUP):
        package = getattr(getattr(ep, "dist", None), "name", None) or ep.value
        try:
            obj = ep.load()
            if inspect.isclass(obj) and issubclass(obj, Plugin):
                existing = _registry.get(obj.name)
                if existing is not None and _origin(existing) != _origin(obj):
                    raise PluginError(
                        f"plugin name {obj.name!r} is already used by {_origin(existing)}"
                    )
                register(obj)
        except Exception as e:  # a broken third-party plugin must not break dspbook
            warnings.warn(
                f"skipping plugin entry point {ep.name!r} from {package!r}: {e}",
                RuntimeWarning, stacklevel=3,
            )


def _load_env_files() -> None:
    for item in filter(None, os.environ.get(ENV_VAR, "").split(os.pathsep)):
        try:
            load_plugin_file(item)
        except PluginError as e:
            warnings.warn(f"{ENV_VAR}: {e}", RuntimeWarning, stacklevel=3)


def discover() -> None:
    """Load built-in, installed and environment plugins (once)."""
    global _discovered
    if _discovered:
        return
    for module in BUILTIN_MODULES:
        importlib.import_module(module)
    _load_entry_points()
    _load_env_files()
    _discovered = True


def get(name: str) -> type[Plugin]:
    discover()
    try:
        return _registry[name]
    except KeyError:
        raise UnknownPluginError(f"no plugin named {name!r}; see `dspbook list`") from None


def create(name: str, sr: int, **params: Any) -> Plugin:
    return get(name)(sr, **params)


def categories() -> list[str]:
    discover()
    return sorted({c.category for c in _registry.values()})


def available(category: str | None = None) -> list[type[Plugin]]:
    discover()
    if category is not None and category not in categories():
        raise PluginError(f"unknown category {category!r}; choose from {categories()}")
    plugins = sorted(_registry.values(), key=lambda c: (c.category, c.name))
    return [c for c in plugins if category is None or c.category == category]
