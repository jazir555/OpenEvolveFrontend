p = r"C:\Users\mmeadow\Documents\OpenEvolve\OpenEvolveFrontend\openevolve\gauntlets\multi_round_orchestrator.py"
s = open(p).read()

old_start = s.index("def _ensure_aliasing() -> None:")
old_end = s.index("_ensure_aliasing()", old_start)
new_func = '''def _ensure_aliasing() -> None:
    _root_pkg = _CORE_GAUNTLETS.parent.parent
    try:
        import openevolve as _gp

        _paths = list(getattr(_gp, "__path__", []))
        _core_str = str(_CORE_PKG)
        if _core_str not in _paths:
            _paths.append(_core_str)
        try:
            _gp.__path__[:] = _paths
        except Exception:
            _gp.__path__ = _paths
    except Exception:
        pass
    try:
        import openevolve.gauntlets as _parent

        _paths = list(getattr(_parent, "__path__", []))
        _core_str = str(_CORE_GAUNTLETS)
        if _core_str not in _paths:
            _paths.append(_core_str)
        try:
            _parent.__path__[:] = _paths
        except Exception:
            _parent.__path__ = _paths
    except Exception:
        pass
    try:
        import openevolve.integrations as _int

        _paths = list(getattr(_int, "__path__", []))
        _core_str = str(_CORE_PKG / "integrations")
        if _core_str not in _paths:
            _paths.append(_core_str)
        try:
            _int.__path__[:] = _paths
        except Exception:
            _int.__path__ = _paths
    except Exception:
        pass
    # Evict root-shadowed config so core config is used.
    _mod = sys.modules.get("openevolve.config")
    if _mod is not None:
        _loc = str(getattr(_mod, "__file__", "") or "")
        if str(_root_pkg) in _loc and str(_CORE_PKG) not in _loc:
            try:
                del sys.modules["openevolve.config"]
            except Exception:
                pass
    # Preload core config + deps if needed.
    def _preload(name, path):
        existing = sys.modules.get(name)
        if existing is not None:
            _loc = str(getattr(existing, "__file__", "") or "")
            _ps = getattr(existing, "__path__", None)
            if _ps is not None:
                try:
                    _loc += " " + " ".join(str(x) for x in _ps)
                except Exception:
                    pass
            if str(path) in _loc or (str(_CORE_PKG) in _loc and str(_root_pkg) not in _loc):
                return
        if not path.is_dir():
            return
        init = path / "__init__.py"
        if not init.is_file():
            return
        spec = importlib.util.spec_from_file_location(name, str(init), submodule_search_locations=[str(path)])
        if spec is None or spec.loader is None:
            return
        module = importlib.util.module_from_spec(spec)
        module.__package__ = name
        try:
            module.__path__ = [str(path)]
        except Exception:
            pass
        sys.modules[name] = module
        spec.loader.exec_module(module)

    _preload("openevolve.unified", _CORE_PKG / "unified")
    _preload("openevolve.config", _CORE_PKG / "config")
    _preload("openevolve.llm", _CORE_PKG / "llm")
    _preload("openevolve.prompt", _CORE_PKG / "prompt")


'''
s = s[:old_start] + new_func + s[old_end:]

# Remove old cached-private eviction? keep but ensure core check (already)
open(p, "w").write(s)
print("done")
