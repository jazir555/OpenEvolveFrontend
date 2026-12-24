import re

p = r"C:\Users\mmeadow\Documents\OpenEvolve\OpenEvolveFrontend\openevolve\gauntlets\multi_round_orchestrator.py"
s = open(p).read()

old_start = s.index("def _ensure_aliasing() -> None:")
old_end = s.index("_ensure_aliasing()", old_start)
old_func = s[old_start:old_end]
new_func = '''def _ensure_aliasing() -> None:
    _root_pkg = _CORE_GAUNTLETS.parent.parent
    try:
        import openevolve as _gp

        _paths = list(getattr(_gp, "__path__", []))
        _core_str = str(_CORE_PKG)
        _root_str = str(_root_pkg)
        if _core_str in _paths:
            _paths.remove(_core_str)
        _paths.insert(0, _core_str)
        if _root_str in _paths and _paths.index(_root_str) < 1:
            _paths.remove(_root_str)
            _paths.append(_root_str)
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
        if _core_str in _paths:
            _paths.remove(_core_str)
        _paths.insert(0, _core_str)
        try:
            _parent.__path__[:] = _paths
        except Exception:
            _parent.__path__ = _paths
    except Exception:
        pass
    _root_str = str(_root_pkg)
    _core_str = str(_CORE_PKG)
    for _name in list(sys.modules):
        if _name != "openevolve" and not _name.startswith("openevolve."):
            continue
        _mod = sys.modules.get(_name)
        if _mod is None:
            continue
        _loc = str(getattr(_mod, "__file__", "") or "")
        _paths = getattr(_mod, "__path__", None)
        if _paths is not None:
            try:
                _loc += " " + " ".join(str(x) for x in _paths)
            except Exception:
                pass
        if _root_str in _loc and _core_str not in _loc:
            try:
                del sys.modules[_name]
            except Exception:
                pass
    for _n in ("openevolve.config", "openevolve.unified", "openevolve.llm", "openevolve.prompt"):
        _m = sys.modules.get(_n)
        if _m is not None:
            _loc = str(getattr(_m, "__file__", "") or "")
            _ps = getattr(_m, "__path__", None)
            if _ps is not None:
                try:
                    _loc += " " + " ".join(str(x) for x in _ps)
                except Exception:
                    pass
            if _root_str in _loc and _core_str not in _loc:
                try:
                    del sys.modules[_n]
                except Exception:
                    pass


'''
s = s[:old_start] + new_func + s[old_end:]

old_load = '''    if _PRIVATE_NAME in sys.modules:
        core_module = sys.modules[_PRIVATE_NAME]
    else:'''
new_load = '''    _cached_private = sys.modules.get(_PRIVATE_NAME)
    if _cached_private is not None:
        _loc = str(getattr(_cached_private, "__file__", "") or "")
        if str(_CORE_GAUNTLETS) not in _loc:
            try:
                del sys.modules[_PRIVATE_NAME]
            except Exception:
                pass
            _cached_private = None
    if _PRIVATE_NAME in sys.modules:
        core_module = sys.modules[_PRIVATE_NAME]
    else:'''
assert old_load in s
s = s.replace(old_load, new_load)

open(p, "w").write(s)
print("patched multi_round")
