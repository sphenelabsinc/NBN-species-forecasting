"""Config loading: configs/default.yaml <- user configs (in order) <- --set overrides."""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"

# Contest targets: species folder name -> region scored for 2026.
SPECIES_REGIONS = {
    "Euplagia_quadripunctaria": "South East",
    "Fratercula_arctica": "South East",
    "Haliaeetus_albicilla": "South East",
    "Lutra_lutra": "South East",
    "Pandion_haliaetus": "Scotland",
    "Pipistrellus_pipistrellus": "South East",
    "Sciurus_vulgaris": "South East",
    "Triturus_cristatus": "South East",
    "Vipera_berus": "South East",
}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def apply_set(cfg: dict, assignment: str) -> dict:
    """Apply one `a.b.c=value` override; value is parsed as YAML (numbers, lists, ...)."""
    if "=" not in assignment:
        raise ValueError(f"--set expects key.path=value, got {assignment!r}")
    key, raw = assignment.split("=", 1)
    node = cfg
    parts = key.strip().split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = yaml.safe_load(raw)
    return cfg


def load_config(paths=(), sets=(), data_dir: str | None = None, species=None) -> dict:
    with open(DEFAULT_CONFIG) as f:
        cfg = yaml.safe_load(f)
    for p in paths:
        with open(p) as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    for s in sets:
        cfg = apply_set(cfg, s)
    if data_dir:
        cfg["data_dir"] = data_dir
    elif os.environ.get("NBN_DATA_DIR"):
        cfg["data_dir"] = os.environ["NBN_DATA_DIR"]
    if species:
        cfg["species"] = list(species)

    if cfg["species"] == "all":
        cfg["species"] = list(SPECIES_REGIONS)
    unknown = [s for s in cfg["species"] if s not in SPECIES_REGIONS]
    if unknown:
        raise ValueError(f"Unknown species {unknown}; choose from {list(SPECIES_REGIONS)}")

    # Resolve relative paths against the repo root so runs work from any cwd.
    for key in ("data_dir", "output_dir"):
        p = Path(cfg[key]).expanduser()
        cfg[key] = str(p if p.is_absolute() else REPO_ROOT / p)
    return cfg
