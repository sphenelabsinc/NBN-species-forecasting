"""End to end: data -> features -> rolling-origin backtest -> 2026 forecast -> outputs.

Species are modelled at their contest resolution (config.SPECIES_RESOLUTION_KM): one
panel and one set of models per resolution, so Osprey and Adder (10 km) never share a
model with the 5 km species. Predictions from both are combined for scoring and outputs.
"""
from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import REPO_ROOT, SPECIES_REGIONS, SPECIES_RESOLUTION_KM
from .data import data_options, load_dataset
from .evaluate import score_predictions, summarise
from .features import Precomputed, build_panel, select_columns
from .models import make_model

# Columns of backtest_predictions.csv / forecast_<year>.csv, before y and p. cell_id is the
# 5 km grid_id or the 10 km cell_10km, as `resolution` says; region is the cell's (majority)
# region; target_inside marks cells that are also targets under the "inside" border rule.
PRED_COLUMNS = ["species", "resolution", "cell_id", "region", "lon", "lat", "year", "target_inside"]


@dataclass
class Panel:
    """Feature panel of the species modelled at one resolution."""
    resolution: int
    species: list[str]
    X: pd.DataFrame
    y: np.ndarray
    meta: pd.DataFrame
    cells: pd.DataFrame                 # Dataset.cells, for the submission files
    columns: dict[str, list[str]]       # species -> the columns its own model uses (features.per_species,
                                        # else features.groups); POOLED -> the pooled model's columns


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def species_by_resolution(species: list[str]) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for sp in species:
        out.setdefault(SPECIES_RESOLUTION_KM[sp], []).append(sp)
    return dict(sorted(out.items()))


POOLED = "_pooled"


def species_groups(cfg: dict, sp: str) -> list[str]:
    """Feature groups of one species: features.per_species[sp] if given, else features.groups."""
    f = cfg["features"]
    return list((f.get("per_species") or {}).get(sp) or f["groups"])


def columns_for_groups(columns, groups, cfg) -> list[str]:
    f = cfg["features"]
    cols = [c for c in columns if c.split("__", 1)[0] in groups]
    return select_columns(cols, f.get("include") or [], f.get("exclude") or [])


def prepare(cfg: dict, groups: list[str] | None = None) -> list[Panel]:
    """Load data and build the feature panel for every year the run needs, per resolution.

    The panel holds every group any model uses (or `groups`, if given); Panel.columns says
    which of them each model sees.
    """
    first = min([cfg["train_start"], *cfg["backtest_years"]])
    years = list(range(first, cfg["forecast_year"] + 1))
    f = cfg["features"]
    panels = []
    for res, species in species_by_resolution(cfg["species"]).items():
        ds = load_dataset(cfg["data_dir"], last_label_year=cfg["forecast_year"] - 1,
                          resolution=res, options=data_options(cfg))
        pc = Precomputed(ds, cap=f["params"]["years_since_cap"], extra_dir=cfg.get("extra_data_dir"))
        use = groups or list(dict.fromkeys([*f["groups"], *(g for sp in species for g in species_groups(cfg, sp))]))
        X, y, meta = build_panel(pc, species, years, use, f["params"])
        columns = {sp: columns_for_groups(X.columns, groups or species_groups(cfg, sp), cfg) for sp in species}
        columns[POOLED] = columns_for_groups(X.columns, groups or f["groups"], cfg)
        union = [c for c in X.columns if any(c in v for v in columns.values())]
        panels.append(Panel(res, species, X[union], y, meta, ds.cells, columns))
    return panels


def _train_mask(cfg, meta, y, last_year):
    m = (meta["year"] >= cfg["train_start"]) & (meta["year"] <= last_year) & (y >= 0)
    regions = cfg["train_regions"]
    if regions == "target":
        m &= meta["is_target"]
    elif regions == "exclude_target":
        m &= ~meta["is_target"]
    elif regions != "all":
        raise ValueError(f"train_regions must be all | target | exclude_target, not {regions!r}")
    return m.to_numpy()


def fit_predict(cfg, panel: Panel, last_train_year: int, predict_year: int,
                importances: list | None = None) -> pd.DataFrame:
    """Train on label years <= last_train_year, predict every target cell in predict_year.

    If `importances` is a list, (group, Series) pairs of feature importances are appended to it.
    """
    X, y, meta = panel.X, panel.y, panel.meta
    train = _train_mask(cfg, meta, y, last_train_year)
    test = ((meta["year"] == predict_year) & meta["is_target"]).to_numpy()

    rate = cfg["negative_sample_rate"]
    weight = None
    if rate < 1:
        rng = np.random.default_rng(cfg["seed"] + predict_year)
        keep = (y == 1) | (rng.random(len(y)) < rate)
        train &= keep
        weight = np.where(y == 1, 1.0, 1.0 / rate)

    # model.pooled: one model for all species, except those given their own groups in
    # features.per_species, which get their own model. Otherwise one model per species.
    own = set(cfg["features"].get("per_species") or {})
    if cfg["model"]["pooled"]:
        units = [None] + [sp for sp in panel.species if sp in own]
    else:
        units = list(panel.species)
    is_own = meta["species"].isin(own).to_numpy()
    out = []
    for sp in units:
        tr, te = train.copy(), test.copy()
        if sp is None:
            te &= ~is_own                  # trained on every species, predicts those without their own model
        else:
            is_sp = (meta["species"] == sp).to_numpy()
            tr &= is_sp
            te &= is_sp
        if not te.any():
            continue
        Xs = X[panel.columns[POOLED if sp is None else sp]]
        model = make_model(cfg["model"], cfg["seed"])
        model.fit(Xs[tr], y[tr], meta[tr], None if weight is None else weight[tr])
        imp = getattr(model, "feature_importances", lambda: None)()
        if importances is not None and imp is not None:
            importances.append((sp or f"pooled_{panel.resolution}km", pd.Series(imp, index=Xs.columns)))
        p = np.clip(model.predict(Xs[te], meta[te]), *cfg["clip"])
        out.append(meta.loc[te, PRED_COLUMNS].assign(y=y[te], p=p))
    return pd.concat(out, ignore_index=True)


def write_submission(forecast: pd.DataFrame, panels: list[Panel], out_dir: Path, year: int) -> list[Path]:
    """One CSV per species (submission/forecast_<species>_<year>_<Region>.csv).

    5 km species follow the organisers' template. 10 km species get one row per 10 km cell
    (issue #2): cell_10km is our id (the organisers have published none), grid_ids_5km lists
    the contest 5 km cells inside it, and lon/lat is the cell centre. Region is always the
    species' target region, also for border cells whose majority region is another.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    children = {p.resolution: p.cells.set_index("cell_id").get("grid_ids_5km") for p in panels}
    paths = []
    for sp, g in forecast.groupby("species", observed=True):
        region = SPECIES_REGIONS[str(sp)]
        ids = g["cell_id"].to_numpy()
        if int(g["resolution"].iloc[0]) == 10:
            head = {"cell_10km": ids, "grid_ids_5km": children[10].reindex(ids).to_numpy()}
        else:
            head = {"grid_id": ids}
        df = pd.DataFrame({
            **head,
            "Region": region,
            "Longitude..WGS84.": g["lon"].to_numpy(),
            "Latitude..WGS84.": g["lat"].to_numpy(),
            f"occurrence_probability_{year}": g["p"].to_numpy(),
            "forecast_year": year,
        })
        path = out_dir / f"forecast_{str(sp).lower()}_{year}_{region.replace(' ', '_')}.csv"
        df.to_csv(path, index=False)
        paths.append(path)
    return paths


def _print_summary(title: str, summary: pd.DataFrame) -> None:
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 120):
        print(f"\n{title}")
        print(summary.to_string())


def run(cfg: dict, backtest: bool = True, publish: bool = False) -> Path:
    out = Path(cfg["output_dir"]) / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    log(f"Run '{cfg['run_name']}': model={cfg['model']['name']} pooled={cfg['model']['pooled']} "
        f"species={len(cfg['species'])} border_rule={cfg['grid_10km']['border_rule']}")
    panels = prepare(cfg)
    for p in panels:
        log(f"Panel {p.resolution} km ({len(p.species)} species): {len(p.X):,} rows x {p.X.shape[1]} features")
    columns = list(dict.fromkeys(c for p in panels for c in p.X.columns))
    (out / "features.txt").write_text("\n".join(columns) + "\n")
    if cfg["features"].get("per_species"):
        by_sp = {sp: cols for p in panels for sp, cols in p.columns.items()}
        if not cfg["model"]["pooled"]:
            by_sp.pop(POOLED)
        with open(out / "features_by_species.yaml", "w") as f:
            yaml.safe_dump(by_sp, f, sort_keys=False)

    if backtest:
        preds = []
        for T in cfg["backtest_years"]:
            t0 = time.time()
            for p in panels:
                preds.append(fit_predict(cfg, p, last_train_year=T - 1, predict_year=T))
            log(f"Backtest {T}: done in {time.time() - t0:.0f}s")
        pred = pd.concat(preds, ignore_index=True)
        pred.to_csv(out / "backtest_predictions.csv", index=False)
        scores = score_predictions(pred)
        scores.to_csv(out / "backtest_scores.csv", index=False)
        summary = summarise(scores)
        summary.to_csv(out / "backtest_summary.csv")
        _print_summary(f"Backtest (mean over years; deviance summed over target cells; "
                       f"10 km border rule: {cfg['grid_10km']['border_rule']}):", summary)

        # The organisers have not said which border cells they score, so 10 km species are
        # also scored on the cells fully inside the region (a subset of "touching").
        inside = pred[(pred["resolution"] == 10) & pred["target_inside"]]
        if len(inside) and cfg["grid_10km"]["border_rule"] != "inside":
            scores_in = score_predictions(inside)
            scores_in.to_csv(out / "backtest_scores_inside.csv", index=False)
            mixed = pd.concat([scores[scores["resolution"] != 10], scores_in], ignore_index=True)
            _print_summary("Same backtest with the inside border rule for 10 km species:",
                           summarise(mixed).loc[[*scores_in["species"].unique(), "MEAN (all species)"]])

    fy = cfg["forecast_year"]
    importances: list = []
    forecast = pd.concat([fit_predict(cfg, p, last_train_year=fy - 1, predict_year=fy, importances=importances)
                          for p in panels], ignore_index=True)
    forecast.drop(columns="y").to_csv(out / f"forecast_{fy}.csv", index=False)
    if importances:
        imp = pd.DataFrame({name: s for name, s in importances})
        imp["mean"] = imp.mean(axis=1)
        imp.sort_values("mean", ascending=False).to_csv(out / "feature_importances.csv")
    paths = write_submission(forecast, panels, out / "submission", fy)
    log(f"Forecast {fy}: wrote {len(paths)} files to {out / 'submission'}")

    if publish:
        dest = REPO_ROOT / "submission"
        for p in paths:
            shutil.copy(p, dest / p.name)
        log(f"Copied submission files to {dest}")
    return out
