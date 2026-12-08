"""Download and build the extra covariates in extra_data/ (standard library + numpy/pandas only).

    python code/get_extra_covariates.py effort   # NBN Atlas record counts per taxon group -> 5 km cells
    python code/get_extra_covariates.py rivers   # OS Open Rivers length -> 5 km cells
    python code/get_extra_covariates.py recorders  # distinct recorders / datasets from the contest's raw records
    python code/get_extra_covariates.py all

Outputs (5 km contest grid; 10 km values are sums over a 10 km cell's children):
    extra_data/taxon_effort_5km.csv.gz   grid_id, year, group, records   (non-zero rows only)
    extra_data/river_km_5km.csv          grid_id, river_km               (Great Britain cells)
    extra_data/recorders_5km.csv.gz      grid_id, year, n_recorders, n_datasets (cells with records)

Raw downloads are cached in extra_data/raw/ (git-ignored), so reruns only fetch what is missing.
The NBN Atlas keeps receiving records, so a later download gives slightly different counts;
the built files are committed so runs are reproducible. Sources: extra_data/SOURCES.md.

Grid: contest 5 km cells are aligned to the British National Grid (EPSG:27700), with
cell edges at x = X0 + 5000*col and y = Y0 + 5000*row (checked against uk_grid_5km.gpkg),
and grid_id = row*132 + col + 1 (forecast/data.py).
"""
from __future__ import annotations

import os
import sqlite3
import struct
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "extra_data"
RAW = OUT / "raw"

X0, Y0, CELL, NCOL = -116.1928, 5352.6, 5000.0, 132
YEARS = range(1995, 2026)

# NBN Atlas filter queries per group (same groups as Somekh 2026, lucysom/NBN-species-forecasting).
GROUPS = {
    "all": None,
    "birds": 'class:"Aves"',
    "mammals": 'class:"Mammalia"',
    "bats": 'order:"Chiroptera"',
    "moths": 'order:"Lepidoptera"',     # moths and butterflies
    "amphibians": 'class:"Amphibia"',
    "reptiles": 'class:"Reptilia"',
}
NBN_FACETS = "https://records-ws.nbnatlas.org/occurrences/facets/download"
OS_RIVERS = "https://api.os.uk/downloads/v1/products/OpenRivers/downloads?area=GB&format=GeoPackage&redirect"
USER_AGENT = "nbn-species-forecasting-contest/1.0"


def grid_id(easting: np.ndarray, northing: np.ndarray) -> np.ndarray:
    col = np.floor((easting - X0) / CELL).astype(np.int64)
    row = np.floor((northing - Y0) / CELL).astype(np.int64)
    gid = row * NCOL + col + 1
    return np.where((col >= 0) & (col < NCOL) & (row >= 0), gid, -1)


# ---------------------------------------------------------------- NBN effort

_LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"     # OS grid letters skip I


def gridref_1km_centre(refs: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centre (easting, northing) of GB 1 km grid references like 'SU1234'; ok mask for valid ones."""
    ok = refs.str.fullmatch(r"[A-HJ-Z]{2}\d{4}").fillna(False).to_numpy()
    r = refs[ok]
    l1 = r.str[0].map(_LETTERS.index).to_numpy()
    l2 = r.str[1].map(_LETTERS.index).to_numpy()
    e100 = ((l1 - 2) % 5) * 5 + (l2 % 5)
    n100 = (19 - (l1 // 5) * 5) - (l2 // 5)
    e = np.full(len(refs), np.nan)
    n = np.full(len(refs), np.nan)
    e[ok] = e100 * 100_000 + r.str[2:4].astype(int).to_numpy() * 1000 + 500
    n[ok] = n100 * 100_000 + r.str[4:6].astype(int).to_numpy() * 1000 + 500
    return e, n, ok


def _fetch(url: str, tries: int = 4) -> bytes:
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read()
        except Exception as e:                       # network hiccup: back off and retry
            if k == tries - 1:
                raise
            print(f"  retry after {e}", flush=True)
            time.sleep(5 * (k + 1))


def download_effort() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for group, fq_group in GROUPS.items():
        for year in YEARS:
            f = RAW / f"nbn_{group}_{year}.csv"
            if f.exists():
                continue
            fq = [f"year:{year}", '-occurrence_status:"absent"'] + ([fq_group] if fq_group else [])
            url = (NBN_FACETS + "?q=" + urllib.parse.quote("*:*")
                   + "".join("&fq=" + urllib.parse.quote(q) for q in fq)
                   + "&facets=grid_ref_1000&count=true&lookup=false")
            data = _fetch(url)
            f.write_bytes(data)
            print(f"{group} {year}: {data.count(b'\n') - 1} squares", flush=True)
            time.sleep(1)                            # be polite to the API


def build_effort() -> Path:
    pieces = []
    for group in GROUPS:
        for year in YEARS:
            d = pd.read_csv(RAW / f"nbn_{group}_{year}.csv", dtype={0: str})
            d.columns = ["gridref", "records"]
            e, n, ok = gridref_1km_centre(d["gridref"].astype(str))
            d = d[ok].assign(grid_id=grid_id(e[ok], n[ok]))
            d = d[d["grid_id"] > 0].groupby("grid_id", as_index=False)["records"].sum()
            pieces.append(d.assign(year=year, group=group))
    out = pd.concat(pieces)[["grid_id", "year", "group", "records"]]
    path = OUT / "taxon_effort_5km.csv.gz"
    out.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
    print(f"Wrote {path} ({len(out):,} rows)")
    return path


# ---------------------------------------------------------------- OS Open Rivers

def _gpkg_wkb(blob: bytes) -> memoryview:
    """Strip the GeoPackage header from a geometry blob, leaving standard WKB."""
    flags = blob[3]
    env = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(flags >> 1) & 0b111]
    return memoryview(blob)[8 + env:]


def _linestrings(wkb: memoryview, off: int = 0):
    """Yield (n, dims, coords array) for each LineString in a (Multi)LineString WKB."""
    bo = "<" if wkb[off] == 1 else ">"
    (gtype,) = struct.unpack_from(bo + "I", wkb, off + 1)
    has_z = bool(gtype & 0x80000000) or (gtype % 10000) // 1000 in (1, 3)
    has_m = bool(gtype & 0x40000000) or (gtype % 10000) // 1000 in (2, 3)
    base = (gtype & 0x0FFFFFFF) % 1000
    dims = 2 + has_z + has_m
    off += 5
    if base == 2:
        (n,) = struct.unpack_from(bo + "I", wkb, off)
        xy = np.frombuffer(wkb, dtype=np.dtype(bo + "f8"), count=n * dims, offset=off + 4).reshape(n, dims)
        yield xy[:, :2], off + 4 + 8 * n * dims
    elif base == 5:
        (k,) = struct.unpack_from(bo + "I", wkb, off)
        off += 4
        for _ in range(k):
            for xy, off in _linestrings(wkb, off):
                yield xy, off
    else:
        raise ValueError(f"Unexpected WKB geometry type {gtype}")


def build_rivers() -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    zpath = RAW / "oprvrs_gpkg_gb.zip"
    if not zpath.exists():
        print("Downloading OS Open Rivers ...", flush=True)
        zpath.write_bytes(_fetch(OS_RIVERS))
    gpkg = RAW / "oprvrs_gb.gpkg"
    if not gpkg.exists():
        with zipfile.ZipFile(zpath) as z:
            name = next(n for n in z.namelist() if n.endswith(".gpkg"))
            gpkg.write_bytes(z.read(name))
    con = sqlite3.connect(gpkg)
    table = next(t for (t,) in con.execute("SELECT table_name FROM gpkg_contents") if "watercourse_link" in t)
    geom_col = con.execute("SELECT column_name FROM gpkg_geometry_columns WHERE table_name=?", (table,)).fetchone()[0]

    # Each segment's length is split into pieces of <= 50 m, and each piece is credited to
    # the cell holding its midpoint, so segments crossing a cell edge are shared correctly.
    starts, ends = [], []
    for (blob,) in con.execute(f'SELECT "{geom_col}" FROM "{table}"'):
        for xy, _ in _linestrings(_gpkg_wkb(blob)):
            starts.append(xy[:-1])
            ends.append(xy[1:])
    a, b = np.concatenate(starts), np.concatenate(ends)
    seg = np.hypot(*(b - a).T)
    k = np.maximum(np.ceil(seg / 50.0), 1).astype(np.int64)
    rep = np.repeat(np.arange(len(seg)), k)
    first = np.repeat(np.cumsum(k) - k, k)                     # index of each segment's first piece
    frac = (np.arange(len(rep)) - first + 0.5) / k[rep]
    mid = a[rep] + (b - a)[rep] * frac[:, None]
    gid = grid_id(mid[:, 0], mid[:, 1])
    km = (seg / k)[rep] / 1000
    keep = gid > 0
    s = pd.Series(km[keep]).groupby(gid[keep]).sum()
    out = pd.DataFrame({"grid_id": s.index.astype(int), "river_km": s.to_numpy()})
    path = OUT / "river_km_5km.csv"
    out.to_csv(path, index=False, float_format="%.3f")
    print(f"Wrote {path} ({len(out):,} cells, {out['river_km'].sum():,.0f} km)")
    return path


# ---------------------------------------------------------------- recorders

def build_recorders() -> Path:
    """Distinct recorders and datasets per 5 km cell and year, pooled over the nine species.

    Reads the contest data: each species' raw NBN download (records-*.csv, which has Recorder
    and Dataset name) joined on Occurrence ID to its processed file (which has grid_id and
    Year). Recorder names that are blank or withheld are not counted.
    """
    data = Path(os.environ.get("NBN_DATA_DIR") or ROOT / "data") / "NBN-atlas" / "species"
    pieces = []
    for sp_dir in sorted(p for p in data.iterdir() if p.is_dir()):
        raw_path = max(sp_dir.glob("records-*.csv"))
        proc_path = sp_dir / f"{sp_dir.name.lower()}_processed.csv"
        raw = pd.read_csv(raw_path, usecols=["Occurrence ID", "Recorder", "Dataset name"], dtype=str)
        raw = raw.drop_duplicates("Occurrence ID")
        proc = pd.read_csv(proc_path, usecols=["Occurrence.ID", "grid_id", "Year"], dtype={"Occurrence.ID": str})
        d = proc.merge(raw, left_on="Occurrence.ID", right_on="Occurrence ID", how="left")
        print(f"{sp_dir.name}: {len(proc):,} records, {d['Dataset name'].notna().mean():.1%} joined", flush=True)
        pieces.append(d[["grid_id", "Year", "Recorder", "Dataset name"]])
    d = pd.concat(pieces)
    rec = d["Recorder"].str.strip()
    d["Recorder"] = rec.where(rec.notna() & (rec != "") & ~rec.str.contains("withheld", case=False, na=True))
    out = (d.groupby(["grid_id", "Year"])
            .agg(n_recorders=("Recorder", "nunique"), n_datasets=("Dataset name", "nunique"))
            .reset_index().rename(columns={"Year": "year"}))
    path = OUT / "recorders_5km.csv.gz"
    out.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
    print(f"Wrote {path} ({len(out):,} rows)")
    return path


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("effort", "all"):
        download_effort()
        build_effort()
    if what in ("rivers", "all"):
        build_rivers()
    if what in ("recorders", "all"):
        build_recorders()
