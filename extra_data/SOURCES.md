# Extra covariates

Built by `code/get_extra_covariates.py`. Raw downloads go to `extra_data/raw/` (not committed).

| File | Contents | Source |
|---|---|---|
| `taxon_effort_5km.csv.gz` | NBN Atlas records per contest 5 km cell, year (1995–2025) and group: `all`, `birds`, `mammals`, `bats`, `moths` (Lepidoptera), `amphibians`, `reptiles`. Absence records excluded. Only records with a 1 km grid reference count; each 1 km square goes to the 5 km cell holding its centre. Great Britain only (OS grid). | NBN Atlas occurrence facets API (`records-ws.nbnatlas.org/occurrences/facets/download`, `facets=grid_ref_1000`), downloaded 8 December 2026. NBN Atlas (2026), https://nbnatlas.org. |
| `river_km_5km.csv` | Kilometres of watercourse per contest 5 km cell (Great Britain). Lines are split into pieces of at most 50 m, each credited to the cell holding its midpoint. | OS Open Rivers (GeoPackage, `watercourse_link`), downloaded 8 December 2026. Contains OS data © Crown copyright and database right 2026, Open Government Licence v3.0. |
| `recorders_5km.csv.gz` | Distinct recorders (`n_recorders`) and datasets (`n_datasets`) per contest 5 km cell and year, pooled over the nine contest species. Recorder names that are blank or contain "withheld" are not counted. | The contest's own data: each species' raw NBN Atlas download (`data/NBN-atlas/species/<Species>/records-*.csv`: `Recorder`, `Dataset name`) joined on Occurrence ID to its processed file (`grid_id`, `Year`). All processed records join. |

The taxon groups, and river length for otter, follow Somekh (2026), NBN Species Forecasting
Contest entry, https://github.com/lucysom/NBN-species-forecasting (commit ca3f9b5). The data
here were downloaded and built independently.

The NBN Atlas keeps receiving records, so downloading again later gives slightly different counts.
