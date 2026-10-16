# UGent Belgian FDEM data

Open data of two Belgian fields, Middelkerke and Proefhoeve, released by

> G. Mendoza Veirana, *Data set. Quantitative soil characterization using frequency domain electromagnetic
> induction method in heterogeneous fields*, Zenodo, 2024, doi:[10.5281/zenodo.13465721](https://doi.org/10.5281/zenodo.13465721), licence CC BY 4.0,

and described in Mendoza Veirana et al. (2025), *Hydrology and Earth System Sciences* 29, 2837–2850,
doi:[10.5194/hess-29-2837-2025](https://doi.org/10.5194/hess-29-2837-2025). The files are redistributed
unchanged (line endings normalised); `python scripts/download_data.py` fetches them again from Zenodo.
Please cite the dataset and the paper when you use them.

| File | Content |
|---|---|
| `middelkerke_421S_raw.csv` | DUALEM-421S survey, 30,154 soundings: x, y and 6 QP (LIN EC_a, mS/m) + 6 IP (ppt) channels |
| `proefhoeve_21HS_raw.csv` | DUALEM-21HS survey, 27,374 soundings, same layout |
| `*_samp_locations.csv` | the 15 conditioned-Latin-hypercube sampling locations per field |
| `*_soil_analysis.csv` | laboratory analyses at 10 and 50 cm, HydraProbe permittivities and temperature |
| `2308220*.csv`, `electrode_locations_*.csv` | ERT transects (not used by PINN-GNN) |

`../cores_matched.csv` is the table all experiments start from: the 60 cores, the 12 channels of the nearest
sounding and the five targets, with EC_w computed from the HydraProbe permittivities (Logsdon et al., 2010;
Hilhorst, 2000). `python scripts/export_data.py` rebuilds it.
