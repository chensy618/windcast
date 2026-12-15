# Windcast website

A static website with the 1 km 10 m wind forecast for Northern Norway: a table, a graph and a
playable map, for every model configuration. The site is plain
HTML/CSS/JS plus data files, so any static web server can host it. A real-time pipeline on the
cluster refreshes the data twice a day.

```
web/
  site/                 the website (deploy this folder)
    index.html  style.css  app.js
    data/               written by the pipeline (not in git)
      static/           grid.json, verification.json (bg.webp, elevation.png: unused)
      runs/index.json   runs on the site, newest first ("runs": whole; "archive": older, JSON only)
      runs/<YYYYMMDDTHH>/forecast.json, obs.json, <config>/lead_<LL>.webp, area/lead_<LL>.webp
  pipeline/
    run_latest.py       one real-time cycle: downloads -> forecasts -> observations -> index
    forecast.py         forecasts of one run for every configuration (GPU)
    dual.py             WindCast (dual-scale GNO): inputs, models, cached normalisation
    area.py             the map's area, and the IFS + AIFS mean where WindCast has none
    observations.py     Frost station observations of the runs on the site (hourly)
    verification.py     held-out scores of the configurations (once, after training)
  slurm/
    realtime.slurm      GPU job running run_latest.py
    observations.slurm  CPU job running observations.py
    scrontab.txt        the schedule (scrontab web/slurm/scrontab.txt)
```

## Model configurations

| id | input forecasts | network |
|---|---|---|
| `dual-gno` | IFS, AIFS, MEPS, AROME-Arctic | WindCast: SFNO (0.25°) + FNO (2.5 km) encoders, GNO readout 60 / 10 km, MLP head |
| `ecmwf-sfno` | IFS, AIFS | SFNO + MLP head |
| `ecmwf-mlp` | IFS, AIFS | MLP head |
| `ecmwf-fno` | IFS, AIFS | FNO + MLP head |

Each is the mean of the 15 trained models (5 held-out station groups x 3 seeds) of
`windcast/training/train_station_operator.py --inputs terrain --lr 1e-5`. GFS is not used: the
IFS + GFS + MEPS + AROME-Arctic models (`--group nwp`) are no longer published (add `"nwp"` back to
`GROUPS` in `forecast.py` and `run_latest.py` to restore them).

`dual-gno` is the four-field dual-scale GNO of `windcast/training/train_dual_gno.py` (run tag
`rg60_rr10_r16m8x16_g16m8x16_z0_head-mlp`), trained on the extended period (2024-03 .. 2025-12,
`runs_dual_2024-03-01_2026-11-14`), the mean of its 15 models. It covers the cells inside the
2.5 km grid of `scripts/build_lam_samples.py`, land and sea (the sea is shown on the map but not
verified: every training station is on land, 21 of them on mostly-water cells); the other
configurations are shown over land only. Its normalisation is cached once with
`python web/pipeline/dual.py --prepare` (CPU, no torch); `--check <init>` rebuilds the inputs of a
training run from the downloaded files and compares them with the training cache. On the
"How good is it" panel it is scored by its original-period twin (trained 2024-03 .. 2024-12), on
the same test period as the other configurations.

## Real-time pipeline

```bash
sbatch web/slurm/realtime.slurm                     # newest 00 / 12 UTC run at least 7 h old
sbatch web/slurm/realtime.slurm --init 2026-11-18T12
scrontab web/slurm/scrontab.txt                     # install the schedule
python web/pipeline/dual.py --prepare               # after retraining WindCast
python web/pipeline/verification.py                 # after retraining
```

A cycle takes about 6 minutes on one GPU. It downloads the run (ECMWF open data, MET Norway
thredds), runs `forecast.py` for the configurations whose inputs exist (if MEPS or AROME-Arctic
is missing, the ECMWF configurations are still published), refreshes the
observations, keeps the newest 4 runs whole and rewrites `runs/index.json`. Older runs of the
last 3 days (`--history`) keep only `forecast.json` and `obs.json` (about 0.2 MB a run): the graph
shows the past day before the run from them (each past hour from the newest earlier run that
covers it, with the observations), also for the oldest run on the site. Every forecast is also kept for good, for training, in
`/cluster/work/projects/nn8106k/siyan/windcast/windcast_forecasts/` (format in its `README.md`):
full-precision station forecasts of every model, the whole 1 km WindCast field, and the
observations of each run.

Requirements on the cluster: the training caches and runs under
`/cluster/work/projects/nn8106k/siyan/windcast` (the normalisation is rebuilt from the training
data), and a Frost client ID in `FROST_CLIENT_ID` or in the file named by `WINDCAST_ENV_FILE`
(default `~/github/mtno/.env`).

## Running the site yourself

The site is static: no build step and no packages to install. It needs `web/site/` with its
`data/` folder (written by the pipeline on the cluster) served over HTTP; opening `index.html`
as a file does not work, because the page fetches its data.

```bash
cd web && npm start                                  # Node, no dependencies: http://localhost:8000
node web/serve.mjs 8080                              # the same on another port
python3 -m http.server -d web/site 8000              # or Python
```

On a laptop, copy the site with its data from the cluster first, for example
`rsync -a <user>@<cluster>:~/github/windcast/web/site/ windcast-site/` and serve that folder.
On the cluster itself, forward the port: `ssh -L 8000:localhost:8000 <user>@<login node>`,
then run `npm start` there and open http://localhost:8000 locally.

## Deploying

To publish each cycle to a web server, set `WINDCAST_DEPLOY` for the Slurm jobs to a shell
command, for example in `web/slurm/scrontab.txt`:

```bash
export WINDCAST_DEPLOY='rsync -a --delete web/site/ user@server:/var/www/windcast/'
```

The page loads Leaflet 1.9.4 from unpkg and the fonts from Google Fonts. The map's base layers
are Kartverket's grey topographic map (`cache.kartverket.no`, WMTS `topograatone`, CC BY 4.0; Norway
only) over the OpenStreetMap tiles (shown in grey) for Sweden, Finland and the open sea. The map
shows the rectangle 64.8-71.4 N, 11-31.8 E (all 99 stations; `AREA` in `pipeline/area.py`, passed on
in forecast.json) and covers the rest. Where WindCast has no forecast in it (east of about 29-31 E south
of 70 N), it shows the IFS + AIFS mean of the run (`runs/<run>/area/`, 0.25 deg). The
forecast is reprojected onto the screen for each view: `grid.json` maps lat / lon to the 1 km cells
to within 0.03 km (median; 0.24 km at most). `data/` is about 20 MB per run, mostly the
lossless WebP map images (R = corrected speed / 0.2 m/s, G = uncorrected speed, B = direction).
