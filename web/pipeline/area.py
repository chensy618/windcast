"""The area of the web map, and the wind shown in it where WindCast has no forecast.

    python web/pipeline/area.py --init 2026-12-15T00      # (re)write the fill of one run (CPU)

AREA is the rectangle the map shows (lat / lon, a true rectangle on the web map): it holds all
99 stations. The page reads it from forecast.json ("area"), so this is the one place to change it.

WindCast (dual.py) covers only its 2.5 km MEPS / AROME-Arctic grid and the 1 km terrain grid, which
end east of about 29-31 E south of 70 N (Finland, Russia). Until WindCast covers the whole of AREA,
the map shows the mean 10 m wind of IFS and AIFS (0.25 deg, not corrected) wherever WindCast has
no value. Once WindCast covers AREA, the fill is no longer seen; FILL_MODELS can then be emptied.

WindCast over all of AREA (dual.WIDE): on the windcast.geo plane AREA spans x -426 .. 558 km,
y -357 .. 419 km. Widened together, with 20 km of margin:
    scripts/download_meps.py      --window wide (training files ROOT/<model>_wide) and --window grid
                                  (live files) cover the wide 2.5 km grid
    scripts/build_lam_samples.py  --wide: GRID_X_WIDE -447.5 .. 580, GRID_Y_WIDE -377.5 .. 440 (2.5 km)
    windcast/training/train_dual_gno.py --wide (runs ..._wide)
    scripts/build_terrain_wide.py the 1 km grid of the site widened east to 1140 columns
Until dual.WIDE is set, WindCast covers the old 2.5 km grid and the fill shows elsewhere; with it the
fill is no longer seen, and FILL_MODELS can be emptied.

Writes OUT/runs/<YYYYMMDDTHH>/area/lead_<LL>.webp on the 0.25 deg grid around AREA, rows north ->
south, coded like the model images (R = speed / 0.2 m/s, G = the same, B = direction (from) / 360
* 255; (0, 0, 0) = no data), and returns forecast.json's "area" entry.
"""
import argparse
import json
import sys
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
from build_group_samples import path as group_path  # noqa: E402

AREA = dict(lat=(64.8, 71.4), lon=(11.0, 31.8))   # south, north; west, east (degrees)
FILL_MODELS = ("ifs", "aifs")                      # the mean of these fills the area outside WindCast
MARGIN = 0.5                                       # degrees of fill beyond AREA (for the interpolation)


def speed_dir(u, v):
    return np.hypot(u, v), (np.degrees(np.arctan2(-u, -v)) + 360) % 360   # direction the wind blows from


def publish(init, run_dir, leads):
    """Write the fill images of one run; forecast.json's "area" entry (the fill only if its inputs exist)."""
    entry = dict(box=[AREA["lat"][0], AREA["lat"][1], AREA["lon"][0], AREA["lon"][1]])
    if not FILL_MODELS or not all(group_path(m, init).exists() for m in FILL_MODELS):
        return entry
    u = v = None
    for m in FILL_MODELS:
        with netCDF4.Dataset(group_path(m, init)) as ds:
            lat, lon = ds["lat"][:].astype(float), ds["lon"][:].astype(float)
            fl = [int(x) for x in ds["lead"][:]]
            if not all(ld in fl for ld in leads):
                return entry
            jl = [fl.index(ld) for ld in leads]
            iy = np.where((lat >= AREA["lat"][0] - MARGIN) & (lat <= AREA["lat"][1] + MARGIN))[0]
            ix = np.where((lon >= AREA["lon"][0] - MARGIN) & (lon <= AREA["lon"][1] + MARGIN))[0]
            uu = np.ma.filled(ds["10u"][:].astype(np.float32), np.nan)[jl][:, iy][:, :, ix]
            vv = np.ma.filled(ds["10v"][:].astype(np.float32), np.nan)[jl][:, iy][:, :, ix]
            u = uu if u is None else u + uu
            v = vv if v is None else v + vv
    u, v, lat, lon = u / len(FILL_MODELS), v / len(FILL_MODELS), lat[iy], lon[ix]
    if lat[0] < lat[-1]:                               # rows north -> south
        u, v, lat = u[:, ::-1], v[:, ::-1], lat[::-1]
    d = run_dir / "area"
    d.mkdir(parents=True, exist_ok=True)
    for k, ld in enumerate(leads):
        s, dr = speed_dir(u[k], v[k])
        sp = np.clip(np.rint(np.nan_to_num(s) / 0.2), 1, 255)
        px = np.stack([sp, sp, np.rint(np.nan_to_num(dr) / 360 * 255) % 256], -1).astype(np.uint8)
        px[~np.isfinite(s)] = 0
        Image.fromarray(np.ascontiguousarray(px)).save(d / f"lead_{ld:02d}.webp", lossless=True, method=4)
    entry["fill"] = dict(source="+".join(FILL_MODELS), lat=[float(lat[0]), float(lat[-1])],
                         lon=[float(lon[0]), float(lon[-1])], shape=[int(len(lat)), int(len(lon))])
    return entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", type=Path, default=REPO / "web" / "site" / "data")
    a = ap.parse_args()
    init = pd.Timestamp(a.init)
    run_dir = a.out / "runs" / f"{init:%Y%m%dT%H}"
    f = run_dir / "forecast.json"
    fc = json.loads(f.read_text())
    fc["area"] = publish(init, run_dir, fc["leads"])
    f.write_text(json.dumps(fc, separators=(",", ":"), ensure_ascii=False))
    print("->", run_dir / "area", "fill" in fc["area"])


if __name__ == "__main__":
    main()
