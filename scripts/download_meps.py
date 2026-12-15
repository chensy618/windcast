"""Download MEPS 2.5 km deterministic forecasts over Northern Norway from the MET Norway
thredds archive (OPeNDAP subset: window, leads, variables), for forecast downscaling (track A).

    python scripts/download_meps.py --start 2018-01-01 --end 2025-12-31 [--inits 0 12]
    python scripts/download_meps.py --model arome_arctic --start 2024-02-28 --end 2025-09-16

--model arome_arctic: AROME-Arctic 2.5 km (MET Norway, aromearcticarchive), same variables
and window, its own Lambert grid (tangent at 77.5 N, central meridian -25); files
ROOT/arome_arctic/YYYY/arome_arctic_YYYYMMDDTHH.nc.

One file per run: OUT/YYYY/meps_YYYYMMDDTHH.nc with (lead, y, x) fields plus lat/lon:
wind (u10, v10, gust), t2m, rh2m, msl, total cloud, accumulated precipitation, BLH.
MEPS x/y_wind_10m are grid-relative; they are rotated to earth-relative (u10 east, v10
north), as CARRA / MET Nordic (checked against wind_speed / wind_direction in meps_det).
Existing files are skipped if they hold every requested lead.
"""
import argparse
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import netCDF4
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from windcast.geo import to_plane  # noqa: E402

BASE = "https://thredds.met.no/thredds/dodsC/meps25epsarchive/{d:%Y/%m/%d}/"
# meps_det from 2020-02; before it the control member (ensemble_member 0) of meps_subset
# from 2024-03 most days only have meps_det_sfc (surface fields of the same run)
URLS = [BASE + "meps_det_2_5km_{d:%Y%m%d}T{h:02d}Z.nc",
        BASE + "meps_det_sfc_{d:%Y%m%d}T{h:02d}Z.ncml",  # NcML aggregation, same grid
        BASE + "meps_subset_2_5km_{d:%Y%m%d}T{h:02d}Z.nc",
        # the last ~2 days are only in the "latest" catalogue (real-time use)
        "https://thredds.met.no/thredds/dodsC/mepslatest/meps_det_2_5km_{d:%Y%m%d}T{h:02d}Z.ncml"]
LCC_LON0, LCC_N = 15.0, np.sin(np.deg2rad(63.0))  # MEPS Lambert, tangent at 63N
OUT = Path("/cluster/work/projects/nn8106k/siyan/windcast/meps")
PREFIX = "meps"
GRID_DATES = (date(2018, 1, 1), date(2023, 1, 1))  # one run on each MEPS grid
PROBE = BASE.format(d=date(2024, 6, 16)) + "meps_det_sfc_20240616T00Z.ncml"  # known to exist
# other 2.5 km MET Norway models with the MEPS variable names: urls, Lambert (lon0, n), out
OTHER = {"arome_arctic": dict(
    urls=["https://thredds.met.no/thredds/dodsC/aromearcticarchive/{d:%Y/%m/%d}/"
          "arome_arctic_det_2_5km_{d:%Y%m%d}T{h:02d}Z.nc",
          "https://thredds.met.no/thredds/dodsC/aromearcticlatest/latest/"
          "arome_arctic_det_2_5km_{d:%Y%m%d}T{h:02d}Z.ncml"],
    lcc=(-25.0, np.sin(np.deg2rad(77.5))), grid_dates=(date(2024, 3, 1),),
    probe="https://thredds.met.no/thredds/dodsC/aromearcticarchive/2025/05/11/"
          "arome_arctic_det_2_5km_20250511T00Z.nc",
    out=Path("/cluster/work/projects/nn8106k/siyan/windcast/arome_arctic"))}


def use_model(name):
    global URLS, LCC_LON0, LCC_N, OUT, PREFIX, GRID_DATES, PROBE
    if name == "meps":
        return
    m = OTHER[name]
    URLS, (LCC_LON0, LCC_N), OUT, PREFIX, GRID_DATES = m["urls"], m["lcc"], m["out"], name, m["grid_dates"]
    PROBE = m["probe"]
# Northern Norway (Nordland, Troms, Finnmark: the 113 Frost stations span x -374..414,
# y -299..364 km on the windcast.geo plane) + 50 km; contains the 1 km Tromsø–Senja grid.
# About 333 x 378 MEPS cells on both MEPS grids (checked: inside, off the grid edges).
WIN_KM = (-424, 464, -349, 414)
# --window grid: the whole 1 km grid of static/terrain_descriptors_1km.npz (x -591..448, y -579..524 km)
# + 10 km, for the website forecasts (the NWP configurations then cover the whole map), widened east
# to the wide 2.5 km grid (below) so that WindCast covers the whole map area (web/pipeline/area.py)
# --window wide: the wide 2.5 km grid of scripts/build_lam_samples.py --wide (x -447.5..580, y -377.5..440
# km: the map area 64.8-71.4 N, 11-31.8 E + 20 km) + 12 km (training samples of the wide WindCast)
# --window norway: mainland Norway (the 320 Frost 10 m wind stations and the coast's extreme points
# span x -876..414, y -1038..366 km) + 50 km; 644 x 602 MEPS cells on both grids, off the edges.
# Use with --out .../meps_no (track A, all of Norway).
WINDOWS = {"north": WIN_KM, "grid": (-601, 592, -589, 534), "norway": (-926, 464, -1088, 416),
           "wide": (-460, 592, -390, 452)}
VARS = {  # output name: MEPS variable (any extra level / member dims: index 0)
    "u10": "x_wind_10m", "v10": "y_wind_10m", "fg10": "wind_speed_of_gust",
    "t2m": "air_temperature_2m", "rh2m": "relative_humidity_2m",
    "msl": "air_pressure_at_sea_level", "tcc": "cloud_area_fraction",
    "tp_acc": "precipitation_amount_acc",  # accumulated since init, kg m-2
    "blh": "atmosphere_boundary_layer_thickness",
    # surface pressure and surface (skin) temperature, for the stability inputs; fetched alone
    # into separate directories (--vars sp skt --out ROOT/<model>_sfc2)
    "sp": "surface_air_pressure", "skt": "air_temperature_0m",
}


def window(ds) -> tuple[slice, slice]:
    lon, lat = ds["longitude"][:], ds["latitude"][:]
    xy = to_plane(lon, lat)
    m = ((xy[..., 0] >= WIN_KM[0]) & (xy[..., 0] <= WIN_KM[1])
         & (xy[..., 1] >= WIN_KM[2]) & (xy[..., 1] <= WIN_KM[3]))
    iy, ix = np.where(m)
    return slice(iy.min(), iy.max() + 1), slice(ix.min(), ix.max() + 1)


def rotate(ux, uy, lon):
    """Grid-relative (x, y) wind on the MEPS Lambert grid -> earth-relative (east, north)."""
    a = np.deg2rad(LCC_N * (((lon - LCC_LON0) + 180) % 360 - 180))
    return ux * np.cos(a) + uy * np.sin(a), -ux * np.sin(a) + uy * np.cos(a)


def open_run(d: date, h: int):
    errs = []
    for u in URLS:
        try:
            return netCDF4.Dataset(u.format(d=d, h=h)), u.format(d=d, h=h)
        except OSError as e:
            errs.append(e)
    # "file not found" only if every catalogue says so; otherwise the first real error
    # (the last URL, "latest", is a 404 for any old run and would hide it)
    real = [e for e in errs if "file not found" not in str(e)]
    raise (real or errs)[0]


def server_up() -> bool:
    """A run known to exist answers its DDS; thredds outages (HTTP 500 "Storage ... is not
    active", 429, 503) fail it. Distinguishes a server outage from a missing run."""
    import urllib.request
    try:
        with urllib.request.urlopen(PROBE + ".dds", timeout=60) as r:
            return r.status == 200
    except Exception:
        return False


MAX_WAIT_H = 48.0


def wait_for_server():
    max_h = MAX_WAIT_H
    t0 = time.time()
    while not server_up():
        if time.time() - t0 > max_h * 3600:
            raise SystemExit(f"thredds down for {max_h} h, giving up")
        print(f"{time.strftime('%H:%M')} thredds down, waiting", flush=True)
        time.sleep(600)


def as_slices(leads) -> list:
    """Sorted lead indices -> the fewest evenly spaced slices covering them. OPeNDAP reads
    an irregular index list one element per request, which trips the archive's rate
    limit (HTTP 429); a slice is one request."""
    leads = sorted(leads)
    out, i = [], 0
    while i < len(leads):
        j = i + 1
        if j < len(leads):
            step = leads[j] - leads[i]
            while j + 1 < len(leads) and leads[j + 1] - leads[j] == step:
                j += 1
            out.append(slice(leads[i], leads[j] + 1, step))
            i = j + 1
        else:
            out.append(slice(leads[i], leads[i] + 1))
            i = j
    return out


def read(var, lt, sy, sx):
    """var[lt, (level / member 0), sy, sx] as float32 with NaN for missing; lt is a list of
    lead indices, read as a few strided slices."""
    parts = []
    for s in as_slices(lt):
        idx = tuple(s if n == "time" else sy if n == "y" else sx if n == "x" else 0
                    for n in var.dimensions)
        parts.append(np.ma.filled(var[idx].astype("f4"), np.nan))
    return np.concatenate(parts, axis=0)


def fetch(d: date, h: int, leads, windows: dict, out: Path):
    ds, url = open_run(d, h)
    try:
        shape = (len(ds.dimensions["y"]), len(ds.dimensions["x"]))
        if shape not in windows:  # the MEPS grid changed in 2020
            windows[shape] = window(ds)
            print(f"grid {shape}: window y {windows[shape][0]} x {windows[shape][1]}", flush=True)
        sy, sx = windows[shape]
        n = len(ds["time"][:])
        lt = [l for l in leads if l < n]
        lon, lat = ds["longitude"][sy, sx], ds["latitude"][sy, sx]
        raw = {k: read(ds[v], lt, sy, sx) for k, v in VARS.items() if v in ds.variables}
        if "fg10" in VARS and "fg10" not in raw:  # meps_det_sfc: gust as x / y components only
            raw["fg10"] = np.hypot(read(ds["x_wind_gust_10m"], lt, sy, sx), read(ds["y_wind_gust_10m"], lt, sy, sx))
        missing = set(VARS) - set(raw)
        if missing:
            raise KeyError(f"variables not in {url}: {sorted(missing)}")
        if "u10" in raw:
            raw["u10"], raw["v10"] = rotate(raw["u10"], raw["v10"], lon)
        data = {k: (("lead", "y", "x"), a.astype("f4")) for k, a in raw.items()}
        ref = float(ds["forecast_reference_time"][:])
    finally:
        ds.close()
    xr.Dataset(
        data,
        coords={"lead": ("lead", np.asarray(lt, "i2")),
                "lon": (("y", "x"), lon.astype("f8")), "lat": (("y", "x"), lat.astype("f8"))},
        attrs={"forecast_reference_time": ref, "source": url},
    ).to_netcdf(out.with_suffix(".tmp"), encoding={k: {"zlib": True, "complevel": 3} for k in VARS})
    out.with_suffix(".tmp").rename(out)


def fetch_pl(d: date, h: int, leads, windows: dict, out: Path):
    """--pl: u, v, t, z on PL_LEVELS (hPa) -> OUT/YYYY/<prefix>_YYYYMMDDTHH.nc with variables
    u850, v850, t850, z850, ... (lead, y, x); same window as the surface files. The leads are
    looked up in the file's time axis (MEPS pl: hourly to +24 h, then 3-hourly)."""
    ds, url = open_run(d, h)
    try:
        shape = (len(ds.dimensions["y"]), len(ds.dimensions["x"]))
        if shape not in windows:
            windows[shape] = window(ds)
        sy, sx = windows[shape]
        ref = float(ds["forecast_reference_time"][:])
        have = [int(round(x)) for x in (ds["time"][:] - ref) / 3600.0]
        use = [l for l in leads if l in have]
        ti = [have.index(l) for l in use]
        p = [int(round(x)) for x in ds["pressure"][:]]
        pi = [p.index(L) for L in PL_LEVELS]
        ps = slice(min(pi), max(pi) + 1)
        lon, lat = ds["longitude"][sy, sx], ds["latitude"][sy, sx]
        raw = {}
        for k, v in PL_VARS.items():
            var = ds[v]
            parts = []
            for s in as_slices(ti):
                idx = tuple(s if n == "time" else ps if n == "pressure" else sy if n == "y" else sx
                            for n in var.dimensions)
                parts.append(np.ma.filled(var[idx].astype("f4"), np.nan))
            a = np.concatenate(parts, 0)                                  # (lead, level, y, x)
            for L, j in zip(PL_LEVELS, pi):
                raw[f"{k}{L}"] = a[:, j - ps.start]
        for L in PL_LEVELS:
            raw[f"u{L}"], raw[f"v{L}"] = rotate(raw[f"u{L}"], raw[f"v{L}"], lon)
    finally:
        ds.close()
    data = {k: (("lead", "y", "x"), a.astype("f4")) for k, a in raw.items()}
    xr.Dataset(
        data,
        coords={"lead": ("lead", np.asarray(use, "i2")),
                "lon": (("y", "x"), lon.astype("f8")), "lat": (("y", "x"), lat.astype("f8"))},
        attrs={"forecast_reference_time": ref, "source": url, "levels_hPa": PL_LEVELS},
    ).to_netcdf(out.with_suffix(".tmp"), encoding={k: {"zlib": True, "complevel": 3} for k in data})
    out.with_suffix(".tmp").rename(out)


PL_VARS = {"u": "x_wind_pl", "v": "y_wind_pl", "t": "air_temperature_pl", "z": "geopotential_pl"}
PL_LEVELS = [925, 850, 700, 500]


def has_leads(path: Path, leads) -> bool:
    """An existing file counts as done only if it holds every requested lead (or the run
    is shorter: then it holds all the run has, which is not checked here)."""
    try:
        with netCDF4.Dataset(path) as ds:
            have = set(int(x) for x in ds["lead"][:])
        return set(leads) <= have or max(have) < max(leads)
    except OSError:
        return False


def with_timeout(fn, args, timeout: float = 180.0):
    """Run fn(*args) in a forked child; OPeNDAP reads can hang forever on a stalled server
    (netCDF sets no read timeout), so a child that does not finish in `timeout` s is
    killed and the attempt counts as failed."""
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    q = ctx.Queue()

    def run():
        try:
            fn(*args)
            q.put(None)
        except Exception as e:  # sent back to the parent
            q.put(f"{type(e).__name__}: {e}")

    p = ctx.Process(target=run)
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.kill()
        p.join()
        raise TimeoutError(f"no answer in {timeout:.0f} s")
    err = q.get() if not q.empty() else f"child exit code {p.exitcode}"
    if err:
        raise RuntimeError(err)


def main():
    global VARS, WIN_KM, MAX_WAIT_H
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2018-01-01")
    p.add_argument("--end", default="2025-12-31")
    p.add_argument("--inits", type=int, nargs="+", default=[0, 12])
    # hourly 0-12 h (obs-forecast: past runs vs hourly station obs), then the 6-hourly
    # leads shared with the global ML models (fusion), to MEPS's +66 h
    p.add_argument("--leads", type=int, nargs="+", default=list(range(0, 13)) + list(range(18, 67, 6)))
    p.add_argument("--model", default="meps", choices=["meps"] + list(OTHER))
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--window", default="north", choices=list(WINDOWS),
                   help="north: Northern Norway (training samples); grid: the whole 1 km map (website); "
                        "norway: mainland Norway (training on all of Norway); wide: the wide 2.5 km grid")
    p.add_argument("--timeout", type=float, default=180.0, help="seconds per run before an attempt is abandoned")
    p.add_argument("--vars", nargs="+", default=None, choices=list(VARS),
                   help="subset of the output variables (e.g. u10 v10 t2m msl for the hourly samples)")
    p.add_argument("--max-wait-h", type=float, default=48.0,
                   help="hours to wait out a thredds outage before giving up (real time: short)")
    p.add_argument("--pl", action="store_true",
                   help="pressure levels instead of the surface: u, v, t, z on PL_LEVELS (fetch_pl); "
                        "default out ROOT/<model>_pl")
    a = p.parse_args()
    MAX_WAIT_H = a.max_wait_h
    use_model(a.model)
    global URLS, OUT, GRID_DATES
    if a.pl:
        if a.model == "meps":   # the pl aggregation exists for every run of the period
            URLS = [BASE + "meps_det_pl_{d:%Y%m%d}T{h:02d}Z.ncml", BASE + "meps_det_2_5km_{d:%Y%m%d}T{h:02d}Z.nc",
                    "https://thredds.met.no/thredds/dodsC/mepslatest/meps_det_2_5km_{d:%Y%m%d}T{h:02d}Z.ncml"]
            GRID_DATES = (date(2024, 6, 16),)
        OUT = OUT.with_name(OUT.name + "_pl")
    WIN_KM = WINDOWS[a.window]
    if a.vars:
        VARS = {k: VARS[k] for k in a.vars}
    a.out = a.out or OUT
    d0, d1 = date.fromisoformat(a.start), date.fromisoformat(a.end)
    windows = {}
    d, n_ok, n_fail = d0, 0, 0
    while d <= d1:
        for h in a.inits:
            out = a.out / f"{d:%Y}" / f"{PREFIX}_{d:%Y%m%d}T{h:02d}.nc"
            if out.exists() and has_leads(out, a.leads):
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            attempt = 0
            while True:
                try:
                    t0 = time.time()
                    if not windows:  # both grids' windows, computed once in the parent
                        for g in GRID_DATES:
                            ds, _ = open_run(g, 0)
                            windows[(ds.dimensions["y"].size, ds.dimensions["x"].size)] = window(ds)
                            ds.close()
                    with_timeout(fetch_pl if a.pl else fetch, (d, h, a.leads, windows, out), a.timeout)
                    n_ok += 1
                    time.sleep(1.0)  # stay under the archive's rate limit
                    print(f"{d} {h:02d}Z ok {time.time() - t0:.0f}s", flush=True)
                    break
                except Exception as e:  # missing runs, server hiccups
                    msg = str(e).splitlines()[0][:200]
                    if not server_up():  # outage, not this run: wait, retry, don't count it
                        wait_for_server()
                        continue
                    attempt += 1
                    if attempt == 4 or "NetCDF: file not found" in msg or "404" in msg:
                        n_fail += 1
                        print(f"{d} {h:02d}Z FAIL {msg}", flush=True)
                        with open(a.out / "missing.txt", "a") as f:
                            f.write(f"{d:%Y%m%d}T{h:02d} {msg}\n")
                        break
                    # 429: the server rate-limits this client; back off for minutes
                    time.sleep((120 if "429" in msg or "Access failure" in msg else 30) * attempt)
        d += timedelta(days=1)
    print(f"done: {n_ok} ok, {n_fail} failed", flush=True)


if __name__ == "__main__":
    main()
