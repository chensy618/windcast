"""The 1 km terrain grid of the website, widened east so that it holds the whole map area
(web/pipeline/area.py AREA, 64.8-71.4 N, 11-31.8 E).

    python scripts/build_terrain_wide.py          # CPU node, internet for Copernicus

The grid of static/terrain_descriptors_1km.npz (1033 x 964 cells) is the 1 km grid of the MEPS
Lambert projection (tangent at 63 N, central meridian 15 E, sphere R 6371 km; fitted to its lat / lon
to 0.5 m). The map area reaches column 1126 of it, so the grid is extended to W_WIDE columns with
the same rows and origin: every cell of the old grid keeps its index and its 28 descriptors, so
the station values of cache/station_terrain.npz (used in training) stay as they are.

The new columns (mostly Finland, Sweden and Russia; Copernicus GLO-90 outside Norway) get the
descriptors of scripts/build_terrain_norway.py, computed on its regular 1 km grid of the windcast
plane over the new cells + MARGIN_KM and interpolated bilinearly to the new cell centres.
Printed: how well that build matches the old descriptors on the old grid's last columns.

Writes ROOT/static/terrain_descriptors_1km_wide.npz  fields (28, 1033, W_WIDE), names, lat, lon, xy
"""
import sys
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.ndimage import map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_terrain_norway as btn  # noqa: E402
from windcast.geo import to_plane  # noqa: E402

ROOT = btn.ROOT
OLD = ROOT / "static" / "terrain_descriptors_1km.npz"
OUT = ROOT / "static" / "terrain_descriptors_1km_wide.npz"
LCC = "+proj=lcc +lat_0=63 +lon_0=15 +lat_1=63 +lat_2=63 +R=6371000"
X0_LCC, Y0_LCC, DX = -338442.2, 16678.0, 1000.0     # m: centre of cell (0, 0), spacing (rows north)
W_WIDE = 1140                                       # the map area ends at column ~1126
MARGIN_KM = 40                                      # > the 30 km / 10 km context of the 1 km descriptors
CHECK_COLS = 30                                     # old columns also built here, for the comparison


def main():
    old = np.load(OLD, allow_pickle=True)
    names = [str(x) for x in old["names"]]
    F_old = old["fields"]
    H, W = old["lat"].shape
    jj, ii = np.meshgrid(np.arange(W_WIDE), np.arange(H))
    lon, lat = Transformer.from_crs(LCC, "EPSG:4326", always_xy=True).transform(
        X0_LCC + jj * DX, Y0_LCC + ii * DX)
    d = max(np.abs(lat[:, :W] - old["lat"]).max(), np.abs(lon[:, :W] - old["lon"]).max())
    assert d < 1e-4, f"the Lambert grid does not reproduce the old cells ({d:.2e} deg)"
    xy = to_plane(lon, lat)                                                    # (H, W_WIDE, 2) km

    # the norway build over the new columns (and CHECK_COLS old ones) + MARGIN_KM
    sel = xy[:, W - CHECK_COLS:]
    btn.X0 = float(np.floor(sel[..., 0].min() - MARGIN_KM))
    btn.X1 = float(np.ceil(sel[..., 0].max() + MARGIN_KM))
    btn.Y0 = float(np.floor(sel[..., 1].min() - MARGIN_KM))
    btn.Y1 = float(np.ceil(sel[..., 1].max() + MARGIN_KM))
    btn.log(f"box x {btn.X0:.0f} .. {btn.X1:.0f}, y {btn.Y0:.0f} .. {btn.Y1:.0f} km")
    Fn, nn, xyn, _, _ = btn.descriptors()
    assert nn == names, "descriptor order differs"
    # bilinear on the regular grid of the box (cell centres X0 + 0.5 + k, rows north)
    fi = sel[..., 1] - (btn.Y0 + 0.5)
    fj = sel[..., 0] - (btn.X0 + 0.5)
    S = np.stack([map_coordinates(f.astype(np.float64), [fi, fj], order=1, mode="nearest") for f in Fn]).astype(np.float32)

    print(f"norway build vs old descriptors on the old grid's last {CHECK_COLS} columns:")
    print("  descriptor       corr  mean(new)  mean(old)")
    for k, n in enumerate(names):
        a, b = S[k, :, :CHECK_COLS].ravel(), F_old[k, :, W - CHECK_COLS:].ravel()
        print(f"  {n:14s} {np.corrcoef(a, b)[0, 1]:6.3f} {a.mean():10.3f} {b.mean():10.3f}")

    F = np.concatenate([F_old, S[:, :, CHECK_COLS:]], 2)
    lat[:, :W], lon[:, :W], xy[:, :W] = old["lat"], old["lon"], old["xy"]     # the old cells exactly as stored
    assert F.shape == (len(names), H, W_WIDE) and np.isfinite(F).all()
    np.savez_compressed(OUT, fields=F, names=np.array(names), lat=lat.astype(np.float32),
                        lon=lon.astype(np.float32), xy=xy.astype(np.float32))
    btn.log(OUT, F.shape)


if __name__ == "__main__":
    main()
