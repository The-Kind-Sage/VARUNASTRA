r"""Export Sentinel-1 VV/VH (dB), optionally stacked with a cloud-masked Sentinel-2 L1C composite,
from Google Earth Engine to Google Drive, ready for ``python -m src.predict``.

Band order matches Sen1Floods11, so the files feed the models directly:
    default     -> 2 bands:  VV, VH (dB)                                   for s1 models
    --with_s2   -> 15 bands: VV, VH, B1 B2 B3 B4 B5 B6 B7 B8 B8A B9 B10 B11 B12
                   (S2 L1C reflectance x10000)                            for s1s2 models

Examples (Koshi river, Nepal, monsoon 2024):
    python scripts/export_s1_gee.py --bbox 86.8 26.3 87.3 26.8 --start 2024-08-01 --end 2024-08-15 \
        --project my-gee-project
    python scripts/export_s1_gee.py --bbox 86.8 26.3 87.3 26.8 --start 2024-08-01 --end 2024-08-15 \
        --project my-gee-project --with_s2 --s2_start 2024-07-28 --s2_end 2024-08-18

Requires: pip install earthengine-api, then `earthengine authenticate` once.

Notes
- COPERNICUS/S1_GRD is already terrain-corrected and in dB. If several passes fall in the window,
  mosaic() keeps the most recent pixel on top; use a short window around the flood date.
- S2 uses COPERNICUS/S2_HARMONIZED (L1C, like Sen1Floods11). Newer scenes are shifted to match the
  old radiometric scale, so values stay comparable with the training data. Clouds are masked per scene
  with s2cloudless (COPERNICUS/S2_CLOUD_PROBABILITY >= --cloud_prob). Cloud shadows are masked too
  (dark NIR pixels within --shadow_dist_km of a cloud, along the sun's shadow direction), because
  shadows look like water to an optical model; turn this off with --no_shadow_mask. The mask is grown
  by --mask_buffer_m to catch hazy edges. The clear pixels are mosaicked with the most recent on top.
- Pixels with no clear S2 observation in the window are written as 0, which is the same as
  "no optical data" in training (models trained with optical_dropout handle it, at reduced accuracy).
  Pixels with no S1 coverage are written as -9999 and flagged as nodata in the file.
- S2 rarely images the same day as S1, and a wide S2 window can mix pre- and post-flood views:
  keep --s2_start/--s2_end as close to the S1 dates as cloud cover allows.
"""
from __future__ import annotations

import argparse
import sys

S2_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]
NODATA = -9999


def sentinel1(ee, region, start, end):
    """(filtered collection, most-recent-on-top mosaic of S1 IW VV+VH in dB)."""
    coll = (ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(region)
            .filterDate(start, end)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
            .select(["VV", "VH"])
            .sort("system:time_start"))
    return coll, coll.mosaic().toFloat()


def sentinel2(ee, region, start, end, cloud_prob, shadows=True, nir_dark=0.15, shadow_dist_km=2.0,
              buffer_m=50):
    """Cloud- and shadow-masked, most-recent-on-top mosaic of S2 L1C (13 bands, reflectance x10000).

    Per scene (following Google's s2cloudless tutorial):
      cloud  = s2cloudless probability >= cloud_prob
      shadow = dark in NIR (B8 < nir_dark) AND within shadow_dist_km of a cloud in the direction
               the sun casts shadows (from MEAN_SOLAR_AZIMUTH_ANGLE)
    The combined mask is cleaned of single pixels and grown by buffer_m to catch hazy cloud edges.
    L1C has no scene-classification water layer, so dark water inside a shadow zone is masked too;
    that only removes optical data there (written as 0) and the model falls back on radar.
    """
    s2 = (ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
          .filterBounds(region).filterDate(start, end).select(S2_BANDS))
    probs = ee.ImageCollection("COPERNICUS/S2_CLOUD_PROBABILITY").filterBounds(region).filterDate(start, end)
    joined = ee.Join.saveFirst("cloud").apply(
        primary=s2, secondary=probs,
        condition=ee.Filter.equals(leftField="system:index", rightField="system:index"))

    def mask_scene(img):
        img = ee.Image(img)
        is_cloud = ee.Image(img.get("cloud")).select("probability").gte(cloud_prob)
        bad = is_cloud
        if shadows:
            dark = img.select("B8").lt(nir_dark * 1e4)
            shadow_azimuth = ee.Number(90).subtract(ee.Number(img.get("MEAN_SOLAR_AZIMUTH_ANGLE")))
            # distance is in pixels at the 100 m reprojection scale -> km * 10
            in_shadow_zone = (is_cloud.directionalDistanceTransform(shadow_azimuth, shadow_dist_km * 10)
                              .reproject(crs=img.select(0).projection(), scale=100)
                              .select("distance").mask())
            bad = bad.Or(in_shadow_zone.And(dark))
        if buffer_m > 0:
            bad = (bad.focalMin(2).focalMax(buffer_m * 2 / 20)
                   .reproject(crs=img.select(0).projection(), scale=20))
        return img.updateMask(bad.Not())

    coll = ee.ImageCollection(joined).map(mask_scene).sort("system:time_start")
    return s2, coll.mosaic().toFloat()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("W", "S", "E", "N"),
                   help="lon/lat bounding box in degrees")
    p.add_argument("--start", required=True, help="S1 window start YYYY-MM-DD (inclusive)")
    p.add_argument("--end", required=True, help="S1 window end YYYY-MM-DD (exclusive)")
    p.add_argument("--with_s2", action="store_true",
                   help="also export a cloud-masked S2 L1C composite: 15-band file for s1s2 models")
    p.add_argument("--s2_start", default=None, help="S2 window start (default: --start)")
    p.add_argument("--s2_end", default=None, help="S2 window end (default: --end)")
    p.add_argument("--cloud_prob", type=float, default=50,
                   help="mask S2 pixels with s2cloudless probability >= this (0-100, default 50)")
    p.add_argument("--no_shadow_mask", action="store_true", help="mask clouds only, not cloud shadows")
    p.add_argument("--nir_dark", type=float, default=0.15,
                   help="shadow candidate if B8 reflectance < this (default 0.15)")
    p.add_argument("--shadow_dist_km", type=float, default=2.0,
                   help="max distance from a cloud to search for its shadow, km (default 2)")
    p.add_argument("--mask_buffer_m", type=float, default=50,
                   help="grow the cloud/shadow mask by this many metres (default 50; 0 = off)")
    p.add_argument("--project", default=None, help="Google Cloud project registered for Earth Engine")
    p.add_argument("--crs", default="EPSG:32645", help="default UTM 45N (Nepal)")
    p.add_argument("--scale", type=float, default=10, help="metres per pixel")
    p.add_argument("--folder", default="flood_s1", help="Google Drive folder")
    p.add_argument("--name", default=None, help="file name prefix (default s1[s2]_<start>_<end>)")
    args = p.parse_args(argv)

    import ee
    ee.Initialize(project=args.project) if args.project else ee.Initialize()

    region = ee.Geometry.Rectangle(args.bbox, proj="EPSG:4326", geodesic=False)
    fmt_date = lambda t: ee.Date(t).format("YYYY-MM-dd HH:mm")  # noqa: E731

    s1_coll, s1 = sentinel1(ee, region, args.start, args.end)
    n1 = s1_coll.size().getInfo()
    if n1 == 0:
        print("No Sentinel-1 IW VV+VH scenes for that bbox/date range.", file=sys.stderr)
        return 1
    print(f"S1: {n1} scenes: {s1_coll.aggregate_array('system:time_start').map(fmt_date).getInfo()}")
    image = s1.unmask(NODATA)  # no S1 coverage -> nodata

    if args.with_s2:
        s2_start, s2_end = args.s2_start or args.start, args.s2_end or args.end
        s2_coll, s2 = sentinel2(ee, region, s2_start, s2_end, args.cloud_prob, shadows=not args.no_shadow_mask,
                                nir_dark=args.nir_dark, shadow_dist_km=args.shadow_dist_km,
                                buffer_m=args.mask_buffer_m)
        n2 = s2_coll.size().getInfo()
        if n2 == 0:
            print(f"No Sentinel-2 scenes in {s2_start}..{s2_end}; widen --s2_start/--s2_end "
                  "or export S1 only and use an s1 model.", file=sys.stderr)
            return 1
        print(f"S2: {n2} scenes: {s2_coll.aggregate_array('system:time_start').map(fmt_date).getInfo()}")
        clear = s2.select("B2").mask().gt(0).reduceRegion(
            ee.Reducer.mean(), region, scale=100, bestEffort=True).get("B2").getInfo()
        clear = clear or 0.0
        what = "cloud masking" if args.no_shadow_mask else "cloud + shadow masking"
        print(f"S2 clear-pixel coverage after {what}: {100 * clear:.1f}% of the bbox")
        if clear < 0.5:
            print("  warning: mostly no usable optical data; an s1 (radar-only) model is likely "
                  "more accurate for this scene.")
        image = image.addBands(s2.unmask(0))  # no clear S2 -> 0 = "no optical data", as in training

    prefix = "s1s2" if args.with_s2 else "s1"
    name = args.name or f"{prefix}_{args.start}_{args.end}"
    task = ee.batch.Export.image.toDrive(
        image=image.clip(region), description=name, folder=args.folder, fileNamePrefix=name,
        region=region, scale=args.scale, crs=args.crs, maxPixels=1e13, fileFormat="GeoTIFF",
        formatOptions={"noData": NODATA})
    task.start()
    nb = 15 if args.with_s2 else 2
    print(f"Started export task {task.id} -> Google Drive/{args.folder}/{name}.tif ({nb} bands) "
          f"(track it at https://code.earthengine.google.com/tasks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
