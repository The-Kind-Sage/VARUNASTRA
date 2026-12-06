"""Export a Sentinel-1 VV/VH (dB) GeoTIFF for your own area and dates, ready for src/predict.py.

Same product Sen1Floods11 was built from (COPERNICUS/S1_GRD on Google Earth Engine), so the
input matches what the model saw during training.

    earthengine authenticate
    python scripts/export_s1_gee.py --project my-gcp-project \
        --bbox 85.20 27.60 85.45 27.80 --start 2024-09-26 --end 2024-10-02 --name kathmandu_flood

The file lands in your Google Drive folder "flood_exports".
"""
import argparse

import ee


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True, help="Google Cloud project registered for Earth Engine")
    ap.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("W", "S", "E", "N"))
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--name", default="s1_scene")
    ap.add_argument("--orbit", choices=["ASCENDING", "DESCENDING", "ANY"], default="ANY")
    a = ap.parse_args()

    ee.Initialize(project=a.project)
    aoi = ee.Geometry.Rectangle(a.bbox)
    col = (ee.ImageCollection("COPERNICUS/S1_GRD")
           .filterBounds(aoi).filterDate(a.start, a.end)
           .filter(ee.Filter.eq("instrumentMode", "IW"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))
    if a.orbit != "ANY":
        col = col.filter(ee.Filter.eq("orbitProperties_pass", a.orbit))
    n = col.size().getInfo()
    if n == 0:
        raise SystemExit("No Sentinel-1 scenes for that area/date range; widen the dates.")
    print(f"{n} scene(s) found; exporting the mosaic (latest on top)")
    img = col.sort("system:time_start").mosaic().select(["VV", "VH"]).clip(aoi).toFloat()

    task = ee.batch.Export.image.toDrive(image=img, description=a.name, folder="flood_exports",
                                         fileNamePrefix=a.name, region=aoi, scale=10,
                                         crs="EPSG:32645", maxPixels=1e10)  # UTM 45N fits Nepal; change elsewhere
    task.start()
    print("Export started. Track it at https://code.earthengine.google.com/tasks")


if __name__ == "__main__":
    main()
