#!/usr/bin/env bash
# Downloads the hand-labeled part of Sen1Floods11 (~ a few GB) from the public GCS bucket.
# Needs the Google Cloud SDK (gsutil). No account billing is required for this public bucket.
set -euo pipefail

DEST="${1:-data/sen1floods11/v1.1}"
mkdir -p "$DEST/data/flood_events/HandLabeled" "$DEST/splits"

gsutil -m rsync -r gs://sen1floods11/v1.1/data/flood_events/HandLabeled "$DEST/data/flood_events/HandLabeled"
gsutil -m rsync -r gs://sen1floods11/v1.1/splits "$DEST/splits"

echo "Done. Expected layout:"
echo "  $DEST/data/flood_events/HandLabeled/{S1Hand,S2Hand,LabelHand}/*.tif"
echo "  $DEST/splits/flood_handlabeled/flood_{train,valid,test,bolivia}_data.csv"
