#!/usr/bin/env sh
# Launch the desktop harness in RASTER mode (PNG tiles), RELEASE build.
#
#   ./run-raster-release.sh                       # default server http://localhost:8080
#   TILE_URL=http://host/{z}/{x}/{y}.png ./run-raster-release.sh   # custom server
#   RUST_LOG='info,osm_tile_engine=debug' ./run-raster-release.sh  # see telemetry
#   OSM_MARKER_FRAME_TRACE=1 ./run-raster-release.sh               # log frames >16ms
#
# Extra args are forwarded to cargo, e.g. ./run-raster-release.sh -- <example-args>
set -e
cd "$(dirname "$0")"

# NB: don't use ${VAR:=...} here — the {z}/{x}/{y} braces contain '}' which
# would prematurely close the parameter expansion. Single-quoted plain assign.
if [ -z "${TILE_URL}" ]; then
  TILE_URL='http://localhost:8080/tile/{z}/{x}/{y}.png'
fi
export TILE_FORMAT=raster
export TILE_URL

exec cargo run --release -p osm-tile-engine --example desktop --features desktop "$@"
