#!/usr/bin/env sh
# Launch the desktop harness in RASTER mode (PNG tiles).
#
#   ./run-raster.sh                       # default server http://localhost:8080
#   TILE_URL=http://host/{z}/{x}/{y}.png ./run-raster.sh   # custom server
#   RUST_LOG='info,osm_tile_engine=debug' ./run-raster.sh  # see telemetry
#
# Extra args are forwarded to cargo, e.g. ./run-raster.sh --release
set -e
cd "$(dirname "$0")"

# NB: don't use ${VAR:=...} here — the {z}/{x}/{y} braces contain '}' which
# would prematurely close the parameter expansion. Single-quoted plain assign.
if [ -z "${TILE_URL}" ]; then
  TILE_URL='http://localhost:8080/tile/{z}/{x}/{y}.png'
fi
export TILE_FORMAT=raster
export TILE_URL

exec cargo run -p osm-tile-engine --example desktop --features desktop "$@"
