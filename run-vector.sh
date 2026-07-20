#!/usr/bin/env sh
# Launch the desktop harness in VECTOR mode (MVT tiles).
# Built with --release on purpose: low-zoom MVT tiles are large and debug
# tessellation is very slow.
#
#   ./run-vector.sh                       # default server http://localhost:3000
#   TILE_URL=http://host/{z}/{x}/{y} ./run-vector.sh       # custom server
#   RUST_LOG='info,osm_tile_engine=debug' ./run-vector.sh  # see telemetry
#
# Extra args are forwarded to cargo.
set -e
cd "$(dirname "$0")"

# NB: don't use ${VAR:=...} here — the {z}/{x}/{y} braces contain '}' which
# would prematurely close the parameter expansion. Single-quoted plain assign.
if [ -z "${TILE_URL}" ]; then
  TILE_URL='http://localhost:3000/planet_osm_line/{z}/{x}/{y}'
fi
export TILE_FORMAT=vector
export TILE_URL

exec cargo run --release -p osm-tile-engine --example desktop --features desktop,vector "$@"
