#!/bin/sh
set -eu

case "${0##*-}" in
  release) config=Release; immersx_prefix=/opt/immersx ;;
  debug) config=Debug; immersx_prefix=/opt/immersx-debug ;;
  *) exit 2 ;;
esac
sdk=/opt/dealiix/coral/$config
export LD_LIBRARY_PATH="$sdk/lib/$config:/opt/metric-flow-x/lib:$immersx_prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
binary="$sdk/bin/$config/coral-cpp"
# Older image tags provide the same CLI under its former name.
if [ ! -x "$binary" ]; then
  binary="$sdk/bin/$config/coral"
fi
exec "$binary" "$@"
