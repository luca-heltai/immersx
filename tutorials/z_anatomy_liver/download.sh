#!/bin/sh
set -eu

destination=${1:-.}
archive=$(mktemp)
trap 'rm -f "$archive"' 0

curl -fLsS --retry 3 -o "$archive" \
  https://github.com/luca-heltai/immersx/releases/download/z-anatomy-liver-v1/z-anatomy-liver-v1.zip
mkdir -p "$destination"
unzip -nq "$archive" -d "$destination"
