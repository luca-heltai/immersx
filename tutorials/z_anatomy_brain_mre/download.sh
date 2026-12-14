#!/bin/sh
set -eu

bundle=z-anatomy-brain-mre-v1
checksum=2ff702f656ad09520966964d963b8b3a46c72fe332d832311a5181e816cd4ed8
url="https://github.com/luca-heltai/immersx/releases/download/$bundle/$bundle.zip"

if [ "$#" -gt 1 ]; then
    printf 'Usage: %s [destination-directory]\n' "$0" >&2
    exit 2
fi

destination=${1:-.}
case "$destination" in
    /*) ;;
    *) destination="./$destination" ;;
esac
mkdir -p "$destination"
cd "$destination"

if [ -e "$bundle" ] || [ -L "$bundle" ]; then
    printf 'Already exists: %s/%s\n' "$(pwd)" "$bundle" >&2
    exit 1
fi

lock="./.$bundle.download"
if ! mkdir "$lock"; then
    printf 'Cannot stage the download in %s/%s\n' "$(pwd)" "$lock" >&2
    exit 1
fi
trap 'rm -rf "$lock"' 0
trap 'exit 1' HUP INT TERM

archive="$lock/$bundle.zip"
curl --fail --location --silent --show-error --retry 3 --output "$archive" "$url"
if command -v sha256sum >/dev/null 2>&1; then
    printf '%s  %s\n' "$checksum" "$archive" | sha256sum -c -
else
    printf '%s  %s\n' "$checksum" "$archive" | shasum -a 256 -c -
fi

unzip -q "$archive" -d "$lock"
mv "$lock/$bundle" "./$bundle"
printf 'Ready in %s/%s\n' "$(pwd)" "$bundle"
