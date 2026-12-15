#!/usr/bin/env bash
# Ubuntu runners can select an amd64v3 package or shadow /usr/bin/zstd on PATH.
set -euo pipefail
: "${RUNNER_TEMP:?}" "${GITHUB_PATH:?}"
apt=(sudo apt-get -o APT::Architecture-Variants=amd64v1)
"${apt[@]}" update
"${apt[@]}" install -y --no-install-recommends --reinstall 'zstd=1.5.7+*'

# Make tests, delta generation and the installer use the same baseline executable.
stage=$(mktemp -d "$RUNNER_TEMP/zstd.XXXXXXXX")
python3 -I -B "$(dirname "$0")/installer_tools.py" "$stage"
sha256sum "$stage/tools/zstd"
echo "$stage/tools" >> "$GITHUB_PATH"
