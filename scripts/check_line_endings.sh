#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ "${FFGO_FIX_LINE_ENDINGS:-1}" != "1" ]; then
  exit 0
fi

scan_and_fix() {
  local base="$1"
  [ -d "$base" ] || return 0
  find "$base" -type f \( -name "*.sh" -o -name "*.sbatch" -o -name "*.yaml" -o -name "*.yml" \) -print0 \
    | while IFS= read -r -d '' f; do
        if grep -q $'\r' "$f"; then
          echo "Fix CRLF: $f"
          perl -pi -e 's/\r$//' "$f"
        fi
      done
}

scan_and_fix "$ROOT_DIR/scripts"
scan_and_fix "$ROOT_DIR/slurm"
scan_and_fix "$ROOT_DIR/configs"
