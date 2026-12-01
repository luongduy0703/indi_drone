#!/usr/bin/env bash
# Export the INDI commits of both PX4 worktrees as patch series in px4_patches/.
# Run after committing in PX4-Autopilot or PX4-Autopilot-v1.17, then commit px4_patches/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

export_series() {  # <px4 tree> <base ref> <output dir>
    local tree="$ROOT/$1" base="$2" out="$ROOT/px4_patches/$3"
    local base_sha
    base_sha="$(git -C "$tree" rev-parse "$base^{commit}")"
    rm -rf "$out"
    mkdir -p "$out"
    git -C "$tree" format-patch -q --no-signature --no-numbered -o "$out" "$base_sha..HEAD"
    {
        echo "branch=$(git -C "$tree" branch --show-current)"
        echo "base=$base_sha"
        echo "base_ref=$base"
        echo "head=$(git -C "$tree" rev-parse HEAD)"
    } > "$out/BASE"
    echo "$3: $(ls "$out"/*.patch | wc -l) patches on $base ($base_sha)"
}

export_series PX4-Autopilot       "$(git -C "$ROOT/PX4-Autopilot" merge-base HEAD origin/main)" main
export_series PX4-Autopilot-v1.17 v1.17.0                                                        v1.17
