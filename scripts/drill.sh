#!/usr/bin/env bash
# Live-change drills on the sample market (docs/defense-notes.md, section 2).
# Usage: bash scripts/drill.sh [1-6]   (no argument runs all six)
set -euo pipefail
cd "$(dirname "$0")/.."
run() { uv run --frozen "$@"; }
drill() {
  case "$1" in
    1) echo "== 1. target coverage 90% -> 95%"; run python scripts/drill.py 1 ;;
    2) echo "== 2. issuer downgraded two notches"; run python scripts/drill.py 2 ;;
    3) echo "== 3. +100 bps parallel rate shock"; run lantern stress --scenario rate_shock --out out/drill ;;
    4) echo "== 4. liquidity drought, 30 days without trades"; run lantern stress --scenario liquidity_drought --out out/drill ;;
    5) echo "== 5. semi-annual ACT/ACT -> annual 30/360"; run python scripts/drill.py 5 ;;
    6) echo "== 6. new issuer with no history"; run python scripts/drill.py 6 ;;
    *) echo "unknown drill $1" >&2; exit 2 ;;
  esac
}
if [ $# -gt 0 ]; then drill "$1"; else for n in 1 2 3 4 5 6; do drill "$n"; done; fi
