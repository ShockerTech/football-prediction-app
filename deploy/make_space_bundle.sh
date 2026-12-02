#!/usr/bin/env bash
# Assemble the minimal set of files the Hugging Face Space needs.
# Usage: bash deploy/make_space_bundle.sh [output_dir]
set -euo pipefail
OUT="${1:-space_bundle}"
rm -rf "$OUT"
mkdir -p "$OUT/app"
cp Dockerfile requirements-api.txt "$OUT"/
cp app/__init__.py app/web.py app/board.py app/schemas.py app/supabase_rest.py "$OUT/app/"
cp deploy/space_README.md "$OUT/README.md"
echo "Space bundle ready in $OUT/"
