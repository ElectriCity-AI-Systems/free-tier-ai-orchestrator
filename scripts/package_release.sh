#!/usr/bin/env bash
# Build a source release tarball without secrets or generated caches.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VERSION="$(grep -m1 '^__version__' orchestrator/__init__.py | sed -E 's/.*"([^"]+)".*/\1/')"
OUT="dist/free-tier-ai-orchestrator-${VERSION}.tar.gz"

mkdir -p dist
tar \
  --exclude='./.env' \
  --exclude='./.git' \
  --exclude='./dist' \
  --exclude='*/__pycache__' \
  --exclude='*.pyc' \
  -czf "$OUT" .

printf 'Wrote %s\n' "$OUT"
