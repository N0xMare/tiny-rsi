#!/usr/bin/env bash
# Package and upload Track C bundle or late-arriving virgin_ood_traces.tar.gz
# Usage:
#   push_track_c_bundle.sh [--allow-no-virgin] [bucket]
#   push_track_c_bundle.sh --virgin-only [bucket]
set -euo pipefail
REPO="${TINY_RSI_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
ALLOW_NO_VIRGIN=0
VIRGIN_ONLY=0
BUCKET="${TINY_RSI_HF_BUCKET:-hf://buckets/your-org/tiny-rsi-traces}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --allow-no-virgin) ALLOW_NO_VIRGIN=1; shift ;;
    --virgin-only) VIRGIN_ONLY=1; shift ;;
    hf://*) BUCKET="${1%/}"; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

OUT_DIR="$REPO/src/runs/track_c"
mkdir -p "$OUT_DIR"
USER_LOCAL_PREFIX="$HOME/.local"
export PATH="$USER_LOCAL_PREFIX/bin:$PATH"
cd "$REPO"

if [[ $VIRGIN_ONLY == 1 ]]; then
  [ -d "src/data/virgin_ood_traces.lance" ] || { echo "missing src/data/virgin_ood_traces.lance" >&2; exit 1; }
  VTGZ="$OUT_DIR/virgin_ood_traces.tar.gz"
  tar -czf "$VTGZ" src/data/virgin_ood_traces.lance
  ls -lh "$VTGZ"
  hf buckets cp "$VTGZ" "$BUCKET/track_c/virgin_ood_traces.tar.gz"
  echo "Uploaded virgin_ood_traces.tar.gz"
  exit 0
fi

TGZ="$OUT_DIR/track_c_bundle.tar.gz"
ITEMS=(
  src/configs
  src/envs
  src/models
  src/eval
  src/scripts
  src/pyproject.toml
  src/data/splits.json
  src/data/traces.lance
  src/data/unlabeled_traces.lance
  src/data/track_c_virgin_corpus/virgin_ood_lock.json
)
if [ -d "src/data/virgin_ood_traces.lance" ]; then
  ITEMS+=(src/data/virgin_ood_traces.lance)
elif [[ $ALLOW_NO_VIRGIN == 0 ]]; then
  echo "WARNING: src/data/virgin_ood_traces.lance missing! Pass --allow-no-virgin to upload Stage 1+2 bundle now." >&2
  exit 1
fi

echo "Packing ${#ITEMS[@]} paths into $TGZ ..."
tar --exclude='__pycache__' --exclude='*.pyc' -czf "$TGZ" "${ITEMS[@]}"
sha256sum "$TGZ" | awk '{print $1}' > "${TGZ}.sha256"
ls -lh "$TGZ" "${TGZ}.sha256"
echo "SHA256: $(cat "${TGZ}.sha256")"

echo "Uploading to $BUCKET/track_c/ ..."
hf buckets cp "$TGZ" "$BUCKET/track_c/track_c_bundle.tar.gz"
hf buckets cp "${TGZ}.sha256" "$BUCKET/track_c/track_c_bundle.tar.gz.sha256"
echo "Track C bundle upload complete."
