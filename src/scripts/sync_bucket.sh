#!/usr/bin/env bash
# sync_bucket.sh -- tiny-rsi <-> private HF Storage Bucket (Worker 5B, Phase 3). CPU/network only, never touches the GPU.
#
#   src/scripts/sync_bucket.sh push-traces          # data/traces.lance -> $BUCKET/traces.lance, data/splits.json -> $BUCKET/splits.json
#   src/scripts/sync_bucket.sh push-bundle          # build runs/phase3/phase3_bundle.tar.gz (+.sha256) -> $BUCKET/phase3/
#   src/scripts/sync_bucket.sh build-bundle         # only build the tarball locally (no upload)
#   src/scripts/sync_bucket.sh pull-phase3 <gpu_tag>  # $BUCKET/phase3/<gpu_tag>/ -> src/runs/phase3/<gpu_tag>/
#   src/scripts/sync_bucket.sh ls [prefix]          # recursive listing
#
# Env: BUCKET (default $TINY_RSI_HF_BUCKET, else hf://buckets/your-org/tiny-rsi-traces), DRY_RUN=1 (print hf commands, don't execute).
# Auth: the `hf` CLI reads HF_TOKEN or ~/.cache/huggingface/token itself; this script never reads, prints or stores a token.
set -euo pipefail

BUCKET="${BUCKET:-${TINY_RSI_HF_BUCKET:-hf://buckets/your-org/tiny-rsi-traces}}"
BUCKET="${BUCKET%/}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JEPA_LAB="$(cd "$HERE/.." && pwd)"
REPO="$(cd "$JEPA_LAB/.." && pwd)"
BUNDLE="$JEPA_LAB/runs/phase3/phase3_bundle.tar.gz"
HF="${HF_BIN:-$(command -v hf || true)}"

die() { echo "sync_bucket: $*" >&2; exit 1; }
run() { echo "+ $*" >&2; if [[ "${DRY_RUN:-0}" != 1 ]]; then "$@"; fi; }
need_hf() { [[ -n "$HF" ]] || die "hf CLI not found (pip install 'huggingface_hub>=2.7')"; }
bucket_id() { local b="${BUCKET#hf://buckets/}"; echo "${b%%/*}/$(echo "$b" | cut -d/ -f2)"; }

# members of the bundle, relative to the repo root (ONLY these)
BUNDLE_MEMBERS=(
  src/configs src/envs src/models src/eval src/scripts src/pyproject.toml src/data/splits.json
  src/runs/phase3/corpus_360 src/runs/phase3/ood_transfer_60.json
  src/runs/phase2/jepa_ab2/best_jepa_ab2.pt src/runs/phase2/supervised_ab2/best_supervised_ab2.pt
)

build_bundle() {
  for m in "${BUNDLE_MEMBERS[@]}"; do [[ -e "$REPO/$m" ]] || die "missing bundle member $m (run make_phase3_subset.py first?)"; done
  [[ -f "$REPO/src/runs/phase3/corpus_360/index.json" ]] || die "corpus_360/index.json missing"
  local tmp="$BUNDLE.tmp"
  mkdir -p "$(dirname "$BUNDLE")"
  # reproducible tarball: sorted names, fixed mtime/owner, gzip -n; no caches / venvs / bytecode
  tar -C "$REPO" --sort=name --mtime='@0' --owner=0 --group=0 --numeric-owner \
      --exclude='__pycache__' --exclude='*.pyc' --exclude='.venv' --exclude='.pytest_cache' --exclude='*.tmp' \
      -cf - "${BUNDLE_MEMBERS[@]}" | gzip -n -6 > "$tmp"
  mv "$tmp" "$BUNDLE"
  (cd "$(dirname "$BUNDLE")" && sha256sum "$(basename "$BUNDLE")" > "$(basename "$BUNDLE").sha256")
  echo "bundle: $BUNDLE ($(du -h "$BUNDLE" | cut -f1), $(tar -tzf "$BUNDLE" | wc -l) entries, sha256 $(cut -d' ' -f1 "$BUNDLE.sha256"))" >&2
}

cmd="${1:-}"; shift || true
case "$cmd" in
  push-traces)
    need_hf
    [[ -d "$JEPA_LAB/data/traces.lance/_versions" ]] || die "no Lance dataset at src/data/traces.lance"
    run "$HF" buckets sync --delete "$JEPA_LAB/data/traces.lance" "$BUCKET/traces.lance"
    run "$HF" buckets cp "$JEPA_LAB/data/splits.json" "$BUCKET/splits.json"
    ;;
  build-bundle)
    build_bundle
    ;;
  push-bundle)
    need_hf
    build_bundle
    run "$HF" buckets cp "$BUNDLE" "$BUCKET/phase3/phase3_bundle.tar.gz"
    run "$HF" buckets cp "$BUNDLE.sha256" "$BUCKET/phase3/phase3_bundle.tar.gz.sha256"
    ;;
  pull-phase3)
    need_hf
    tag="${1:-}"; [[ "$tag" =~ ^[A-Za-z0-9._-]+$ ]] || die "usage: pull-phase3 <gpu_tag>  (e.g. a100 | g4 | h100)"
    [[ "${DRY_RUN:-0}" == 1 ]] || mkdir -p "$JEPA_LAB/runs/phase3/$tag"
    run "$HF" buckets sync "$BUCKET/phase3/$tag" "$JEPA_LAB/runs/phase3/$tag"
    ;;
  ls)
    need_hf
    run "$HF" buckets ls "$(bucket_id)${1:+/$1}" -R
    ;;
  ""|-h|--help|help)
    sed -n '2,13p' "$0"; exit 0
    ;;
  *) die "unknown subcommand '$cmd' (push-traces | push-bundle | build-bundle | pull-phase3 <gpu_tag> | ls [prefix])" ;;
esac
