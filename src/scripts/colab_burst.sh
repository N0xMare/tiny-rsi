#!/usr/bin/env bash
# colab_burst.sh -- zero-LLM-cost deterministic Colab GPU poller + launcher for the Phase 3 worker (Worker 5B).
#
#   src/scripts/colab_burst.sh --gpu A100
#   src/scripts/colab_burst.sh --gpu G4 --poll-minutes 12 --fallback H100
#   src/scripts/colab_burst.sh --gpu G4 --poll-minutes 12 --fallback H100 --dry-run [--simulate-capacity-fail N]
#
# Options: --gpu <G4|A100|H100|L4|T4> (default A100)  --poll-minutes N (default 0: single attempt)
#          --poll-interval-s S (default 75, deterministic jitter in [-15,+15] s)  --fallback <H100|A100|none> (default none)
#          --gpu-tag TAG (default lower(gpu); auto-switched to lower(fallback) on fallback)  --harvest-kernels N (360)
#          --transfer-kernels N (60)  --bucket URI  --min-balance CU (default 1250 = 50% of 2495)  --timeout-s S (colab
#          no-output timeout, default 1800; the worker heartbeats every 60 s)  --max-wall-min M (worker budget, default 330)
#          --dry-run (no VM is allocated; `colab usage` is still queried read-only; ledger -> cu_ledger.dryrun.jsonl)
#          --simulate-capacity-fail N (dry-run only: pretend the first N attempts hit "capacity unavailable")
# Safety: aborts if `colab usage` balance < --min-balance (checked before EVERY attempt) or unparsable. Retries ONLY when the
#   allocation itself failed (no "Session READY" in the output) -- a script that started is never relaunched.
# Secrets: HF token from $HF_TOKEN, `hf auth token`, or ~/.cache/huggingface/token; passed to the VM via `colab run --env`
#   (visible to local `ps` for the run's duration, never echoed); scrubbed afterwards from colab-cli's local history/log;
#   never written to the ledger or logs (output is filtered).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JEPA_LAB="$(cd "$HERE/.." && pwd)"
REPO="$(cd "$JEPA_LAB/.." && pwd)"
WORKER="$HERE/colab_phase3_worker.py"
OUTDIR="$JEPA_LAB/runs/phase3"

GPU="A100"; POLL_MIN=0; POLL_INT=75; FALLBACK="NONE"; TAG=""; HK=360; TK=60; HIGH_MEM=0
BUCKET="${TINY_RSI_HF_BUCKET:-hf://buckets/your-org/tiny-rsi-traces}"; MIN_BAL=1250.0; TIMEOUT_S=1800; MAX_WALL=330; DRY=0; SIM_FAIL=0
die() { echo "colab_burst: $*" >&2; exit 2; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="${2^^}"; shift 2 ;;
    --poll-minutes) POLL_MIN="$2"; shift 2 ;;
    --poll-interval-s) POLL_INT="$2"; shift 2 ;;
    --fallback) FALLBACK="${2^^}"; shift 2 ;;
    --gpu-tag) TAG="${2,,}"; shift 2 ;;
    --harvest-kernels) HK="$2"; shift 2 ;;
    --transfer-kernels) TK="$2"; shift 2 ;;
    --bucket) BUCKET="${2%/}"; shift 2 ;;
    --min-balance) MIN_BAL="$2"; shift 2 ;;
    --timeout-s) TIMEOUT_S="$2"; shift 2 ;;
    --max-wall-min) MAX_WALL="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --high-mem) HIGH_MEM=1; shift ;;
    --no-high-mem) HIGH_MEM=0; shift ;;
    --simulate-capacity-fail) SIM_FAIL="$2"; shift 2 ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) die "unknown argument $1" ;;
  esac
done
[[ "$GPU" =~ ^(G4|A100|H100|L4|T4)$ ]] || die "--gpu must be G4|A100|H100|L4|T4"
[[ "$FALLBACK" =~ ^(H100|A100|G4|L4|NONE)$ ]] || die "--fallback must be H100|A100|G4|L4|none"
[[ "$HK$TK$POLL_INT$TIMEOUT_S" =~ ^[0-9]+$ ]] || die "numeric args expected"
[[ -z "$TAG" || "$TAG" =~ ^[a-z0-9._-]+$ ]] || die "bad --gpu-tag"
[[ -z "$TAG" ]] && TAG="${GPU,,}"
[[ -f "$WORKER" ]] || die "missing $WORKER"
command -v colab >/dev/null || die "colab CLI not found"
mkdir -p "$OUTDIR"
LEDGER="$OUTDIR/cu_ledger.jsonl"; [[ $DRY == 1 ]] && LEDGER="$OUTDIR/cu_ledger.dryrun.jsonl"
RUN_ID="p3-$(date -u +%Y%m%dT%H%M%SZ)-$$"

balance() {  # prints the CU balance (float) or nothing
  colab usage 2>/dev/null | sed -n 's/.*Current balance:[[:space:]]*\([0-9][0-9.]*\)[[:space:]]*compute units.*/\1/p' | head -1
}
ledger() {  # key=value pairs -> one JSON line (values typed by python), never contains the token
  python3 - "$LEDGER" "$@" <<'PY'
import json, sys, time
path, kv = sys.argv[1], sys.argv[2:]
rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
for x in kv:
  k, v = x.split("=", 1)
  try: v = json.loads(v)
  except Exception: pass
  rec[k] = v
open(path, "a").write(json.dumps(rec) + "\n")
print(json.dumps(rec), file=sys.stderr)
PY
}
get_token() {
  if [[ -n "${HF_TOKEN:-}" ]]; then printf '%s' "$HF_TOKEN"; return; fi
  local t; t="$(hf auth token 2>/dev/null | tail -1 | tr -d '[:space:]' || true)"
  if [[ "$t" =~ ^hf_[A-Za-z0-9._-]+$ ]]; then printf '%s' "$t"; return; fi
  [[ -f "$HOME/.cache/huggingface/token" ]] && tr -d '[:space:]' < "$HOME/.cache/huggingface/token"
}
scrub_colab_local() {  # remove the token from colab-cli's local per-session history + log (token via env, not argv)
  [[ -n "${_TOK:-}" ]] || return 0
  _TOKX="$_TOK" python3 - "$1" <<'PY'
import os, sys, glob
tok, sess = os.environ["_TOKX"], sys.argv[1]
base = os.path.expanduser("~/.config/colab-cli")
n = 0
for p in [os.path.join(base, "history", f"{sess}.jsonl"), os.path.join(base, "colab.log")]:
  try: s = open(p, encoding="utf-8", errors="surrogateescape").read()
  except OSError: continue
  if tok in s:
    n += s.count(tok); open(p, "w", encoding="utf-8", errors="surrogateescape").write(s.replace(tok, "***REDACTED***"))
print(f"colab_burst: scrubbed {n} token occurrence(s) from colab-cli local state", file=sys.stderr)
PY
}

_TOK=""
if [[ $DRY == 0 ]]; then
  _TOK="$(get_token)"; [[ "$_TOK" =~ ^hf_[A-Za-z0-9._-]+$ ]] || die "no usable HF token (HF_TOKEN / hf auth token / ~/.cache/huggingface/token)"
fi

cur_gpu="$GPU"; cur_tag="$TAG"; attempt=0; fell_back=0
t_poll0=$(date +%s)
poll_deadline=$(python3 -c "import sys;print(int($t_poll0 + float(sys.argv[1])*60))" "$POLL_MIN")
while :; do
  attempt=$((attempt + 1))
  bal_before="$(balance)"
  if [[ -z "$bal_before" ]]; then
    ledger run_id="$RUN_ID" event=abort reason=balance_unparsable gpu="$cur_gpu" attempt=$attempt dry_run=$DRY; exit 3
  fi
  if python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) < float(sys.argv[2]) else 1)" "$bal_before" "$MIN_BAL"; then
    ledger run_id="$RUN_ID" event=abort reason=balance_below_cap balance_before="$bal_before" min_balance="$MIN_BAL" gpu="$cur_gpu" attempt=$attempt dry_run=$DRY
    exit 3
  fi
  session="${RUN_ID}-${cur_tag}-a${attempt}"
  log="$OUTDIR/colab_${session}.log"
  args=(run --gpu "$cur_gpu")
  [[ $HIGH_MEM == 1 ]] && args+=(--high-mem)
  args+=(-s "$session" --timeout "$TIMEOUT_S" --env "HF_TOKEN=__TOKEN__" "$WORKER"
         --bucket "$BUCKET" --gpu-tag "$cur_tag" --harvest-kernels "$HK" --transfer-kernels "$TK" --max-wall-min "$MAX_WALL")
  shown="colab ${args[*]}"; shown="${shown//__TOKEN__/***}"
  echo "colab_burst: attempt $attempt gpu=$cur_gpu tag=$cur_tag balance=$bal_before :: $shown" >&2
  t0=$(date +%s)
  if [[ $DRY == 1 ]]; then
    if (( attempt <= SIM_FAIL )); then rc=1; printf '[colab] Allocation refused (precondition failed). (simulated)\n' > "$log"
    else rc=0; printf '[colab] Session READY (%s). (simulated dry run)\n' "$session" > "$log"; fi
  else
    args=("${args[@]/HF_TOKEN=__TOKEN__/HF_TOKEN=$_TOK}")
    set +e
    ( cd "$REPO" && colab "${args[@]}" ) 2>&1 | _TOKX="$_TOK" awk '{ gsub(ENVIRON["_TOKX"], "***"); print; fflush() }' | tee "$log"
    rc=${PIPESTATUS[0]}
    set -e
    args=()
    scrub_colab_local "$session"
  fi
  elapsed=$(( $(date +%s) - t0 ))
  started=false; grep -q "Session READY" "$log" && started=true
  capacity=false
  if [[ $rc != 0 && $started == false ]] && grep -Eq "Allocation refused|while allocating|temporarily unavailable|Backend rejected accelerator|capacity" "$log"; then
    capacity=true
  fi
  bal_after="$(balance)"; [[ -n "$bal_after" ]] || bal_after=null
  spent=$(python3 -c "import sys
try: print(round(float(sys.argv[1]) - float(sys.argv[2]), 3))
except Exception: print('null')" "$bal_before" "$bal_after")
  outcome=failed; [[ $rc == 0 ]] && outcome=ok; [[ $capacity == true ]] && outcome=capacity_unavailable
  [[ $DRY == 1 ]] && outcome="dry_run_$outcome"
  ledger run_id="$RUN_ID" event=attempt attempt=$attempt session="$session" gpu_requested="$cur_gpu" gpu_tag="$cur_tag" \
         fallback_used=$fell_back balance_before="$bal_before" balance_after="$bal_after" cu_spent="$spent" elapsed_s=$elapsed \
         exit_code=$rc script_started=$started outcome="$outcome" harvest_kernels=$HK transfer_kernels=$TK \
         bucket_out="$BUCKET/phase3/$cur_tag/" log="${log#$REPO/}" dry_run=$DRY
  if [[ $capacity != true ]]; then
    # the GPU landed (or a non-capacity failure): never relaunch automatically
    echo "colab_burst: finished outcome=$outcome rc=$rc gpu=$cur_gpu -> $BUCKET/phase3/$cur_tag/ (pull: sync_bucket.sh pull-phase3 $cur_tag)" >&2
    exit $rc
  fi
  now=$(date +%s)
  if (( now < poll_deadline )); then
    jit=$(( (attempt * 7919 + 13) % 31 - 15 ))           # deterministic jitter in [-15, 15]
    sl=$(( POLL_INT + jit )); (( sl < 1 )) && sl=1
    (( now + sl > poll_deadline )) && sl=$(( poll_deadline - now )) && (( sl < 1 )) && sl=1
    echo "colab_burst: $cur_gpu unavailable; retry in ${sl}s (poll window ends in $(( poll_deadline - now ))s)" >&2
    sleep "$sl"; continue
  fi
  if [[ "$FALLBACK" != "NONE" && $fell_back == 0 && "$FALLBACK" != "$cur_gpu" ]]; then
    ledger run_id="$RUN_ID" event=fallback from_gpu="$cur_gpu" to_gpu="$FALLBACK" from_tag="$cur_tag" to_tag="${FALLBACK,,}" \
           polled_s=$(( now - t_poll0 )) attempts=$attempt dry_run=$DRY
    cur_gpu="$FALLBACK"; cur_tag="${FALLBACK,,}"; fell_back=1
    poll_deadline=$(( now + 180 ))   # give fallback up to 3 min for transient 503s
    continue
  fi
  echo "colab_burst: $cur_gpu unavailable and no fallback left" >&2
  exit 4
done
