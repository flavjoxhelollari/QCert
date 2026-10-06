#!/usr/bin/env bash
# Reviewer follow-up hardware campaign. Run one step at a time:
#   bash scripts/campaign.sh <step>
# Steps are idempotent; recorded jobs are never resubmitted. Requires QISKIT_IBM_TOKEN and the
# E1 checkpoints in $ROOT (python scripts/run_suite.py --root $ROOT --experiments E1).
set -euo pipefail
ROOT=${ROOT:-results/run}
BACKEND2=${BACKEND2:-ibm_fez}          # second processor (check `run_hardware.py backends` for queue)
SUBMIT=${SUBMIT:---submit}             # SUBMIT= for a dry run
C="python -u scripts/run_campaign.py --root $ROOT"

arm() {  # arm <arm> <backend> <tag> [extra args]
  local a=$1 b=$2 t=$3; shift 3
  $C --arm "$a" --backend "$b" --tag "$t" "$@" plan
  $C --arm "$a" --backend "$b" --tag "$t" "$@" submit --stage 1 $SUBMIT
  echo ">> wait for jobs, then: bash scripts/campaign.sh ${a}-finish"
}
finish() {  # finish <arm> <backend> <tag> [extra args]
  local a=$1 b=$2 t=$3; shift 3
  until [ "$($C --arm "$a" --backend "$b" --tag "$t" "$@" fetch --stage 1 | tail -1)" = "pending: 0" ]; do sleep 300; done
  $C --arm "$a" --backend "$b" --tag "$t" "$@" prepare-stage2
  [ "$a" = drift ] && return
  $C --arm "$a" --backend "$b" --tag "$t" "$@" submit --stage 2 $SUBMIT
  until [ "$($C --arm "$a" --backend "$b" --tag "$t" "$@" fetch --stage 2 | tail -1)" = "pending: 0" ]; do sleep 300; done
  $C --arm "$a" --backend "$b" --tag "$t" "$@" analyze
}

case "${1:-}" in
  budget)               $C budget ;;
  cross_backend)        arm cross_backend "$BACKEND2" xb_${BACKEND2} ;;
  cross_backend-finish) finish cross_backend "$BACKEND2" xb_${BACKEND2} ;;
  # Full scale is ~33 min of QPU; SCALE_SEEDS="0 1 2 3 4" halves it.
  scale)                arm scale ibm_marrakesh marrakesh_scale ${SCALE_SEEDS:+--seeds $SCALE_SEEDS} ;;
  scale-finish)         finish scale ibm_marrakesh marrakesh_scale ${SCALE_SEEDS:+--seeds $SCALE_SEEDS} ;;
  drift)                arm drift ibm_marrakesh marrakesh_drift_w${W:?set W=1,2,3 (>=24h apart)} ;;
  drift-finish)         finish drift ibm_marrakesh marrakesh_drift_w${W:?set W} ;;
  # Noise-model simulation of other processors (no account, no QPU). Labelled as simulation in the paper.
  fake)
    python scripts/run_hardware.py --root "$ROOT" --tag ibm_marrakesh_20260929 analyze >/dev/null
    for B in ${FAKE_BACKENDS:-ibm_marrakesh ibm_fez ibm_torino}; do
      F="$C --arm cross_backend --backend $B --tag sim_${B} --local-fake"
      $F plan && $F submit --stage 1 --submit && $F prepare-stage2 && $F submit --stage 2 --submit && $F analyze
    done
    $C report --runs ibm_marrakesh:ibm_marrakesh_20260929 \
      $(for B in ${FAKE_BACKENDS:-ibm_marrakesh ibm_fez ibm_torino}; do echo "sim_${B}:sim_${B}"; done) ;;
  report)
    $C report --runs ibm_marrakesh:ibm_marrakesh_20260929 "$BACKEND2":xb_${BACKEND2} ibm_marrakesh:marrakesh_scale \
              --drift marrakesh_drift_w1 marrakesh_drift_w2 marrakesh_drift_w3 ;;
  *) echo "steps: budget | fake | cross_backend[-finish] | scale[-finish] | W=k drift[-finish] | report"; exit 1 ;;
esac
