#!/bin/bash
# ktest_remote.sh <local_job_dir>
# Runs build/ktest on <dir>/job.bin and writes <dir>/out.bin.
# KTEST_HOST=<ssh host>: copies <dir>/job.bin and build/ktest to
#   ~/${KTEST_DIR:-plasm-run}/ktest/<dir name> on that host, runs ktest there and
#   copies out.bin back. Without KTEST_HOST, ktest runs locally in <dir>.
# KTEST_RUNNER=<command>: optional prefix for the ktest command (for example a
#   GPU lock or device-selection wrapper); default: run ktest directly.
# PLASM_PROF=1 in the environment: also copies plasm_prof.bin back (see ktime.py).
# KTEST_VRAM=1: the arena is in VRAM (use it for timing).
set -eu
J=$(cd "$1" && pwd); N=$(basename "$J")
K=$(cd "$(dirname "$0")" && pwd)/build/ktest
RUN=${KTEST_RUNNER:-}
if [ -z "${KTEST_HOST:-}" ]; then
    rm -f "$J/out.bin" "$J/plasm_prof.bin"
    (cd "$J" && $RUN "$K" job.bin out.bin ${KTEST_VRAM:+vram}) || true
    exit 0
fi
H=$KTEST_HOST
R=${KTEST_DIR:-plasm-run}/ktest/$N
ssh -o BatchMode=yes -o LogLevel=ERROR $H "mkdir -p ~/$R && rm -f ~/$R/out.bin ~/$R/plasm_prof.bin" 2>/dev/null
rsync -a "$K" "$J/job.bin" $H:$R/ 2>/dev/null
ssh -o BatchMode=yes -o LogLevel=ERROR $H "cd ~/$R && ${PLASM_PROF:+PLASM_PROF=1} $RUN ./ktest job.bin out.bin ${KTEST_VRAM:+vram}" 2>/dev/null || true
rsync -a $H:$R/out.bin "$J/out.bin" 2>/dev/null
[ -n "${PLASM_PROF:-}" ] && rsync -a $H:$R/plasm_prof.bin "$J/plasm_prof.bin" 2>/dev/null || true
