#!/bin/bash
# ktest_remote.sh <local_job_dir>
# Runs build/ktest on <dir>/job.bin and writes <dir>/out.bin.
# KTEST_HOST=<ssh host>: copies <dir>/job.bin and build/ktest to
#   ~/${KTEST_DIR:-plasm-gfx942}/ktest/<dir name> on that host, runs ktest there and
#   copies out.bin back. Without KTEST_HOST, ktest runs locally in <dir>.
# KTEST_RUNNER: optional whitespace-separated command prefix, for example
#   "srun --jobid=$JOB_ID --overlap -t 10". No shell syntax or quoting.
# PLASM_PROF=1 in the environment: also copies plasm_prof.bin back (see ktime.py).
# KTEST_VRAM=1: the arena is in VRAM (use it for timing).
set -eu
job=$(cd -- "${1:?usage: ktest_remote.sh <local_job_dir>}" && pwd)
ktest=$(cd -- "$(dirname "$0")" && pwd)/build/ktest
read -r -a runner <<< "${KTEST_RUNNER:-}"
args=(job.bin out.bin)
if [[ -n ${KTEST_VRAM:-} ]]; then
    args+=(vram)
fi
rm -f "$job/out.bin" "$job/plasm_prof.bin"
if [[ -z ${KTEST_HOST:-} ]]; then
    (cd "$job" && "${runner[@]}" "$ktest" "${args[@]}")
else
    remote=${KTEST_DIR:-plasm-gfx942}/ktest/${job##*/}
    if [[ $remote == /* || /$remote/ == */../* ]]; then
        echo 'KTEST_DIR must be relative to the remote home directory' >&2
        exit 1
    fi
    printf -v dir '%q' "$remote"
    printf -v command '%q ' "${runner[@]}" ./ktest "${args[@]}"
    ssh -n -o BatchMode=yes "$KTEST_HOST" "mkdir -p -- $dir"
    rsync -acs "$ktest" "$job/job.bin" "$KTEST_HOST:$remote/"
    ssh -n -o BatchMode=yes "$KTEST_HOST" "
        set -e
        cd -- $dir
        rm -f out.bin plasm_prof.bin
        for output in out.bin ${PLASM_PROF:+plasm_prof.bin}; do
            : >\"\$output\"
        done
        ${PLASM_PROF:+PLASM_PROF=1} $command
        for output in out.bin ${PLASM_PROF:+plasm_prof.bin}; do
            : <\"\$output\"
            test -s \"\$output\" || { echo \"ktest: missing or empty \$output\" >&2; exit 1; }
        done"
    rsync -as "$KTEST_HOST:$remote/out.bin" "$job/"
    if [[ -n ${PLASM_PROF:-} ]]; then
        rsync -as "$KTEST_HOST:$remote/plasm_prof.bin" "$job/"
    fi
fi
if [[ ! -s $job/out.bin ]]; then
    echo 'ktest: missing or empty out.bin' >&2
    exit 1
fi
if [[ -n ${PLASM_PROF:-} && ! -s $job/plasm_prof.bin ]]; then
    echo 'ktest: missing or empty plasm_prof.bin' >&2
    exit 1
fi
