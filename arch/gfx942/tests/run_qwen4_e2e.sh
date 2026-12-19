#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname "$0")" && pwd)
models=${PLASM_MODEL_DIR:?set PLASM_MODEL_DIR to the model root}
case ${QWEN4_FORMAT:-q4_k_m} in
    q4_k_m)
        binary=qwen4_kfd
        weights=("$models"/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf)
        upload='QWEN4-KFD: VRAM upload complete!'
        ;;
    fp8)
        binary=qwen4_kfd_fp8
        weights=("$models/qwen4-35b-a3b-fp8/plasm-fp8.gguf")
        upload='QWEN4-KFD FP8: VRAM upload complete.'
        ;;
    *) echo 'QWEN4_FORMAT must be q4_k_m or fp8' >&2; exit 1 ;;
esac
engine=${QWEN4_BIN:-$here/../engines/qwen4/build/$binary}
if [[ ! -x $engine ]]; then
    echo "Missing engine: $engine" >&2
    exit 1
fi
for file in "${weights[@]}"; do
    if [[ ! -s $file || ! -r $file ]]; then
        echo "Missing or unreadable GGUF: $file" >&2
        exit 1
    fi
done

args=(--model-dir "$models" --max-tokens "${QWEN4_MAX_TOKENS:-80}")
if [[ -n ${QWEN4_PROMPT:-} ]]; then
    : "${QWEN4_EXPECT:?set QWEN4_EXPECT for a custom prompt}"
    args+=("$QWEN4_PROMPT")
fi

transcript=$(mktemp "${TMPDIR:-.}/qwen4-e2e.XXXXXXXX")
trap 'rm -f -- "$transcript"' EXIT
"$engine" "${args[@]}" | tee "$transcript"

LC_ALL=C QWEN4_EXPECT="${QWEN4_EXPECT:-Graphics Processing Unit}" awk -v upload="$upload" '
    /^=== QWEN4-35B-A3B .*\(gfx942\)/ { target = 1 }
    !generating && !complete && index($0, upload) == 1 { uploaded = 1 }
    /^KFD-GFX942 sync timeout|^QWEN4-KFD (FAIL|FATAL)/ { failed = 1 }
    /^--- Output ---$/ { generating = 1; next }
    generating && /^--------------$/ { generating = 0; complete = 1; next }
    generating { text = text " " $0; next }
    complete && /^Summary: ISL [1-9][0-9]* +OSL [0-9]+ / {
        tokens = $5
        for (field = 6; field <= NF; field++)
            if ($field == "Speed" && $(field+1) == "(tok/s" && $(field+2) == "x100):")
                speed = $(field+3)
    }
    END {
        if (!uploaded) {
            print "Qwen4: missing expected model upload: " upload > "/dev/stderr"
            exit 1
        }
        if (failed || !target || !complete || text !~ /[^[:space:]]/ || tokens+0 <= 0 || speed !~ /^[1-9][0-9]*$/) {
            print "Qwen4: expected a completed gfx942 decode with output and positive token count and speed" > "/dev/stderr"
            exit 1
        }
        expected = ENVIRON["QWEN4_EXPECT"]
        if (!index(tolower(text), tolower(expected))) {
            print "Qwen4: expected phrase missing from generated text: " expected > "/dev/stderr"
            exit 1
        }
        printf "QWEN4-GFX942 E2E PASS: %d tokens, %.2f tok/s\n", tokens, speed/100
    }
' "$transcript"
