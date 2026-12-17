#!/bin/bash
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
"$HERE/build_emulated.sh" > /dev/null || exit 1
BIN="$HERE/build/cuda_pp_emu"
TMP=${TMPDIR:-/tmp}/cuda_pp_emu_tests
fail=0

run() {
    name=$1; chk=$2; shift 3
    rm -rf "$TMP/$name"; mkdir -p "$TMP/$name"
    "$BIN" --small --print-every 0 --dump "$TMP/$name" "$@" > "$TMP/$name.log" 2>&1 || { echo "$name: CRASH"; fail=1; return; }
    res=$(python3 "$ROOT/tools/check_reference.py" "$TMP/$name" $chk | grep -E "worst relative|box agreement|RESULT" | tr '\n' ' ')
    echo "$name ($*): $res"
    echo "$res" | grep -q PASS || fail=1
}

same() {
    n=0; bad=0
    for f in "$TMP/$1"/frame_*; do
        n=$((n + 1)); cmp -s "$f" "$TMP/$2/$(basename "$f")" || bad=$((bad + 1))
    done
    echo "$1 vs $2: $n files, $bad differ"
    [ "$bad" = 0 ] && [ "$n" -gt 0 ] || fail=1
}

run default         "" -- --frames 40
run no_refresh_long "" -- --frames 150 --refresh 0 --dump-every 10
run topk_overflow   "" -- --frames 30 --pre-max 32 --post-max 16
run per_class_nms   "" -- --frames 30 --per-class-nms --nms 0.01
run openpcdet_up    "" -- --frames 30 --deconv-kernel 1 2 4 --deconv-pad 0 0 0
run tf_same_pad     "" -- --frames 30 --conv-pad 0 --deconv-pad 0 0 0
run user_head       "" -- --frames 20 --anchors 21 --classes 1 --channels 24 --pfn-channels 32
run no_padding_seed "" -- --frames 30 --seed 7 --score 0.1

run no_graph        "" -- --frames 40 --no-graph
same default no_graph

"$BIN" --small --frames 40 --print-every 1 > "$TMP/plain.log" 2>&1
"$BIN" --small --frames 40 --print-every 1 --overlap > "$TMP/overlap.log" 2>&1
strip_time() { grep '^chunk' "$1" | sed -E 's/ \| GPU +[0-9.]+ ms//'; }
if diff <(strip_time "$TMP/plain.log") <(strip_time "$TMP/overlap.log") > /dev/null && grep -q '^chunk' "$TMP/overlap.log"; then
    echo "overlap: status lines of 40 chunks identical"
else
    echo "overlap: DIFFERENT"; fail=1
fi

run deep3_exact     "" -- --frames 45 --deep-every 3 --dump-every 3

run fp16            "--tol 1e-2" -- --frames 40 --fp16
run fp16_long       "--tol 1e-2" -- --frames 150 --fp16 --refresh 0 --dump-every 10
run deep3_lag       "--tol 1"    -- --frames 40 --deep-every 3

OPC="--openpcdet --block-channels 16 32 64 --up-channels 32 32 32 --anchors 6 --classes 3 --range 0 -5.12 -3 10.24 5.12 1"
run opc_dense       ""           -- $OPC --frames 30
run opc_overflow    ""           -- $OPC --frames 30 --points-per-slot 3 --pfn-max-points 8
run opc_sparse      ""           -- $OPC --frames 30 --sparse
run opc_fp16        "--tol 1e-2" -- $OPC --frames 30 --fp16
OPCW="--openpcdet --block-channels 32 64 256 --up-channels 128 128 128 --anchors 6 --classes 3 --range 0 -5.12 -3 10.24 5.12 1"
run opc_wide        ""           -- $OPCW --frames 20
run opc_wide_fp16   "--tol 1e-2" -- $OPCW --frames 20 --fp16

"$HERE/test_openpcdet.sh" "$BIN" || fail=1
exit $fail
