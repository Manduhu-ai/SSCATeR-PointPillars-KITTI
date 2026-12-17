#!/bin/bash
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
BIN=$1
if [ -z "$BIN" ]; then
    "$HERE/build_emulated.sh" > /dev/null || exit 1
    BIN="$HERE/build/cuda_pp_emu"
fi
SIZE=${SIZE:-small}
TMP=${TMPDIR:-/tmp}/cuda_pp_openpcdet_$SIZE
rm -rf "$TMP"; mkdir -p "$TMP"
python3 "$ROOT/tools/make_openpcdet_test.py" "$TMP" --size "$SIZE" > /dev/null || exit 1
python3 "$ROOT/tools/convert_openpcdet.py" "$TMP/model.npz" "$TMP/w" --cfg "$TMP/model.json" > /dev/null || exit 1
python3 "$ROOT/tools/openpcdet_numpy.py" "$TMP/w" "$TMP/sweep_0000.bin" -o "$TMP/ref" > /dev/null || exit 1
fail=0

check() {
    name=$1; cmp=$2; shift 3
    "$BIN" $(cat "$TMP/w/flags.txt") --kitti "$TMP/sweep_0000.bin" --print-every 0 --save-boxes "$TMP/$name" "$@" \
        > "$TMP/$name.log" 2>&1 || { echo "openpcdet_$SIZE $name: CRASH (see $TMP/$name.log)"; fail=1; return; }
    res=$(python3 "$ROOT/tools/compare_boxes.py" "$TMP/$name" "$TMP/ref" $cmp | grep -E "matched \(|matched pairs|with a partner|RESULT" | sed -e "s|$TMP/||g" -e 's/^ *//' | tr '\n' ' ')
    echo "openpcdet_$SIZE $name ($*): $res"
    echo "$res" | grep -q PASS || fail=1
}

check file_order "--strict" -- --kitti-file-order
check fp16 "--agree 0.95" -- --kitti-file-order --fp16
check azimuth "--agree 0.9" --
exit $fail
