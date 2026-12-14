#!/usr/bin/env bash
# Run in the repo root after setup. Keep all test outputs isolated.
set -euo pipefail
dir=$(mktemp -d out/.test.XXXXXXXX)
trap 'rm -rf -- "$dir"' EXIT
cli=out/bin/blueshell
reject() {
    if "$@" >"$dir/error" 2>&1; then
        echo "unexpected success: $*" >&2
        exit 1
    fi
}
for tier in 0 1 2; do
    cfg=$dir/$tier.yaml
    printf 'sim:\n  courses: "8,1"\n  tier: %d\n  frames: 9\npolicy:\n  hidden: 32\n  buttons: 5\ntrain:\n  races: 2\n  horizon: 24\n  updates: 2\n' "$tier" > "$cfg"
    run=$dir/train$tier
    "$cli" train "$cfg" "$run"
    "$cli" score "$cfg" "$run/model.bin" "$run/race.rec"
    "$cli" replay "$cfg" "$run/race.rec"
    reject "$cli" train "$cfg" "$run"
    head -c 120 "$run/race.rec" > "$dir/short.rec"
    reject "$cli" replay "$cfg" "$dir/short.rec"
    printf 'x' >> "$run/race.rec"
    reject "$cli" replay "$cfg" "$run/race.rec"
done
printf 'sim:\n  courses: 8\n  tier: 2\n  frames: 9\npolicy:\n  hidden: 32\n  buttons: 6\n' > "$dir/six.yaml"
"$cli" train "$dir/six.yaml" "$dir/six" "$dir/train2/model.bin"
reject "$cli" score "$dir/six.yaml" "$dir/train0/model.bin" "$dir/bad.rec"
for bad in '  buttons: 5' '  unknown: 1' '  hidden: 0'; do
    cp "$dir/six.yaml" "$dir/bad.yaml"
    echo "$bad" >> "$dir/bad.yaml"
    reject "$cli" train "$dir/bad.yaml" "$dir/bad"
done
echo 'Runtime checks passed'
