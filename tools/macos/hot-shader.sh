#!/bin/sh
# The translator as it is now, into the running title (WINMAC_HOT, crates/winmac-gpu/src/pipeline/metal/hot.rs):
# builds the winmac-shader-hot library alone, puts it in the folder and touches `reload`, then prints what the
# title did. The title must run with WINMAC_HOT set to the same folder (as Wine sees it).
#   tools/macos/hot-shader.sh <folder> [hash ...]   hashes: only pipelines with these programs (only.txt)
#   tools/macos/hot-shader.sh <folder> --revert     every pipeline's first programs back
set -e
dir=${1:?usage: hot-shader.sh <folder> [hash ...|--revert]}; shift
here=$(cd "$(dirname "$0")/../.." && pwd)
cargo=${CARGO:-cargo}
mkdir -p "$dir"
if [ "${1:-}" = --revert ]; then
    rm -f "$dir/winmac_shader_hot.dll"
else
    started=$(date +%s)
    (cd "$here" && taskpolicy -b $cargo build --profile hot -p winmac-shader-hot --target x86_64-pc-windows-gnullvm 2>&1 | grep -E "^(warning|error)|-->|Finished")
    cp "$here/target/x86_64-pc-windows-gnullvm/hot/winmac_shader_hot.dll" "$dir/winmac_shader_hot.dll"
    echo "built in $(( $(date +%s) - started )) s"
fi
if [ $# -gt 0 ] && [ "$1" != --revert ]; then echo "$*" > "$dir/only.txt"; else rm -f "$dir/only.txt"; fi
rm -f "$dir/last.txt"
touch "$dir/reload"
i=0
while [ ! -s "$dir/last.txt" ] && [ $i -lt 1200 ]; do sleep 0.5; i=$((i + 1)); done
cat "$dir/last.txt" 2>/dev/null || echo "no answer: is the title running with WINMAC_HOT=$dir?"
