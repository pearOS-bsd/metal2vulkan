#!/bin/sh
# pearOS: builds pear-metal-helper (crates/pearos-helper) with the stable Rust of FreeBSD's packages (pkg install rust vulkan-loader).
# The tree's .cargo/config.toml and rust-toolchain.toml ask for a dated nightly (parallel front end, profile rustflags: speed only),
# so the build runs on a copy without them.   sh scripts/pearos-helper-build.sh OUTDIR  ->  OUTDIR/pear-metal-helper
set -e
OUT="${1:?output directory}"; H="$(cd "$(dirname "$0")/.." && pwd)"; W="${TMPDIR:-/tmp}/pearos-m2v-build"
mkdir -p "$W" "$OUT"
( cd "$H" && tar --exclude=./target --exclude=./.git --exclude=./.cargo/config.toml --exclude=./rust-toolchain.toml -cf - . ) | ( cd "$W" && tar xf - )
( cd "$W" && cargo build --release -p pearos-helper )
install -m 755 "$W/target/release/pearos-helper" "$OUT/pear-metal-helper"
echo "built $OUT/pear-metal-helper"
