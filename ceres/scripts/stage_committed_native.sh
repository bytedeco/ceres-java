#!/bin/sh
# Stage the committed Ceres 2.2.0 Linux x86_64 native runtime for packaging.
#
# The JavaCPP resource layout is preserved verbatim from the transpilation
# workspace:
#
#   target/native/org/bytedeco/ceres/linux-x86_64/libceres.so
#   target/native/org/bytedeco/ceres/linux-x86_64/libceres.so.2.2.0
#   target/native/org/bytedeco/ceres/linux-x86_64/libjniceres.so
#   target/native/META-INF/native-image/linux-x86_64/jniceres/*
#   target/native/META-INF/native-image/linux-x86_64/jnijavacpp/*
#
# libjniceres.so has NEEDED libceres.so.2.2.0 and RUNPATH $ORIGIN, so both
# files must live side by side in the same resource directory.
#
# Usage: scripts/stage_committed_native.sh <committed-native-dir> <target-dir> <platform>
set -eu

NATIVE_DIR="${1:?usage: stage_committed_native.sh <native-dir> <target-dir> <platform>}"
TARGET_DIR="${2:?usage: stage_committed_native.sh <native-dir> <target-dir> <platform>}"
PLATFORM="${3:-linux-x86_64}"
RES_PATH="org/bytedeco/ceres/${PLATFORM}"

if [ "$PLATFORM" != "linux-x86_64" ]; then
  echo "stage_committed_native.sh: unsupported platform '$PLATFORM'" >&2
  exit 1
fi

SRC="$NATIVE_DIR/$PLATFORM"
if [ ! -f "$SRC/libjniceres.so" ] || [ ! -f "$SRC/libceres.so" ]; then
  echo "stage_committed_native.sh: missing committed libraries in $SRC" >&2
  exit 1
fi

OUT="$TARGET_DIR/native"
DEST="$OUT/$RES_PATH"
mkdir -p "$DEST"

cp -f "$SRC/libceres.so" "$DEST/libceres.so"
cp -f "$SRC/libjniceres.so" "$DEST/libjniceres.so"
# SONAME of libceres.so is libceres.so.2.2.0; provide the expected alias.
ln -sf libceres.so "$DEST/libceres.so.2.2.0"

if [ -d "$NATIVE_DIR/$PLATFORM/jniceres" ]; then
  mkdir -p "$OUT/META-INF/native-image/$PLATFORM/jniceres"
  cp -f "$NATIVE_DIR/$PLATFORM/jniceres/"* "$OUT/META-INF/native-image/$PLATFORM/jniceres/"
fi
if [ -d "$NATIVE_DIR/$PLATFORM/jnijavacpp" ]; then
  mkdir -p "$OUT/META-INF/native-image/$PLATFORM/jnijavacpp"
  cp -f "$NATIVE_DIR/$PLATFORM/jnijavacpp/"* "$OUT/META-INF/native-image/$PLATFORM/jnijavacpp/"
fi

echo "stage_committed_native.sh: staged Ceres native runtime into $DEST"
