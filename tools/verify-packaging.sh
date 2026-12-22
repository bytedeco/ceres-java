#!/usr/bin/env bash
# Verify the formal release version, the two-JAR split, committed native
# resource layout, and portable ELF runpaths.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
V="2.2.0-1.5.14"
M2="${HOME}/.m2/repository/org/bytedeco/ceres/$V"

GLUE="$M2/ceres-$V.jar"
NATIVE="$M2/ceres-$V-linux-x86_64.jar"

test -f "$GLUE"
test -f "$NATIVE"
echo "OK: installed org.bytedeco:ceres:$V (glue + native classifier)"

if jar tf "$GLUE" | grep -qE '\.so$|\.dylib$|\.dll$'; then
  echo "FAIL: native binary found in Java glue JAR" >&2
  exit 1
fi
jar tf "$GLUE" | grep -q '^org/bytedeco/ceres/Solver\.class$'
jar tf "$GLUE" | grep -q '^org/bytedeco/ceres/global/ceres\.class$'
jar tf "$GLUE" | grep -q '^org/bytedeco/ceres/presets/ceres\.class$'
echo "OK: glue JAR contains only Java classes + parser headers"

jar tf "$NATIVE" | grep -q '^org/bytedeco/ceres/linux-x86_64/libjniceres\.so$'
jar tf "$NATIVE" | grep -q '^org/bytedeco/ceres/linux-x86_64/libceres\.so$'
jar tf "$NATIVE" | grep -q '^org/bytedeco/ceres/linux-x86_64/libceres\.so\.2\.2\.0$'
jar tf "$NATIVE" | grep -q '^META-INF/native-image/linux-x86_64/jniceres/jni-config\.json$'
echo "OK: native classifier JAR contains JNI shim, libceres and GraalVM metadata"

# Verify the committed native libraries have portable $ORIGIN runpaths.
for f in "$ROOT/ceres/native/linux-x86_64/libjniceres.so" \
         "$ROOT/ceres/native/linux-x86_64/libceres.so"; do
  readelf -d "$f" | grep -q 'Library runpath: \[\$ORIGIN\]'
done
echo "OK: committed native libraries use portable \$ORIGIN runpath"

# Verify source directory layout matches the pre/post packaging structure.
for f in \
  ceres/src/gen/java/org/bytedeco/ceres/global/ceres.java \
  ceres/src/main/java/org/bytedeco/ceres/presets/ceres.java \
  ceres/src/main/resources/org/bytedeco/ceres/include/ceres_prelude.h \
  ceres/src/main/resources/org/bytedeco/ceres/include/ceres/ordered_groups.h \
  ceres/native/linux-x86_64/libceres.so \
  ceres/native/linux-x86_64/libjniceres.so; do
  test -f "$ROOT/$f"
done
echo "OK: source/native layout consistent before and after packaging"
echo "=== PACKAGING VERIFIED ==="
