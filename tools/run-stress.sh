#!/usr/bin/env bash
# Convenience runner for the Ceres 2.2.0 JavaCPP stress and example suite.
#
# Usage:
#   tools/run-stress.sh [path/to/qwen3.5-0.8b-f16.gguf] [gpu-rounds] [gpu-tokens]
#
# Prerequisites: `mvn -B -f ceres/pom.xml clean install` has been run so that
# org.bytedeco:ceres:2.2.0-1.5.14 (Java glue + native classifier) is installed,
# and the llama.cpp JavaCPP jars are available (LLAMACPP_TARGET or local build).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
M2="${HOME}/.m2/repository"
V="2.2.0-1.5.14"
JAVACPP="1.5.14"
CERES_CP="$M2/org/bytedeco/ceres/$V/ceres-$V.jar:$M2/org/bytedeco/ceres/$V/ceres-$V-linux-x86_64.jar"
JAVACPP_CP="$M2/org/bytedeco/javacpp/$JAVACPP/javacpp-$JAVACPP.jar:$M2/org/bytedeco/javacpp/$JAVACPP/javacpp-$JAVACPP-linux-x86_64.jar"
LLAMACPP_DIR="${LLAMACPP_TARGET:-}"
if [ -z "$LLAMACPP_DIR" ]; then
  for candidate in \
    "$HOME/图片/javacpp-mini-torch-aws/javacpp-mini-torch/llamacpp/target" \
    "$M2/org/bytedeco/llamacpp"; do
    if [ -f "$candidate/llamacpp.jar" ] && [ -f "$candidate/llamacpp-linux-x86_64.jar" ]; then
      LLAMACPP_DIR="$candidate"
      break
    fi
  done
fi
LLAMACPP_CP=""
if [ -n "$LLAMACPP_DIR" ] && [ -f "$LLAMACPP_DIR/llamacpp.jar" ] \
   && [ -f "$LLAMACPP_DIR/llamacpp-linux-x86_64.jar" ]; then
  LLAMACPP_CP="$LLAMACPP_DIR/llamacpp.jar:$LLAMACPP_DIR/llamacpp-linux-x86_64.jar"
fi
CLASSES="$ROOT/target/example-classes"
mkdir -p "$CLASSES"

echo "==> Compiling examples"
javac -cp "$CERES_CP:$JAVACPP_CP:$LLAMACPP_CP" -d "$CLASSES" "$ROOT"/examples/*.java

echo
echo "==> CeresSmokeTest"
java --enable-native-access=ALL-UNNAMED -cp "$CERES_CP:$JAVACPP_CP:$CLASSES" CeresSmokeTest

echo
echo "==> CeresStressTest"
java --enable-native-access=ALL-UNNAMED -cp "$CERES_CP:$JAVACPP_CP:$CLASSES" org.bytedeco.ceres.stress.CeresStressTest

echo
echo "==> CeresEdgeCaseStress"
java --enable-native-access=ALL-UNNAMED -cp "$CERES_CP:$JAVACPP_CP:$CLASSES" CeresEdgeCaseStress

echo
echo "==> CeresVisualDemo"
java --enable-native-access=ALL-UNNAMED -cp "$CERES_CP:$JAVACPP_CP:$CLASSES" \
  org.bytedeco.ceres.stress.CeresVisualDemo "$CLASSES"

MODEL="${1:-}"
if [ -n "$MODEL" ]; then
  if [ -n "$LLAMACPP_CP" ]; then
    echo
    echo "==> GpuQwen35CeresStress (Qwen3.5 GPU inference + Ceres)"
    GPU_CP="$CERES_CP:$JAVACPP_CP:$LLAMACPP_CP"
    java --enable-native-access=ALL-UNNAMED -cp "$GPU_CP:$CLASSES" \
      GpuQwen35CeresStress "$MODEL" "${2:-6}" "${3:-12}"
  else
    echo "ERROR: llama.cpp JavaCPP artifacts not found; set LLAMACPP_TARGET" >&2
    exit 1
  fi
else
  echo
  echo "(pass a local qwen3.5-0.8b-f16.gguf path to also run the GPU stress)"
fi

echo
echo "=== ALL CERES STRESS SUITES PASSED ==="
