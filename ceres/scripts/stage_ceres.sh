#!/bin/sh
#
# Stage the Ceres native library so the JavaCPP JNI shim can link against it
# and the runtime can find it next to the shim.
#
# Ceres builds:
#
#   macOS : libceres.2.2.0.dylib   - the real library
#           libceres.4.dylib       - the ABI version alias
#           libceres.dylib         - the convenience symlink
#
#   Linux : libceres.so.2.2.0     - the real library
#           libceres.so.4           - the ABI version alias
#           libceres.so             - the convenience symlink
#
# On macOS the real library records its install name as
# @rpath/libceres.2.2.0.dylib, so the install name has to be rewritten to
# @loader_path/... before the shim is linked against it. On Linux the
# equivalent is the ELF SONAME plus an $ORIGIN rpath, handled by patchelf.
#
# Written for POSIX /bin/sh, because Maven's exec-maven-plugin runs it
# with /bin/sh (bash 3.2 in POSIX mode on macOS, dash on Linux, no arrays
# or process substitution).
#
# Usage: scripts/stage_ceres.sh <src-home> <linkdir> <platform>
set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=../../scripts/native_tools.sh
. "$SCRIPT_DIR/../../scripts/native_tools.sh"

SRC_HOME="${1:?usage: stage_ceres.sh <src-home> <linkdir> <platform>}"
LINKDIR="${2:?usage: stage_ceres.sh <src-home> <linkdir> <platform>}"
PLATFORM="${3:-macosx-arm64}"

case "$PLATFORM" in
  macosx-arm64|macosx-x86_64|linux-x86_64|linux-aarch64) LIB_SUBDIR="cmake-build/lib" ;;
  *) echo "stage_ceres.sh: unsupported platform '$PLATFORM'" >&2; exit 1 ;;
esac

SRC_LIBDIR="$SRC_HOME/$LIB_SUBDIR"

if [ ! -d "$SRC_LIBDIR" ]; then
  echo "stage_ceres.sh: no built library at $SRC_LIBDIR" >&2
  echo "  build it first with scripts/build_ceres.sh" >&2
  exit 1
fi

mkdir -p "$LINKDIR"

LIST="$(mktemp)"
trap 'rm -f "$LIST" "$LIST.deps"' EXIT

for f in "$SRC_LIBDIR"/libceres*.dylib "$SRC_LIBDIR"/libceres*.so*; do
  [ -e "$f" ] && echo "$f" >> "$LIST"
done

if [ ! -s "$LIST" ]; then
  echo "stage_ceres.sh: found no Ceres library to stage in $SRC_LIBDIR" >&2
  exit 1
fi

while IFS= read -r lib; do
  [ -n "$lib" ] || continue
  base="$(basename "$lib")"
  if [ -L "$lib" ]; then
    real="$(python3 -c "import os,sys;print(os.path.realpath(os.path.abspath(sys.argv[1])))" "$lib")"
    cp -f "$real" "$LINKDIR/$base"
  else
    cp -f "$lib" "$LINKDIR/$base"
  fi
  chmod u+w "$LINKDIR/$base"
  echo "  staged $base"
done < "$LIST"

# ── Rewrite the install names / SONAMEs ───────────────────────────────
# On macOS the dylib's own id and its references to sibling ceres
# libraries have to point at @loader_path. On Linux we set the SONAME and
# add an $ORIGIN rpath so the loader finds the siblings next to the shim.
for lib in "$LINKDIR"/libceres*.dylib "$LINKDIR"/libceres*.so*; do
  [ -e "$lib" ] || continue
  [ -L "$lib" ] && continue

  case "$(native_platform_kind)" in
    mac)
      native_needed_paths "$lib" > "$LIST.deps" || true
      while IFS= read -r dep; do
        [ -n "$dep" ] || continue
        dep_base="$(basename "$dep")"
        case "$dep_base" in
          libceres*)
            current="$dep"
            if [ "$current" != "@loader_path/$dep_base" ]; then
              native_change_needed "$lib" "$current" "@loader_path/$dep_base"
            fi
            ;;
        esac
      done < "$LIST.deps"

      # The id has to name THIS file, not whatever the library used to be
      # called: a self-reference makes the loader look for a missing file.
      own_base="$(basename "$lib")"
      own_id="$(native_soname "$lib")"
      if [ -n "$own_id" ] && [ "$own_id" != "@loader_path/$own_base" ]; then
        native_set_id "$lib" "@loader_path/$own_base"
      fi
      ;;
    *)
      # Linux: SONAME must equal the file name so that the dynamic loader
      # can match NEEDED entries against the staged files.
      own_base="$(basename "$lib")"
      own_id="$(native_soname "$lib")"
      if [ -n "$own_id" ] && [ "$own_id" != "$own_base" ]; then
        native_set_id "$lib" "$own_base"
      fi
      # Make the shim find its siblings next to itself.
      native_add_rpath "$lib" '$ORIGIN'
      ;;
  esac
done

# ── Recreate the convenience symlink ────────────────────────────────────
cd "$LINKDIR"
case "$(native_platform_kind)" in
  mac)
    if [ -e libceres.2.2.0.dylib ] && [ ! -L libceres.2.2.0.dylib ]; then
      ln -sf libceres.2.2.0.dylib libceres.dylib
    fi
    ;;
  *)
    # On Linux the unversioned libceres.so is the one the linker wants.
    if [ -e libceres.so.2.2.0 ] && [ ! -L libceres.so.2.2.0 ]; then
      ln -sf libceres.so.2.2.0 libceres.so
    fi
    ;;
esac

echo "stage_ceres.sh: staged Ceres into $LINKDIR"
