#!/bin/sh
# ★ 跨平台 native 库操作辅助函数 ★
#
# macOS 与 Linux 的动态库工具完全不同：
#
#   macOS : otool -L / otool -D / install_name_tool -change / -id / -add_rpath
#   Linux : readelf -d / patchelf --replace-needed / --set-rpath / --set-soname
#
# 这个文件把差异收敛成几个函数，让各模块的 stage_*.sh 在两个平台上
# 用同一套调用方式，从而“参考 mac 的逻辑、基本不用大改”。
#
# 用法（在 stage_*.sh 里）：
#     . "$(dirname "$0")/native_tools.sh"
#
# 约定：
#   - 所有函数在失败时返回非 0，调用方自行决定是否 `|| true`
#   - macOS 分支用 @loader_path，Linux 分支用 $ORIGIN
#
# POSIX /bin/sh 兼容（不依赖 bash 数组 / 进程替换），
# 因为 Maven 的 exec-maven-plugin 用 /bin/sh 执行这些脚本。

# ── 平台判定 ───────────────────────────────────────────────────────────
# native_platform_kind: 输出 "mac" 或 "linux"
native_platform_kind() {
    case "$(uname -s)" in
        Darwin) echo "mac" ;;
        *)      echo "linux" ;;
    esac
}

# native_lib_ext: 输出本平台动态库文件后缀（.dylib 或 .so）
native_lib_ext() {
    case "$(native_platform_kind)" in
        mac)   echo ".dylib" ;;
        *)     echo ".so"   ;;
    esac
}

# native_self_ref: 输出“指向自身”的路径表达式
#   macOS   -> @loader_path/libfoo.so
#   Linux   -> $ORIGIN/libfoo.so
native_self_ref() {
    base="$1"
    case "$(native_platform_kind)" in
        mac)   echo "@loader_path/$base" ;;
        *)     echo "\$ORIGIN/$base" ;;
    esac
}

# ── 依赖列表 ───────────────────────────────────────────────────────────
# native_needed_deps <lib> : 输出该库直接依赖的库文件名（不含路径）
# macOS  : otool -L 解析第一列
# Linux  : readelf -d 解析 NEEDED 条目
native_needed_deps() {
    lib="$1"
    case "$(native_platform_kind)" in
        mac)
            otool -L "$lib" 2>/dev/null | tail -n +2 \
                | awk 'NF>0 {print $1}' | xargs -n1 basename 2>/dev/null || true
            ;;
        *)
            readelf -d "$lib" 2>/dev/null \
                | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' || true
            ;;
    esac
}

# native_needed_paths <lib> : 输出该库直接依赖的完整路径（保留 @rpath/ 前缀）
# macOS 用它来找出哪些依赖需要改写。
native_needed_paths() {
    lib="$1"
    case "$(native_platform_kind)" in
        mac)
            otool -L "$lib" 2>/dev/null | tail -n +2 \
                | awk 'NF>0 {print $1}' || true
            ;;
        *)
            # ELF 没有 “@rpath/” 这种内嵌路径的概念，依赖名就是 soname。
            readelf -d "$lib" 2>/dev/null \
                | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' || true
            ;;
    esac
}

# native_soname <lib> : 输出该库记录给自己的名字（SONAME / LC_ID_DYLIB）
native_soname() {
    lib="$1"
    case "$(native_platform_kind)" in
        mac)
            otool -D "$lib" 2>/dev/null | tail -n +2 | head -1 | awk '{print $1}' || true
            ;;
        *)
            readelf -d "$lib" 2>/dev/null \
                | sed -n 's/.*(SONAME).*\[\(.*\)\]/\1/p' | head -1 || true
            ;;
    esac
}

# ── 改写依赖 ───────────────────────────────────────────────────────────
# native_change_needed <lib> <old> <new>
# 把依赖 old 改写为 new。
native_change_needed() {
    lib="$1"; old="$2"; new="$3"
    case "$(native_platform_kind)" in
        mac)
            install_name_tool -change "$old" "$new" "$lib" 2>/dev/null || true
            ;;
        *)
            patchelf --replace-needed "$old" "$new" "$lib" 2>/dev/null || true
            ;;
    esac
}

# native_set_id <lib> <id>
# 设置库“自身身份”的名字（macOS LC_ID_DYLIB / Linux SONAME）。
native_set_id() {
    lib="$1"; id="$2"
    case "$(native_platform_kind)" in
        mac)
            install_name_tool -id "$id" "$lib" 2>/dev/null || true
            ;;
        *)
            patchelf --set-soname "$id" "$lib" 2>/dev/null || true
            ;;
    esac
}

# native_add_rpath <lib> <rpath>
# 追加 rpath：已有的保留，重复的不加。
native_add_rpath() {
    lib="$1"; rp="$2"
    existing="$(native_rpath "$lib" | tr '\n' ':' | sed 's/:$//')"
    case "$(native_platform_kind)" in
        mac)
            case ":$existing:" in
                *":$rp:"*) ;;
                *) install_name_tool -add_rpath "$rp" "$lib" 2>/dev/null || true ;;
            esac
            ;;
        *)
            if [ -z "$existing" ]; then
                new="$rp"
            else
                case ":$existing:" in
                    *":$rp:"*) return 0 ;;
                    *) new="$existing:$rp" ;;
                esac
            fi
            patchelf --set-rpath "$new" "$lib" 2>/dev/null || true
            ;;
    esac
}

# native_rpath <lib> : 列出已有的 rpath
native_rpath() {
    lib="$1"
    case "$(native_platform_kind)" in
        mac)
            otool -l "$lib" 2>/dev/null \
                | awk '/cmd LC_RPATH/{f=1;next} f&&/path/{print $2;f=0}' || true
            ;;
        *)
            readelf -d "$lib" 2>/dev/null \
                | sed -n 's/.*(\(RPATH\|RUNPATH\)).*\[\(.*\)\]/\2/p' \
                | tr ':' '\n' || true
            ;;
    esac
}

# native_is_elf <lib> : 0 = ELF, 1 = Mach-O
native_is_elf() {
    case "$(native_platform_kind)" in
        mac) return 1 ;;
        *)
            if command -v file >/dev/null 2>&1; then
                file "$lib" 2>/dev/null | grep -q "ELF" && return 0 || return 1
            fi
            # 没有 file 命令时看魔数
            if head -c 4 "$lib" 2>/dev/null | grep -q "ELF"; then return 0; fi
            return 1
            ;;
    esac
}

# native_rewrite_family <linkdir> <glob> <name-prefix>...
#
# 把同族动态库之间的引用改写成“同目录相邻”：
#   macOS : @loader_path/libfoo.dylib
#   Linux : $ORIGIN/libfoo.so
#
# 传入的 <name-prefix> 用来判定哪些依赖属于同族（例如 libwhisper、libggml）。
# 同族依赖会被改写为相邻文件名，其它依赖保持不动。
native_rewrite_family() {
    linkdir="$1"; glob="$2"; shift 2
    prefixes="$*"

    list="$(mktemp)"
    deps="$(mktemp)"
    trap 'rm -f "$list" "$deps"' EXIT

    for lib in "$linkdir"/$glob; do
        [ -e "$lib" ] || continue
        [ -L "$lib" ] && continue
        echo "$lib" >> "$list"
    done
    [ -s "$list" ] || return 0

    while IFS= read -r lib; do
        [ -n "$lib" ] || continue
        own_base="$(basename "$lib")"

        native_needed_paths "$lib" > "$deps" || true
        while IFS= read -r dep; do
            [ -n "$dep" ] || continue
            dep_base="$(basename "$dep")"
            for p in $prefixes; do
                case "$dep_base" in
                    "$p"*)
                        # 只改写同族依赖
                        case "$(native_platform_kind)" in
                            mac) new="@loader_path/$dep_base" ;;
                            *)   new="\$ORIGIN/$dep_base" ;;
                        esac
                        if [ "$dep" != "$new" ]; then
                            native_change_needed "$lib" "$dep" "$new"
                        fi
                        break
                        ;;
                esac
            done
        done < "$deps"

        # 自身身份也要指向“自己这个文件名”，否则加载器会去找一个不存在的文件。
        own_id="$(native_soname "$lib")"
        case "$(native_platform_kind)" in
            mac) want="@loader_path/$own_base" ;;
            *)   want="$own_base" ;;
        esac
        if [ -n "$own_id" ] && [ "$own_id" != "$want" ]; then
            native_set_id "$lib" "$want"
        fi
    done < "$list"
}

# native_make_dev_symlinks <linkdir> <glob> <soname-prefix>#
# Linux: 为 libfoo.so.N 生成 libfoo.so 软链（链接器 -lfoo 需要）。
native_make_dev_symlinks() {
    linkdir="$1"; glob="$2"; prefix="$3"
    for f in "$linkdir"/$glob; do
        [ -e "$f" ] || continue
        sobase="$(basename "$f")"
        case "$sobase" in
            "$prefix".so.*)
                name="${sobase%%.so.*}"
                link="$linkdir/$name.so"
                [ -e "$link" ] && continue
                ln -sf "$sobase" "$link"
                echo "  linked $name.so -> $sobase"
                ;;
        esac
    done
}

# native_lib_pattern <prefix> : 列出匹配给定前缀的动态库（不限后缀）
native_lib_pattern() {
    prefix="$1"
    for f in "${prefix}".dylib "${prefix}".so "${prefix}".so.* "${prefix}".*; do
        [ -e "$f" ] && echo "$f"
    done
}

# native_collapse_family <linkdir> <prefix>...
#
# Linux: 把 libfoo.so.N / libfoo.so.N.M 收敛为单个不带版本号的 libfoo.so。
#
# 为什么需要：JavaCPP 打包原生 jar 时用的是 Java 代码里 `link` 声明的名字
# （libfoo.so），而不是 staging 目录里的带版本文件名。加载器解析 NEEDED 时
# 却按 SONAME（libfoo.so.1）去找，于是 jar 里明明有 libfoo.so，运行时仍然报
# “libfoo.so.1: 无法打开共享目标文件”。
#
# 做法：每个家族挑一个真实文件（优先不带版本号的那个），把它命名为
# libfoo.so，并把它的 SONAME 以及其它库对它的 NEEDED 引用都改成
# libfoo.so。随后删除同族的多余副本与软链。
native_collapse_family() {
    linkdir="$1"; shift
    case "$(native_platform_kind)" in
        mac) return 0 ;;
    esac

    for prefix in "$@"; do
        # 收集同族的真实文件（跳过软链）。
        candidates=""
        for f in "$linkdir/$prefix".so*; do
            [ -e "$f" ] || continue
            [ -L "$f" ] && continue
            candidates="$candidates $f"
        done
        [ -n "$candidates" ] || continue

        # 目标文件名：不带版本号的那个。
        target="$linkdir/$prefix.so"

        # 选一个真实文件作为内容来源：如果 libfoo.so 本身是真实文件就用它，
        # 否则用最新的带版本文件。
        source=""
        if [ -f "$target" ] && [ ! -L "$target" ]; then
            source="$target"
        else
            source="$(printf '%s\n' $candidates | sort -V | tail -1)"
        fi

        # 先把所有引用 libfoo.so.* 的 NEEDED 改成 libfoo.so。
        # NEEDED 可能是裸 soname（libfoo.so.1），也可能是带目录的形式
        # （$ORIGIN/libfoo.so.1），所以按 basename 判断，并保留目录前缀。
        for lib in "$linkdir"/*.so*; do
            [ -e "$lib" ] || continue
            [ -L "$lib" ] && continue
            for dep in $(native_needed_deps "$lib"); do
                dep_base="${dep##*/}"
                case "$dep_base" in
                    "$prefix".so.*)
                        case "$dep" in
                            */*) new="${dep%/*}/$prefix.so" ;;
                            *)   new="$prefix.so" ;;
                        esac
                        native_change_needed "$lib" "$dep" "$new"
                        ;;
                esac
            done
        done

        # 再用 source 的内容覆盖 libfoo.so（保持一个真实文件）。
        if [ "$source" != "$target" ]; then
            rm -f "$target"
            cp -f "$source" "$target"
            chmod u+w "$target"
        fi
        native_set_id "$target" "$prefix.so"
        # Drop any build-tree RUNPATH left over from linking: the family
        # must resolve from $ORIGIN only, otherwise a test can pass just
        # because the build directory still exists on disk.
        native_add_rpath "$target" '$ORIGIN'
        if [ "$(native_rpath "$target" | tr '\n' ':')" != '$ORIGIN:' ]; then
            patchelf --set-rpath '$ORIGIN' "$target" 2>/dev/null || true
        fi

        # 删掉同族的其它副本和软链。
        for f in "$linkdir/$prefix".so*; do
            [ -e "$f" ] || continue
            [ "$f" = "$target" ] && continue
            rm -f "$f"
        done
        echo "  collapsed $prefix -> $prefix.so"
    done
}
