# Build Notes

## Coordinates

- `groupId`: `org.bytedeco`
- `artifactId`: `ceres`
- `version`: `2.2.0-1.5.14` (formal release, no `-SNAPSHOT`)
- Java glue JAR: `ceres-2.2.0-1.5.14.jar`
- Native classifier JAR: `ceres-2.2.0-1.5.14-linux-x86_64.jar`

## Directory consistency

The `ceres/` module preserves the exact source tree produced by the
transpilation workspace in `javacpp-mini-torch-aws/javacpp-mini-torch/ceres`:

```
ceres/src/gen/java/org/bytedeco/ceres/...
ceres/src/main/java/org/bytedeco/ceres/presets/ceres.java
ceres/src/main/resources/org/bytedeco/ceres/include/...
ceres/src/test/java/...
ceres/scripts/stage_ceres.sh
```

Packaging adds only:

```
ceres/pom.xml                      # standalone formal-version POM
ceres/native/linux-x86_64/         # committed native runtime
ceres/scripts/stage_committed_native.sh
ceres/scripts/native_tools.sh
```

No generated class or committed header was edited; `build-helper-maven-plugin`
adds `src/gen/java` as a source root so the Java API stays in its original
location rather than being relocated to `src/main/java`.

## Native runtime

`libceres.so` (SONAME `libceres.so.2.2.0`) and `libjniceres.so` are committed
side by side under `ceres/native/linux-x86_64/`. Both carry a portable
`$ORIGIN` RUNPATH; `libjniceres.so` has `NEEDED libceres.so.2.2.0`, which is
supplied by the `libceres.so.2.2.0` symlink to `libceres.so` in both the
committed directory and the packaged classifier JAR. `stage_committed_native.sh`
copies these files plus the GraalVM native-image metadata into
`target/native/` in the JavaCPP resource layout, matching the original build.

## Build commands

```bash
cd ceres
mvn -B clean install
cd ..
bash tools/verify-packaging.sh
bash tools/run-stress.sh /path/to/qwen3.5-0.8b-f16.gguf 6 12
```

On JDK 25, use `java --enable-native-access=ALL-UNNAMED` for the examples
(Foreign Function & Memory API access).
