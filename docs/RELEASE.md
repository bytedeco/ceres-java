# Release Notes — 2.2.0-1.5.14

Formal release of the transpiled Ceres Solver 2.2.0 JavaCPP binding, targeting
JavaCPP 1.5.14.

- Coordinates: `org.bytedeco:ceres:2.2.0-1.5.14`
- Two JARs: Java glue (`ceres-2.2.0-1.5.14.jar`) and Linux x86_64 native
  classifier (`ceres-2.2.0-1.5.14-linux-x86_64.jar`); no `-SNAPSHOT`.
- 34 generated Java classes plus the `InfoMapper` preset; C API + C++ API.
- Committed Linux x86_64 native runtime (`libceres.so` + `libjniceres.so`) with
  portable `$ORIGIN` RUNPATH and GraalVM native-image metadata.
- Source tree structure preserved verbatim from `javacpp-mini-torch-aws`.
- Stress validated: smoke test, 1,033-check `CeresStressTest`, 109-check
  `CeresEdgeCaseStress`, `CeresVisualDemo`, and 6-round Qwen3.5-0.8B CUDA
  inference + Ceres combined stress.
