# Ceres Solver JavaCPP Bindings

JavaCPP bindings for [Ceres Solver 2.2.0](https://ceres-solver.org/), published
under the formal release coordinates `org.bytedeco:ceres:2.2.0-1.5.14` (Java glue
JAR) with a separate platform-classified native JAR
`org.bytedeco:ceres:2.2.0-1.5.14:<platform>`. This is a formal release version —
no `-SNAPSHOT`.

The project is a self-contained extraction of the Ceres Java transpilation work
from `javacpp-mini-torch-aws`, following the same layout and packaging approach
as the Hugging Face `tokenizers` Java binding upload. The directory structure is
identical before and after packaging: `ceres/src/gen/java/...`,
`ceres/src/main/java/...`, `ceres/src/main/resources/...`,
`ceres/native/<platform>/`, `ceres/scripts/`, and `ceres/pom.xml` are preserved
verbatim from the transpilation workspace.

## What is bound

Ceres Solver 2.2.0 exposes two layers, and both are transpiled:

| Layer | Java entry points |
|---|---|
| C API (`ceres/c_api.h`) | `org.bytedeco.ceres.global.ceres` (`ceres_create_problem`, `ceres_problem_add_residual_block`, `ceres_solve`, `ceres_free_problem`, `ceres_init`, stock loss data helpers), `ceres_problem_t`, `ceres_residual_block_id_t`, `ceres_cost_function_t`, `ceres_loss_function_t` |
| C++ API | `Problem`, `ProblemImpl`, `Solver` (`Options` / `Summary`), `IterationSummary`, `IterationCallback`, `CostFunction`, `DynamicCostFunction`, `LossFunction` + `TrivialLoss` / `HuberLoss` / `CauchyLoss` / `SoftLOneLoss` / `ArctanLoss` / `TolerantLoss` / `TukeyLoss` / `ScaledLoss` / `ComposedLoss` / `LossFunctionWrapper`, `Manifold` + `SubsetManifold` / `QuaternionManifold` / `EigenQuaternionManifold`, `CRSMatrix`, `Context`, `ParameterBlock`, `ParameterBlockOrdering`, `ResidualBlock`, `EvaluationCallback` |

Generated Java classes live in `ceres/src/gen/java/org/bytedeco/ceres/` and are
committed so the binding is reproducible without Ceres/Eigen headers on the build
host. The `InfoMapper` preset lives in
`ceres/src/main/java/org/bytedeco/ceres/presets/ceres.java`; the two committed
parser headers (`ceres_prelude.h` and the patched `ceres/ordered_groups.h`) live
in `ceres/src/main/resources/org/bytedeco/ceres/include/`.

The binding uses virtualised `CostFunction`, `DynamicCostFunction`,
`IterationCallback` and `LossFunction`, so a Java subclass can supply residuals,
losses and callbacks that Ceres calls back into through JNI. `Solver::Options::callbacks`
and `std::vector<double*>` out-parameters are intentionally skipped (no JavaCPP
equivalent), and their rationale is documented in the preset source.

## Maven coordinates

```xml
<dependency>
  <groupId>org.bytedeco</groupId>
  <artifactId>ceres</artifactId>
  <version>2.2.0-1.5.14</version>
</dependency>
<dependency>
  <groupId>org.bytedeco</groupId>
  <artifactId>ceres</artifactId>
  <version>2.2.0-1.5.14</version>
  <classifier>linux-x86_64</classifier>
</dependency>
```

A JavaCPP platform profile adds the `linux-x86_64` native classifier
automatically for a plain `org.bytedeco:ceres` dependency.

`mvn -B -f ceres/pom.xml clean install` produces exactly two artifacts:

| Artifact | Contents |
|---|---|
| `ceres-2.2.0-1.5.14.jar` | Java glue classes + parser headers (no native binaries) |
| `ceres-2.2.0-1.5.14-linux-x86_64.jar` | `libjniceres.so`, `libceres.so`, `libceres.so.2.2.0`, and GraalVM native-image metadata under `META-INF/native-image/linux-x86_64/` |

The committed native runtime lives under `ceres/native/linux-x86_64/`, mirroring
the JavaCPP resource layout `org/bytedeco/ceres/linux-x86_64/`.
`ceres/scripts/stage_committed_native.sh` stages it plus `libjniceres.so` into
`target/native/` before packaging. Both committed `.so` files use a portable
`$ORIGIN` RUNPATH and `libceres.so` has SONAME `libceres.so.2.2.0`, so no Ceres
installation or C++ compiler is required for `mvn clean install`.

## Build and verify

```bash
mvn -B -f ceres/pom.xml clean install
tools/verify-packaging.sh
tools/run-stress.sh
```

To additionally run the Qwen3.5 GPU inference combined stress, pass the local
GGUF model path and optional round / token counts:

```bash
tools/run-stress.sh /path/to/qwen3.5-0.8b-f16.gguf 6 12
```

To regenerate the committed native runtime from Ceres 2.2.0 sources
(development only, requires the Ceres 2.2.0 source tree, CMake, Eigen and
JavaCPP 1.5.14), use `ceres/scripts/stage_ceres.sh` together with
`ceres/pom.xml` in the original `javacpp-mini-torch-aws` build environment.

## Testing and stress benchmarks

The suite exercises every layer of the transpiled binding:

- `CeresSmokeTest` — C API line fit (`y = 3x + 2`), plus `Solver::Options` and
  enum-to-string round trips.
- `CeresStressTest` — 11 sections: 300 C-API line fits, 100 × 20-line batch
  problems, 100 Rosenbrock runs, 100 paired Huber-vs-plain robust fits, 200
  C++ API `Problem`/`Options`/`Summary` rounds, enum surface, a 40-residual
  circle fit implemented as Java `DynamicCostFunction` subclasses dispatched
  back from Ceres, 8-thread concurrency (200 solves), 20k pointer-allocation
  churn, and JNI memory hygiene.
- `CeresEdgeCaseStress` — 12 sections: all 7 concrete `LossFunction` classes,
  `ComposedLoss`, `ScaledLoss`, `LossFunctionWrapper`, a Java `LossFunction`
  subclass and the C loss callback; `SubsetManifold`, `QuaternionManifold`,
  `EigenQuaternionManifold` `Plus`/`Minus` round trips; `IterationCallback`
  virtual `apply()` and callback/termination enums; parameter bounds, constant
  and variable blocks; `Context`; `CRSMatrix`; numeric gradient checking;
  all 7 `LinearSolverType` enum values and `IsSchurType`; empty/degenerate
  problems and a 1000× outlier with robust loss; mixed C/C++ API 8-thread
  concurrency; and native memory balance.
- `CeresVisualDemo` — fits a circle through the C++ API with Java residuals,
  reads back the solver's `IterationSummary` vector, and emits an SVG chart
  plus two CSVs.
- `GpuQwen35CeresStress` — runs real CUDA inference on the local
  Qwen3.5-0.8B FP16 GGUF model via the transpiled llama.cpp JavaCPP bindings
  (`n_gpu_layers=99`), interleaving a fresh Java-residual Ceres solve on every
  GPU round to detect native symbol collisions, loader interference, allocator
  pressure, callback corruption and leaks when the numeric solver and a CUDA
  inference engine coexist in one JVM.

Verified on Linux x86_64 with an NVIDIA RTX 4060 Laptop GPU: Ceres 2.2.0 loaded,
CUDA0 backend detected, Qwen3.5-0.8B (772,845,888 params, 248,320 vocab tokens)
generated 72 tokens across 6 GPU rounds (~59 tok/s), all 6 concurrent Ceres
circle fits converged with worst error `6.1e-3`, and the post-GPU Ceres C API
solve recovered `y = 3x + 2` exactly.

## Layout

```
.
├── README.md
├── LICENSE.txt
├── ceres/                              # Maven module org.bytedeco:ceres
│   ├── pom.xml                         # version 2.2.0-1.5.14
│   ├── native/linux-x86_64/            # committed Ceres 2.2.0 runtime + JNI shim
│   ├── scripts/
│   │   ├── stage_committed_native.sh   # stages committed libs for packaging
│   │   ├── stage_ceres.sh              # upstream library staging / rpath rewrite
│   │   └── native_tools.sh             # POSIX native binary helpers
│   └── src/
│       ├── gen/java/org/bytedeco/ceres/        # generated Java API
│       ├── main/java/org/bytedeco/ceres/presets/ceres.java
│       ├── main/resources/org/bytedeco/ceres/include/
│       └── test/java/                          # smoke, stress and visual demo
├── examples/                           # stress & Qwen3.5 GPU examples
├── tools/                              # stress runner + packaging verifier
├── docs/                               # build, API and release notes
└── .github/workflows/ceres-java-ci.yml # CI: mvn install + verify + stress
```

## License

JavaCPP bindings: Apache License 2.0 (see `LICENSE.txt`). Ceres Solver is
distributed under the BSD 3-Clause license.
