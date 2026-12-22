# API Notes

## C API

`org.bytedeco.ceres.global.ceres` exposes the C facade from `ceres/c_api.h`:

- `ceres_init()`, `ceres_create_problem()`, `ceres_free_problem(ceres_problem_t)`
- `ceres_problem_add_residual_block(...)` overloads (function pointer + optional
  loss + observation user data)
- `ceres_solve(ceres_problem_t)`
- `ceres_create_huber_loss_function_data`, `ceres_create_softl1_loss_function_data`,
  `ceres_create_cauchy_loss_function_data`, `ceres_create_arctan_loss_function_data`,
  `ceres_create_tolerant_loss_function_data`, `ceres_stock_loss_function`,
  `ceres_free_stock_loss_function_data`

`ceres_cost_function_t` and `ceres_loss_function_t` are JavaCPP callback
function pointers whose `call(...)` method can be overridden in Java.

## C++ API

- `Problem` / `Problem.Options` / `ProblemImpl` — parameter and residual block
  management, bounds, manifolds, constant/variable blocks.
- `Solver` / `Solver.Options` / `Solver.Summary` — full solver configuration and
  convergence report (`BriefReport()`, `FullReport()`, `iterations()`, timings).
- `IterationSummary` and `IterationCallback` (virtual `apply(IterationSummary)`).
- `DynamicCostFunction`, `CostFunction`, `LossFunction`, `Manifold` are
  virtualised: Java subclasses can override `Evaluate` / `apply` and Ceres
  dispatches back into Java through JNI.
- Concrete losses: `TrivialLoss`, `HuberLoss`, `CauchyLoss`, `SoftLOneLoss`,
  `ArctanLoss`, `TolerantLoss`, `TukeyLoss`, `ScaledLoss`, `ComposedLoss`,
  `LossFunctionWrapper`.
- Concrete manifolds: `SubsetManifold`, `QuaternionManifold`,
  `EigenQuaternionManifold`.
- `CRSMatrix`, `Context`, `ParameterBlockOrdering`, `ParameterBlock`,
  `ResidualBlock`, `EvaluationCallback`.

## Ownership rules

`Problem.Options` defaults to `TAKE_OWNERSHIP` for cost functions, loss
functions and manifolds. When passing Java-allocated callback objects, set
`DO_NOT_TAKE_OWNERSHIP` on the relevant ownership field and close the Java
objects explicitly after the solve; otherwise Ceres deletes the native half
twice. `CeresStressTest.java` and `CeresVisualDemo.java` demonstrate the
correct pattern.

## Known binding limitations (by design)

Documented in `ceres/src/main/java/org/bytedeco/ceres/presets/ceres.java`:

- `Solver::Options::callbacks` (`std::vector<IterationCallback*>`) is skipped;
  `IterationCallback` itself is virtualised and callable directly.
- `Problem::GetParameterBlocks`, `GetResidualBlocks`, and their per-block
  variants (`std::vector<double*>*` out-parameters) are skipped; block counts
  are available through `NumParameterBlocks()` / `NumResidualBlocks()`.
- `Solver::Options::IsValid(std::string*)` is skipped.
- Custom Java `Manifold` subclasses are not supported because all four concrete
  manifolds in Ceres 2.2.0 are declared `final`; the built-in manifolds remain
  usable through their constructors.
