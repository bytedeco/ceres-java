import org.bytedeco.javacpp.DoublePointer;
import org.bytedeco.javacpp.IntPointer;
import org.bytedeco.javacpp.Pointer;
import org.bytedeco.javacpp.PointerPointer;
import org.bytedeco.ceres.ceres_cost_function_t;
import org.bytedeco.ceres.ceres_problem_t;
import org.bytedeco.ceres.global.ceres;

/**
 * A smoke test for the Ceres Solver JavaCPP bindings.
 *
 * <p>It loads the native library and then solves a tiny least-squares
 * problem through the C API: two parameters (the slope and the
 * intercept of a line) that have to converge on y = 3x + 2, observed
 * through five noisy data points.  Getting a converging solution out
 * of it proves that the problem handles, the cost-function callbacks,
 * the parameter blocks and the solver all survive the trip through the
 * Java glue layer.</p>
 */
public class CeresSmokeTest {
    public static void main(String[] args) {
        System.out.println("=== Ceres Solver JavaCPP smoke test ===");

        // The native library has to load before anything else can be
        // called, and loading it pulls in SuiteSparse and the bundled
        // miniglog.
        ceres_problem_t problem = ceres.ceres_create_problem();
        System.out.println("--- C API ---");
        System.out.println("problem handle  = " + problem);

        // The observations of y = 3x + 2, with a little noise.
        double[] x = { 0.0, 1.0, 2.0, 3.0, 4.0 };
        double[] y = { 2.1, 4.9, 8.2, 10.8, 14.1 };

        // The parameters to solve for: the slope and the intercept.
        DoublePointer parameters = new DoublePointer(2);
        parameters.put(0, 0.0);
        parameters.put(1, 0.0);

        IntPointer blockSizes = new IntPointer(1);
        blockSizes.put(0, 2);

        // The cost function reads the observation back from the opaque
        // user_data pointer, which holds a double[2] of {x, y}.
        ceres_cost_function_t costFunction = new ceres_cost_function_t() {
            @Override
            public int call(Pointer userData, PointerPointer params,
                            DoublePointer residuals, PointerPointer jacobians) {
                DoublePointer obs = new DoublePointer(userData);
                double ox = obs.get(0);
                double oy = obs.get(1);

                DoublePointer p = new DoublePointer(params.get(0));
                residuals.put(0, p.get(0) * ox - oy + p.get(1));

                if (jacobians != null && !jacobians.isNull()) {
                    DoublePointer j = new DoublePointer(jacobians.get(0));
                    j.put(0, ox);
                    j.put(1, 1.0);
                }
                // The C callback's int result is passed straight on as
                // the C++ Evaluate() bool, so 1 means success here.
                return 1;
            }
        };

        for (int i = 0; i < x.length; i++) {
            // Each cost function gets its own {x, y} observation.
            DoublePointer observation = new DoublePointer(2);
            observation.put(0, x[i]);
            observation.put(1, y[i]);

            PointerPointer parameterBlocks = new PointerPointer(1);
            parameterBlocks.put(0, parameters);

            ceres.ceres_problem_add_residual_block(
                    problem,
                    costFunction,
                    observation,
                    null,
                    null,
                    1,      // num_residuals
                    1,      // num_parameter_blocks
                    blockSizes,
                    parameterBlocks);
        }

        System.out.println("residual blocks = " + x.length);

        ceres.ceres_solve(problem);
        ceres.ceres_free_problem(problem);

        double a = parameters.get(0);
        double b = parameters.get(1);
        System.out.println("solution        = a = " + a + ", b = " + b);
        System.out.println("expected        = a = 3.0, b = 2.0");

        // The two numbers should be close to the true line.
        double err = Math.abs(a - 3.0) + Math.abs(b - 2.0);
        if (err > 0.2) {
            System.out.println();
            System.out.println("=== FAILED: error too large (" + err + ") ===");
            System.exit(1);
        }

        // ── The C++ API ──────────────────────────────────────────────
        //
        // The solver options are a plain struct of scalars and enums,
        // and reading them back proves that the enum mappings and the
        // member accessors work.
        System.out.println();
        System.out.println("--- C++ API ---");
        org.bytedeco.ceres.Solver.Options options = new org.bytedeco.ceres.Solver.Options();
        System.out.println("linear_solver_type      = " + options.linear_solver_type()
                + " (" + ceres.LinearSolverTypeToString(options.linear_solver_type()).getString() + ")");
        System.out.println("max_num_iterations      = " + options.max_num_iterations());
        System.out.println("use_nonmonotonic_steps  = " + options.use_nonmonotonic_steps());
        options.max_num_iterations(100);
        System.out.println("after set, iterations   = " + options.max_num_iterations());

        // The enum-to-string helpers come straight from Ceres.
        System.out.println();
        // The enums are ints with the values exposed as constants in
        // global.ceres, the way JavaCPP translates plain C++ enums.
        System.out.println("DENSE_QR as string      = "
                + ceres.LinearSolverTypeToString(ceres.DENSE_QR).getString());
        System.out.println("IsSchurType(DENSE_QR)   = "
                + ceres.IsSchurType(ceres.DENSE_QR));
        System.out.println("DENSE_SCHUR as string   = "
                + ceres.LinearSolverTypeToString(ceres.DENSE_SCHUR).getString());
        System.out.println("IsSchurType(DENSE_SCHUR)= "
                + ceres.IsSchurType(ceres.DENSE_SCHUR));

        System.out.println();
        System.out.println("=== OK ===");
    }
}
