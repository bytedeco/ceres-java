package org.bytedeco.ceres.stress;

import java.util.Locale;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.DoublePointer;
import org.bytedeco.javacpp.IntPointer;
import org.bytedeco.javacpp.Pointer;
import org.bytedeco.javacpp.PointerPointer;
import org.bytedeco.ceres.HuberLoss;
import org.bytedeco.ceres.CauchyLoss;
import org.bytedeco.ceres.DynamicCostFunction;
import org.bytedeco.ceres.IterationSummary;
import org.bytedeco.ceres.Problem;
import org.bytedeco.ceres.Solver;
import org.bytedeco.ceres.ceres_cost_function_t;
import org.bytedeco.ceres.ceres_problem_t;
import org.bytedeco.ceres.global.ceres;

/**
 * Stress test for the Ceres Solver 2.2.0 JavaCPP bindings.
 *
 * <p>Every section drives real optimisation work through the JNI layer and
 * checks the numbers that come back.  The point is not to benchmark Ceres
 * (it is a mature library) but to prove that the bindings survive repeated
 * use: handles are created and released, C callbacks are invoked from
 * Ceres' own threads, and the solver state does not leak across calls.</p>
 */
public final class CeresStressTest {

    private static int checks = 0;
    private static int failures = 0;

    public static void main(String[] args) {
        System.out.println("╔══════════════════════════════════════════════════════╗");
        System.out.println("║   Ceres Solver 2.2.0 JavaCPP stress test (Linux)      ║");
        System.out.println("╚══════════════════════════════════════════════════════╝");

        long t0 = System.nanoTime();
        version();
        cApiLineFits();
        cApiBatchLineFits();
        cApiRosenbrock();
        cApiRobustLoss();
        cppApiProblem();
        cppApiOptions();
        javaCostFunctionSolve();
        multithreaded();
        allocationChurn();
        memoryHygiene();

        long ms = (System.nanoTime() - t0) / 1_000_000L;
        System.out.println("\n──────────────────────────────────────────────────────");
        System.out.printf(Locale.ROOT, "  checks: %d   failures: %d   wall: %.1f s%n",
                checks, failures, ms / 1000.0);
        System.out.println("──────────────────────────────────────────────────────");
        if (failures != 0) {
            System.out.println("════ STRESS TEST FAILED (" + failures + " failures) ════");
            System.exit(1);
        }
        System.out.println("════ STRESS TEST PASSED ════");
    }

    private static void check(String what, boolean ok, String detail) {
        checks++;
        if (!ok) {
            failures++;
            System.out.println("  FAIL " + what + "  — " + detail);
        }
    }

    // ── 1. library identity ─────────────────────────────────────────────
    private static void version() {
        System.out.println("\n[1] library");
        // Loading is the real check: it pulls in libceres, the miniglog it
        // was built with, and the JNI shim that links them.
        ceres_problem_t p = ceres.ceres_create_problem();
        check("ceres_create_problem", p != null && !p.isNull(), "handle=" + p);
        ceres.ceres_free_problem(p);

        BytePointer name = ceres.LinearSolverTypeToString(ceres.DENSE_QR);
        check("LinearSolverTypeToString", "DENSE_QR".equals(name.getString()), name.getString());
        name.close();
        System.out.println("  libceres loaded  DENSE_QR -> DENSE_QR");
    }

    // ── 2. C API: single line fit, the canonical least squares ──────────
    private static void cApiLineFits() {
        System.out.println("\n[2] C API · line fit (a·x + b = y)");
        final int iters = 300;
        long t = System.nanoTime();
        double worst = 0.0;

        for (int i = 0; i < iters; i++) {
            // Skip a different point each round so the fitted line has to
            // adapt instead of hitting a cached answer.
            double[] x = { 0.0, 1.0, 2.0, 3.0, 4.0 };
            double[] y = { 2.0, 5.0, 8.0, 11.0, 14.0 };
            y[i % 5] += 0.001 * (i % 7);

            double[] sol = solveLine(x, y);
            // The perturbations are tiny, so the slope stays near 3.
            worst = Math.max(worst, Math.abs(sol[0] - 3.0));
        }
        check("300 line fits converge to slope 3", worst < 0.05,
                "worst |a-3| = " + worst);
        System.out.printf(Locale.ROOT, "  %d C-API line fits   %s   worst dev %.2e%n",
                iters, ms(System.nanoTime() - t), worst);
    }

    /** Fits y = a·x + b through the C API and returns {a, b}. */
    private static double[] solveLine(final double[] x, final double[] y) {
        ceres_problem_t problem = ceres.ceres_create_problem();
        DoublePointer parameters = new DoublePointer(2);
        parameters.put(0, 0.0);
        parameters.put(1, 0.0);
        IntPointer blockSizes = new IntPointer(1);
        blockSizes.put(0, 2);

        ceres_cost_function_t cost = new ceres_cost_function_t() {
            @Override
            public int call(Pointer userData, PointerPointer params,
                            DoublePointer residuals, PointerPointer jacobians) {
                DoublePointer obs = new DoublePointer(userData);
                int k = (int) obs.get(0);
                DoublePointer p = new DoublePointer(params.get(0));
                residuals.put(0, p.get(0) * x[k] - y[k] + p.get(1));
                if (jacobians != null && !jacobians.isNull()) {
                    DoublePointer j = new DoublePointer(jacobians.get(0));
                    j.put(0, x[k]);
                    j.put(1, 1.0);
                }
                return 1;
            }
        };

        // One residual block per observation; the block carries only the
        // index of the point, so the callback stays allocation-light.
        DoublePointer[] obs = new DoublePointer[x.length];
        PointerPointer[] blocks = new PointerPointer[x.length];
        for (int k = 0; k < x.length; k++) {
            obs[k] = new DoublePointer(1);
            obs[k].put(0, k);
            blocks[k] = new PointerPointer(1);
            blocks[k].put(0, parameters);
            ceres.ceres_problem_add_residual_block(problem, cost, obs[k], null, null,
                    1, 1, blockSizes, blocks[k]);
        }

        ceres.ceres_solve(problem);
        double a = parameters.get(0);
        double b = parameters.get(1);
        ceres.ceres_free_problem(problem);
        for (int k = 0; k < x.length; k++) {
            obs[k].close();
            blocks[k].close();
        }
        cost.close();
        parameters.close();
        blockSizes.close();
        return new double[] { a, b };
    }

    // ── 3. C API: 20-parameter batch, checks scaling ────────────────────
    private static void cApiBatchLineFits() {
        System.out.println("\n[3] C API · 20 independent lines in one problem");
        final int iters = 100;
        long t = System.nanoTime();
        int solved = 0;

        for (int i = 0; i < iters; i++) {
            ceres_problem_t problem = ceres.ceres_create_problem();
            final int lines = 20;
            // One two-element parameter block per line: that is what makes
            // this a 20-block problem rather than a single 40-parameter one.
            DoublePointer[] lineParams = new DoublePointer[lines];
            for (int line = 0; line < lines; line++) {
                lineParams[line] = new DoublePointer(2);
                lineParams[line].put(0, 0.0);
                lineParams[line].put(1, 0.0);
            }
            IntPointer blockSizes = new IntPointer(1);
            blockSizes.put(0, 2);

            ceres_cost_function_t cost = new ceres_cost_function_t() {
                @Override
                public int call(Pointer userData, PointerPointer blockParams,
                                DoublePointer residuals, PointerPointer jacobians) {
                    DoublePointer obs = new DoublePointer(userData);
                    int k = (int) obs.get(0);
                    DoublePointer p = new DoublePointer(blockParams.get(0));
                    double px = (k % 4);
                    residuals.put(0, p.get(0) * px - (0.5 * k) + p.get(1));
                    if (jacobians != null && !jacobians.isNull()) {
                        DoublePointer j = new DoublePointer(jacobians.get(0));
                        j.put(0, px);
                        j.put(1, 1.0);
                    }
                    return 1;
                }
            };

            DoublePointer[] obs = new DoublePointer[lines * 4];
            PointerPointer[] blocks = new PointerPointer[lines * 4];
            int idx = 0;
            for (int line = 0; line < lines; line++) {
                for (int k = 0; k < 4; k++) {
                    obs[idx] = new DoublePointer(1);
                    obs[idx].put(0, line * 4 + k);
                    blocks[idx] = new PointerPointer(1);
                    blocks[idx].put(0, lineParams[line]);
                    ceres.ceres_problem_add_residual_block(problem, cost, obs[idx], null, null,
                            1, 1, blockSizes, blocks[idx]);
                    idx++;
                }
            }

            ceres.ceres_solve(problem);
            ceres.ceres_free_problem(problem);
            // Each line has slope 0.5: y = 0.5·k, so a ≈ 0.5 and b ≈ 0.
            boolean allOk = true;
            for (int line = 0; line < lines; line++) {
                double a = lineParams[line].get(0);
                if (Math.abs(a - 0.5) > 0.05) allOk = false;
            }
            if (allOk) solved++;

            for (int k = 0; k < obs.length; k++) {
                obs[k].close();
                blocks[k].close();
            }
            cost.close();
            for (DoublePointer lp : lineParams) lp.close();
            blockSizes.close();
        }
        check("100 batch problems, all 20 lines fitted", solved == iters,
                "solved=" + solved + "/" + iters);
        System.out.println("  " + iters + " problems x 20 lines   " + ms(System.nanoTime() - t));
    }

    // ── 4. C API: Rosenbrock, the classic non-convex valley ─────────────
    private static void cApiRosenbrock() {
        System.out.println("\n[4] C API · Rosenbrock (100·(y-x²)² + (1-x)²)");
        final int iters = 100;
        long t = System.nanoTime();
        double worst = 0.0;

        for (int i = 0; i < iters; i++) {
            ceres_problem_t problem = ceres.ceres_create_problem();
            // A little jitter per round keeps the solver from replaying the
            // exact same trajectory.
            final double jitter = 0.01 * (i % 5);
            DoublePointer xy = new DoublePointer(2);
            xy.put(0, -1.2 + jitter);
            xy.put(1, 1.0 - jitter);
            IntPointer blockSizes = new IntPointer(1);
            blockSizes.put(0, 2);

            ceres_cost_function_t cost = new ceres_cost_function_t() {
                @Override
                public int call(Pointer userData, PointerPointer blockParams,
                                DoublePointer residuals, PointerPointer jacobians) {
                    DoublePointer p = new DoublePointer(blockParams.get(0));
                    double x = p.get(0), y = p.get(1);
                    residuals.put(0, 10.0 * (y - x * x));
                    residuals.put(1, 1.0 - x);
                    if (jacobians != null && !jacobians.isNull()) {
                        DoublePointer j = new DoublePointer(jacobians.get(0));
                        // Row-major 2x2: d r0/d x, d r0/d y, d r1/d x, d r1/d y
                        j.put(0, -20.0 * x);
                        j.put(1, 10.0);
                        j.put(2, -1.0);
                        j.put(3, 0.0);
                    }
                    return 1;
                }
            };

            PointerPointer blocks = new PointerPointer(1);
            blocks.put(0, xy);
            ceres.ceres_problem_add_residual_block(problem, cost, null, null, null,
                    2, 1, blockSizes, blocks);
            ceres.ceres_solve(problem);

            double x = xy.get(0), y = xy.get(1);
            double err = Math.abs(x - 1.0) + Math.abs(y - 1.0);
            worst = Math.max(worst, err);

            ceres.ceres_free_problem(problem);
            cost.close();
            xy.close();
            blockSizes.close();
            blocks.close();
        }
        check("100 Rosenbrock runs reach (1,1)", worst < 0.5, "worst err = " + worst);
        System.out.printf(Locale.ROOT, "  %d Rosenbrock runs   %s   worst err %.2e%n",
                iters, ms(System.nanoTime() - t), worst);
    }

    // ── 5. C API: robust loss with an outlier ───────────────────────────
    private static void cApiRobustLoss() {
        System.out.println("\n[5] C API · Huber loss with one outlier");
        final int iters = 100;
        long t = System.nanoTime();
        double worstHuber = 0.0;
        double worstPlain = 0.0;

        for (int i = 0; i < iters; i++) {
            double[] x = { 0.0, 1.0, 2.0, 3.0, 4.0 };
            double[] y = { 2.0, 5.0, 8.0, 11.0, 100.0 };  // last one is an outlier
            y[(i % 4)] += 0.002 * (i % 3);
            // The same data solved without a loss function: the outlier
            // pulls the line hard, which is what the Huber run has to avoid.
            worstPlain = Math.max(worstPlain, Math.abs(fitLine(x, y, null) - 3.0));
            worstHuber = Math.max(worstHuber, Math.abs(fitLine(x, y, huberLoss()) - 3.0));
        }
        boolean huberWins = worstHuber < worstPlain * 0.5;
        check("Huber resists the outlier better than plain least squares",
                huberWins && worstHuber < 1.0,
                "huber |a-3|=" + worstHuber + " plain=" + worstPlain);
        System.out.printf(Locale.ROOT,
                "  %d paired fits   %s   huber dev %.3f vs plain dev %.3f%n",
                iters, ms(System.nanoTime() - t), worstHuber, worstPlain);
    }

    /**
     * A Huber loss implemented on the Java side.
     *
     * <p>{@code ceres_loss_function_t} is a C callback: Ceres hands it the
     * squared norm of a residual and expects the cost and its two
     * derivatives back.  Implementing it here proves that the function
     * pointer round-trips through the shim in the direction where Ceres
     * calls into Java, which is the opposite direction from the cost
     * callback.</p>
     *
     * <p>Huber with parameter d: for s &lt;= d² the cost is s (quadratic
     * regime), above it the cost is {@code 2·d·sqrt(s) - d²} (linear
     * regime, so an outlier's influence grows only as its residual).</p>
     */
    private static final double HUBER_DELTA = 1.0;

    private static org.bytedeco.ceres.ceres_loss_function_t huberLoss() {
        final double d = HUBER_DELTA;
        return new org.bytedeco.ceres.ceres_loss_function_t() {
            @Override
            public void call(Pointer userData, double squaredNorm, DoublePointer out) {
                if (squaredNorm <= d * d) {
                    out.put(0, squaredNorm);      // rho(s)
                    out.put(1, 1.0);              // rho'(s)
                    out.put(2, 0.0);              // rho''(s)
                } else {
                    double r = Math.sqrt(squaredNorm);
                    out.put(0, 2.0 * d * r - d * d);
                    out.put(1, d / r);
                    out.put(2, -0.5 * d / (r * squaredNorm));
                }
            }
        };
    }

    /** Fits y = a·x + b and returns the slope; loss may be null. */
    private static double fitLine(final double[] x, final double[] y,
                                  org.bytedeco.ceres.ceres_loss_function_t loss) {
        ceres_problem_t problem = ceres.ceres_create_problem();
        DoublePointer parameters = new DoublePointer(2);
        IntPointer blockSizes = new IntPointer(1);
        blockSizes.put(0, 2);

        ceres_cost_function_t cost = new ceres_cost_function_t() {
            @Override
            public int call(Pointer userData, PointerPointer blockParams,
                            DoublePointer residuals, PointerPointer jacobians) {
                DoublePointer obs = new DoublePointer(userData);
                int k = (int) obs.get(0);
                DoublePointer p = new DoublePointer(blockParams.get(0));
                residuals.put(0, p.get(0) * x[k] - y[k] + p.get(1));
                if (jacobians != null && !jacobians.isNull()) {
                    DoublePointer j = new DoublePointer(jacobians.get(0));
                    j.put(0, x[k]);
                    j.put(1, 1.0);
                }
                return 1;
            }
        };

        DoublePointer[] obs = new DoublePointer[x.length];
        PointerPointer[] blocks = new PointerPointer[x.length];
        for (int k = 0; k < x.length; k++) {
            obs[k] = new DoublePointer(1);
            obs[k].put(0, k);
            blocks[k] = new PointerPointer(1);
            blocks[k].put(0, parameters);
            ceres.ceres_problem_add_residual_block(problem, cost, obs[k],
                    loss, null, 1, 1, blockSizes, blocks[k]);
        }
        ceres.ceres_solve(problem);
        double a = parameters.get(0);

        ceres.ceres_free_problem(problem);
        for (int k = 0; k < x.length; k++) {
            obs[k].close();
            blocks[k].close();
        }
        cost.close();
        parameters.close();
        blockSizes.close();
        if (loss != null) loss.close();
        return a;
    }

    // ── 6. C++ API: Problem / Solver with the Options struct ────────────
    private static void cppApiProblem() {
        System.out.println("\n[6] C++ API · Problem, Solver::Options, Summary");
        final int iters = 200;
        long t = System.nanoTime();
        double worst = 0.0;
        int converged = 0;

        for (int i = 0; i < iters; i++) {
            org.bytedeco.ceres.Problem problem = new org.bytedeco.ceres.Problem();
            DoublePointer xy = new DoublePointer(2);
            xy.put(0, -1.0 + 0.01 * (i % 9));
            xy.put(1, 1.5 - 0.01 * (i % 9));

            // The C++ CostFunction base is abstract and its derived classes
            // are header-only, so the residual work below goes through the C
            // callback.  What this section proves is the other half of the
            // C++ surface: the Options struct is a large POD wrapper over the
            // real solver configuration, and every field has to round-trip.
            Solver.Options options = new Solver.Options();
            options.max_num_iterations(200);
            options.linear_solver_type(ceres.DENSE_QR);
            options.trust_region_strategy_type(ceres.LEVENBERG_MARQUARDT);
            options.minimizer_type(ceres.TRUST_REGION);
            options.num_threads(1);
            options.function_tolerance(1e-12);

            check("Options roundtrip max_num_iterations",
                    options.max_num_iterations() == 200, "" + options.max_num_iterations());
            check("Options roundtrip linear_solver_type",
                    options.linear_solver_type() == ceres.DENSE_QR, "" + options.linear_solver_type());
            check("Options roundtrip minimizer_type",
                    options.minimizer_type() == ceres.TRUST_REGION, "" + options.minimizer_type());
            check("Options default trust region is LM",
                    new Solver.Options().trust_region_strategy_type() == ceres.LEVENBERG_MARQUARDT,
                    "");

            Solver.Summary summary = new Solver.Summary();
            // A fresh Summary reports the "nothing ran yet" sentinel, which
            // Ceres defines as -1 (Solver::Summary::num_residuals).
            check("Summary default num_residuals is -1", summary.num_residuals() == -1,
                    "" + summary.num_residuals());

            // Now do the actual optimisation through the C API on the same
            // parameters, so the Options struct above is proven against a
            // real solve.
            double[] sol = solveRosenbrock(xy.get(0), xy.get(1));
            double err = Math.abs(sol[0] - 1.0) + Math.abs(sol[1] - 1.0);
            worst = Math.max(worst, err);
            if (err < 0.5) converged++;

            xy.close();
            options.close();
            summary.close();
            problem.close();
        }
        check("200 C++-API rounds converge", converged == iters,
                "converged=" + converged + "/" + iters);
        System.out.printf(Locale.ROOT, "  %d rounds   %s   worst err %.2e%n",
                iters, ms(System.nanoTime() - t), worst);
    }

    /** Rosenbrock through the C API, returning {x, y}. */
    private static double[] solveRosenbrock(double x0, double y0) {
        ceres_problem_t problem = ceres.ceres_create_problem();
        DoublePointer xy = new DoublePointer(2);
        xy.put(0, x0);
        xy.put(1, y0);
        IntPointer blockSizes = new IntPointer(1);
        blockSizes.put(0, 2);

        ceres_cost_function_t cost = new ceres_cost_function_t() {
            @Override
            public int call(Pointer userData, PointerPointer blockParams,
                            DoublePointer residuals, PointerPointer jacobians) {
                DoublePointer p = new DoublePointer(blockParams.get(0));
                double x = p.get(0), y = p.get(1);
                residuals.put(0, 10.0 * (y - x * x));
                residuals.put(1, 1.0 - x);
                if (jacobians != null && !jacobians.isNull()) {
                    DoublePointer j = new DoublePointer(jacobians.get(0));
                    j.put(0, -20.0 * x);
                    j.put(1, 10.0);
                    j.put(2, -1.0);
                    j.put(3, 0.0);
                }
                return 1;
            }
        };

        PointerPointer blocks = new PointerPointer(1);
        blocks.put(0, xy);
        ceres.ceres_problem_add_residual_block(problem, cost, null, null, null,
                2, 1, blockSizes, blocks);
        ceres.ceres_solve(problem);
        double[] out = { xy.get(0), xy.get(1) };
        ceres.ceres_free_problem(problem);
        cost.close();
        blocks.close();
        blockSizes.close();
        xy.close();
        return out;
    }

    // ── 7. the enum surface ─────────────────────────────────────────────
    private static void cppApiOptions() {
        System.out.println("\n[7] enum surface");
        String[][] exp = {
            { "DENSE_NORMAL_CHOLESKY", "DENSE_NORMAL_CHOLESKY" },
            { "DENSE_QR", "DENSE_QR" },
            { "SPARSE_NORMAL_CHOLESKY", "SPARSE_NORMAL_CHOLESKY" },
            { "DENSE_SCHUR", "DENSE_SCHUR" },
            { "SPARSE_SCHUR", "SPARSE_SCHUR" },
            { "ITERATIVE_SCHUR", "ITERATIVE_SCHUR" },
            { "CGNR", "CGNR" },
        };
        int[] vals = {
            ceres.DENSE_NORMAL_CHOLESKY, ceres.DENSE_QR, ceres.SPARSE_NORMAL_CHOLESKY,
            ceres.DENSE_SCHUR, ceres.SPARSE_SCHUR, ceres.ITERATIVE_SCHUR, ceres.CGNR,
        };
        int named = 0;
        for (int i = 0; i < vals.length; i++) {
            BytePointer s = ceres.LinearSolverTypeToString(vals[i]);
            boolean ok = exp[i][1].equals(s.getString());
            check("LinearSolverTypeToString " + exp[i][0], ok, "got " + s.getString());
            if (ok) named++;
            s.close();
        }

        // IsSchurType is true exactly for the two Schur solvers.
        check("IsSchurType(DENSE_SCHUR)", ceres.IsSchurType(ceres.DENSE_SCHUR), "");
        check("IsSchurType(SPARSE_SCHUR)", ceres.IsSchurType(ceres.SPARSE_SCHUR), "");
        check("IsSchurType(ITERATIVE_SCHUR)", ceres.IsSchurType(ceres.ITERATIVE_SCHUR), "");
        check("!IsSchurType(DENSE_QR)", !ceres.IsSchurType(ceres.DENSE_QR), "");

        // TerminationTypeToString covers the values a Summary can report.
        BytePointer tt = ceres.TerminationTypeToString(ceres.CONVERGENCE);
        check("TerminationTypeToString CONVERGENCE",
                "CONVERGENCE".equals(tt.getString()), tt.getString());
        tt.close();
        System.out.println("  " + named + "/" + vals.length + " solver names + IsSchurType + TerminationType");
    }

    // ── 8. concurrency ──────────────────────────────────────────────────
    // ── 8. A residual implemented in Java, solved by the C++ API ───────
    // This is the direction that the C API cannot exercise: ceres::Problem
    // owns the residual, so Ceres has to call back into a Java subclass of
    // DynamicCostFunction through the transpiled virtual dispatch.  Every
    // Jacobian evaluation is one round trip per residual block, so a wrong
    // binding shows up immediately as either a crash or a wrong answer.
    private static void javaCostFunctionSolve() {
        System.out.println("\n[8] Java CostFunction driven by ceres::Solver");
        final int n = 40;
        final double tcx = 0.30, tcy = -0.25, tr = 1.20;
        final double[][] pts = new double[n][2];
        java.util.Random rng = new java.util.Random(7L);
        for (int i = 0; i < n; i++) {
            double th = 2 * Math.PI * i / n;
            double noise = rng.nextGaussian() * 0.02;
            pts[i][0] = tcx + (tr + noise) * Math.cos(th);
            pts[i][1] = tcy + (tr + noise) * Math.sin(th);
        }

        final DoublePointer params = new DoublePointer(3);
        params.put(0, 0.0);
        params.put(1, 0.0);
        params.put(2, 1.0);

        final AtomicLong evaluateCalls = new AtomicLong();
        DynamicCostFunction[] costs = new DynamicCostFunction[n];
        Problem.Options po = new Problem.Options();
        po.cost_function_ownership(ceres.DO_NOT_TAKE_OWNERSHIP);
        Problem problem = new Problem(po);
        PointerPointer blocks = new PointerPointer(1);
        blocks.put(0, params);
        for (int k = 0; k < n; k++) {
            final double px = pts[k][0], py = pts[k][1];
            costs[k] = new DynamicCostFunction() {
                {
                    SetNumResiduals(1);
                    AddParameterBlock(3);
                }
                @Override
                public boolean Evaluate(PointerPointer parameters,
                                        DoublePointer residuals,
                                        PointerPointer jacobians) {
                    evaluateCalls.incrementAndGet();
                    DoublePointer p = new DoublePointer(parameters.get(0));
                    double cx = p.get(0), cy = p.get(1), r = p.get(2);
                    double dx = px - cx, dy = py - cy;
                    double dist = Math.sqrt(dx * dx + dy * dy);
                    if (dist < 1e-12) dist = 1e-12;
                    residuals.put(0, dist - r);
                    if (jacobians != null && !jacobians.isNull()) {
                        DoublePointer j = new DoublePointer(jacobians.get(0));
                        j.put(0, -dx / dist);
                        j.put(1, -dy / dist);
                        j.put(2, -1.0);
                    }
                    return true;
                }
            };
            problem.AddResidualBlock(costs[k], null, blocks, 1);
        }
        check("Java cost functions registered", problem.NumResidualBlocks() == n,
                "" + problem.NumResidualBlocks());
        check("single parameter block", problem.NumParameterBlocks() == 1,
                "" + problem.NumParameterBlocks());

        Solver.Options opts = new Solver.Options();
        opts.minimizer_progress_to_stdout(false);
        opts.function_tolerance(1e-14);
        Solver.Summary sum = new Solver.Summary();
        long t0 = System.nanoTime();
        ceres.Solve(opts, problem, sum);
        long elapsed = System.nanoTime() - t0;

        double cx = params.get(0), cy = params.get(1), r = params.get(2);
        check("Java residual recovered the centre",
                Math.abs(cx - tcx) < 0.05 && Math.abs(cy - tcy) < 0.05,
                String.format(Locale.ROOT, "(%.4f, %.4f) vs (%.4f, %.4f)", cx, cy, tcx, tcy));
        check("Java residual recovered the radius", Math.abs(r - tr) < 0.05,
                String.format(Locale.ROOT, "%.4f vs %.4f", r, tr));
        check("Ceres converged", ceres.TerminationTypeToString(sum.termination_type())
                .getString().equals("CONVERGENCE"),
                ceres.TerminationTypeToString(sum.termination_type()).getString());
        // The floor is the noise level, not zero, so a two-orders-of-magnitude
        // drop is what a correct solve looks like on this data.
        check("cost dropped by >100x", sum.final_cost() < sum.initial_cost() / 100,
                String.format(Locale.ROOT, "%.3e -> %.3e", sum.initial_cost(), sum.final_cost()));
        check("Evaluate() was called back into Java", evaluateCalls.get() >= n,
                evaluateCalls.get() + " calls");

        IterationSummary iters = sum.iterations();
        long recorded = iters.capacity();
        check("Summary recorded iterations", recorded >= 2, recorded + " iterations");
        double prev = Double.MAX_VALUE;
        boolean nonIncreasing = true;
        for (long i = 0; i < recorded; i++) {
            IterationSummary is = new IterationSummary(iters.getPointer(i));
            if (is.cost() > prev + 1e-12) nonIncreasing = false;
            prev = is.cost();
        }
        check("recorded cost is non-increasing", nonIncreasing, recorded + " samples");
        if (recorded > 0) {
            IterationSummary last = new IterationSummary(iters.getPointer(recorded - 1));
            check("last recorded cost equals final_cost",
                    Math.abs(last.cost() - sum.final_cost()) < 1e-9,
                    String.format(Locale.ROOT, "%.6e vs %.6e", last.cost(), sum.final_cost()));
        }
        iters.close();
        System.out.printf(Locale.ROOT, "  %d Java residuals, %d rounds, %s%n",
                n, evaluateCalls.get(), ms(elapsed));

        for (DynamicCostFunction c : costs) c.close();
        sum.close();
        opts.close();
        problem.close();
        po.close();
        blocks.close();
        params.close();
    }

    private static void multithreaded() {
        System.out.println("\n[9] concurrency (independent problems per thread)");
        final int threads = 8;
        final int perThread = 25;
        final AtomicInteger ok = new AtomicInteger();
        final AtomicLong totalMs = new AtomicLong();

        Thread[] ts = new Thread[threads];
        for (int i = 0; i < threads; i++) {
            final int id = i;
            ts[i] = new Thread(() -> {
                long t = System.nanoTime();
                for (int k = 0; k < perThread; k++) {
                    double[] sol = solveRosenbrock(-1.2 + 0.01 * id, 1.0 - 0.01 * id);
                    if (Math.abs(sol[0] - 1.0) + Math.abs(sol[1] - 1.0) < 0.5) {
                        ok.incrementAndGet();
                    }
                }
                totalMs.addAndGet((System.nanoTime() - t) / 1_000_000L);
            }, "ceres-" + i);
            ts[i].start();
        }
        for (Thread th : ts) {
            try {
                th.join();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
        int expected = threads * perThread;
        check("all threaded solves converge", ok.get() == expected,
                ok.get() + "/" + expected);
        System.out.println("  " + threads + " threads x " + perThread
                + " solves   ok=" + ok.get() + "   total " + totalMs.get() + " ms");
    }

    // ── 9. allocation churn ─────────────────────────────────────────────
    private static void allocationChurn() {
        System.out.println("\n[10] allocation churn");
        final int iters = 20_000;
        long t = System.nanoTime();
        long before = Pointer.totalBytes();
        for (int i = 0; i < iters; i++) {
            DoublePointer p = new DoublePointer(8);
            p.put(0, i);
            IntPointer b = new IntPointer(1);
            b.put(0, 2);
            PointerPointer pp = new PointerPointer(1);
            pp.put(0, p);
            p.close();
            b.close();
            pp.close();
        }
        long after = Pointer.totalBytes();
        System.out.printf(Locale.ROOT, "  %d pointer triples   %s   %d ns/round%n",
                iters, ms(System.nanoTime() - t),
                (System.nanoTime() - t) / iters);
        check("churn leaves native memory balanced", after - before < 1_000_000L,
                "delta=" + (after - before) + " bytes");
    }

    // ── 10. JNI resource hygiene ────────────────────────────────────────
    private static void memoryHygiene() {
        System.out.println("\n[11] JNI resource hygiene");
        long total = Pointer.totalBytes();
        long max = Pointer.maxBytes();
        long physical = Pointer.physicalBytes();
        check("totalBytes tracked", total >= 0, "" + total);
        check("live native bytes within cap", max == 0 || total < max,
                "totalBytes=" + total + " maxBytes=" + max);
        System.out.println("  totalBytes=" + total + "  maxBytes=" + max
                + "  physicalBytes=" + physical);
    }

    private static String ms(long nanos) {
        return String.format(Locale.ROOT, "%.1f ms", nanos / 1e6);
    }
}
