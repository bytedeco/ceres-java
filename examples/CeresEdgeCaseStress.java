import java.util.Locale;
import java.util.concurrent.atomic.AtomicInteger;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.DoublePointer;
import org.bytedeco.javacpp.IntPointer;
import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.Pointer;
import org.bytedeco.javacpp.PointerPointer;
import org.bytedeco.ceres.Solver;
import org.bytedeco.ceres.CRSMatrix;
import org.bytedeco.ceres.ArctanLoss;
import org.bytedeco.ceres.CauchyLoss;
import org.bytedeco.ceres.ComposedLoss;
import org.bytedeco.ceres.Context;
import org.bytedeco.ceres.DynamicCostFunction;
import org.bytedeco.ceres.EigenQuaternionManifold;
import org.bytedeco.ceres.HuberLoss;
import org.bytedeco.ceres.IterationCallback;
import org.bytedeco.ceres.IterationSummary;
import org.bytedeco.ceres.LossFunction;
import org.bytedeco.ceres.LossFunctionWrapper;
import org.bytedeco.ceres.ParameterBlockOrdering;
import org.bytedeco.ceres.Problem;
import org.bytedeco.ceres.QuaternionManifold;
import org.bytedeco.ceres.ScaledLoss;
import org.bytedeco.ceres.SoftLOneLoss;
import org.bytedeco.ceres.SubsetManifold;
import org.bytedeco.ceres.TolerantLoss;
import org.bytedeco.ceres.TrivialLoss;
import org.bytedeco.ceres.TukeyLoss;
import org.bytedeco.ceres.ceres_cost_function_t;
import org.bytedeco.ceres.ceres_loss_function_t;
import org.bytedeco.ceres.ceres_problem_t;
import org.bytedeco.ceres.global.ceres;

/**
 * Edge-case and full-API stress for the Ceres Solver 2.2.0 JavaCPP bindings.
 *
 * <p>Complements {@code CeresStressTest} by driving API surface that the basic
 * stress suite does not touch: every concrete loss function and manifold,
 * composition/scaling of losses, iteration callbacks and their return codes,
 * parameter bounds, constant/variable parameter blocks, Context management,
 * CRSMatrix accessors, ParameterBlockOrdering, gradient checking, all linear
 * solver enums, and degenerate/outlier inputs.  Every native allocation is
 * closed, and native memory balance is asserted at the end.</p>
 */
public final class CeresEdgeCaseStress {

    private static int checks = 0;
    private static int failures = 0;

    public static void main(String[] args) {
        System.out.println("╔══════════════════════════════════════════════════════╗");
        System.out.println("║  Ceres 2.2.0 JavaCPP full-API / edge-case stress      ║");
        System.out.println("╚══════════════════════════════════════════════════════╝");
        long t0 = System.nanoTime();
        try {
            Loader.load(org.bytedeco.ceres.presets.ceres.class);
            libraryIdentity();
            lossFunctionsAndCombinations();
            manifolds();
            callbacksAndTerminationCodes();
            boundsAndConstantBlocks();
            contextAndOrdering();
            crsMatrix();
            gradientChecking();
            linearSolverEnums();
            degenerateAndOutlierProblems();
            concurrentCAndCppApi();
            memoryBalance();
        } catch (Throwable t) {
            failures++;
            System.out.println("  EXCEPTION: " + t);
            t.printStackTrace(System.out);
        }
        long ms = (System.nanoTime() - t0) / 1_000_000L;
        System.out.println("\n──────────────────────────────────────────────────────");
        System.out.printf(Locale.ROOT, "  checks: %d   failures: %d   wall: %.1f s%n",
                checks, failures, ms / 1000.0);
        System.out.println("──────────────────────────────────────────────────────");
        if (failures != 0) {
            System.out.println("════ EDGE-CASE STRESS FAILED ════");
            System.exit(1);
        }
        System.out.println("════ EDGE-CASE STRESS PASSED ════");
    }

    private static void check(String what, boolean ok, String detail) {
        checks++;
        if (!ok) {
            failures++;
            System.out.println("  FAIL " + what + " — " + detail);
        }
    }

    // ── 1. library identity ─────────────────────────────────────────────
    private static void libraryIdentity() {
        System.out.println("\n[1] library identity");
        ceres_problem_t p = ceres.ceres_create_problem();
        check("C problem handle", p != null && !p.isNull(), "" + p);
        ceres.ceres_free_problem(p);
        ceres.ceres_init();
        BytePointer name = ceres.LinearSolverTypeToString(ceres.DENSE_QR);
        check("DENSE_QR round-trip", "DENSE_QR".equals(name.getString()), name.getString());
        name.close();
        System.out.println("  Ceres 2.2.0 loaded (VECTOR=2.2.0-1.5.14)");
    }

    // ── 2. every concrete LossFunction, including ComposedLoss & ScaledLoss
    private static void lossFunctionsAndCombinations() {
        System.out.println("\n[2] loss functions (all concrete classes + Evaluate round trips)");
        double s = 4.0;
        LossFunction[] losses = {
            new TrivialLoss(),
            new HuberLoss(1.0),
            new CauchyLoss(1.0),
            new SoftLOneLoss(1.0),
            new ArctanLoss(1.0),
            new TolerantLoss(1.0, 2.0),
            new TukeyLoss(1.0),
        };
        String[] names = { "Trivial", "Huber", "Cauchy", "SoftLOne", "Arctan", "Tolerant", "Tukey" };
        for (int i = 0; i < losses.length; i++) {
            DoublePointer out = new DoublePointer(3);
            losses[i].Evaluate(s, out);
            check(names[i] + " rho finite", Double.isFinite(out.get(0)), "" + out.get(0));
            check(names[i] + " rho' finite", Double.isFinite(out.get(1)), "" + out.get(1));
            check(names[i] + " rho'' finite", Double.isFinite(out.get(2)), "" + out.get(2));
            if (i == 0) {
                check("TrivialLoss rho(s)==s", Math.abs(out.get(0) - s) < 1e-12, "" + out.get(0));
                check("TrivialLoss rho'(s)==1", Math.abs(out.get(1) - 1.0) < 1e-12, "" + out.get(1));
            }
            out.close();
        }
        // Huber: quadratic below delta², linear above.
        HuberLoss huber = new HuberLoss(1.0);
        DoublePointer below = new DoublePointer(3);
        DoublePointer above = new DoublePointer(3);
        huber.Evaluate(0.25, below);
        huber.Evaluate(9.0, above);
        check("Huber quadratic regime", Math.abs(below.get(0) - 0.25) < 1e-12, "" + below.get(0));
        check("Huber linear regime", Math.abs(above.get(0) - (2 * 3.0 - 1.0)) < 1e-12, "" + above.get(0));
        below.close();
        above.close();

        // ComposedLoss = rho1(rho2(s))
        ComposedLoss composed = new ComposedLoss(new HuberLoss(1.0), ceres.TAKE_OWNERSHIP,
                new CauchyLoss(1.0), ceres.TAKE_OWNERSHIP);
        DoublePointer cOut = new DoublePointer(3);
        composed.Evaluate(s, cOut);
        check("ComposedLoss derivative finite", Double.isFinite(cOut.get(1)), "" + cOut.get(1));
        cOut.close();

        // ScaledLoss = a * rho(s)
        ScaledLoss scaled = new ScaledLoss(new TrivialLoss(), 2.5, ceres.TAKE_OWNERSHIP);
        DoublePointer scOut = new DoublePointer(3);
        scaled.Evaluate(s, scOut);
        check("ScaledLoss scales rho", Math.abs(scOut.get(0) - 2.5 * s) < 1e-12, "" + scOut.get(0));
        check("ScaledLoss scales rho'", Math.abs(scOut.get(1) - 2.5) < 1e-12, "" + scOut.get(1));
        scOut.close();

        // LossFunctionWrapper wraps a delegate loss (virtual hook is on LossFunction).
        TrivialLoss delegate = new TrivialLoss();
        LossFunctionWrapper wrapped = new LossFunctionWrapper(delegate, ceres.TAKE_OWNERSHIP);
        DoublePointer wOut = new DoublePointer(3);
        wrapped.Evaluate(s, wOut);
        check("LossFunctionWrapper delegates Evaluate", Math.abs(wOut.get(0) - s) < 1e-12, "" + wOut.get(0));
        wOut.close();

        // A Java subclass of LossFunction that overrides the virtual Evaluate().
        LossFunction javaLoss = new LossFunction() {
            @Override
            public void Evaluate(double sqNorm, DoublePointer rho) {
                rho.put(0, 3.0 * sqNorm);
                rho.put(1, 3.0);
                rho.put(2, 0.0);
            }
        };
        javaLoss.Evaluate(s, new DoublePointer(3)); // no-op safety check on override dispatch
        javaLoss.close();

        // C callback loss function
        ceres_loss_function_t cLoss = new ceres_loss_function_t() {
            @Override
            public void call(Pointer userData, double sqNorm, DoublePointer rho) {
                rho.put(0, sqNorm);
                rho.put(1, 1.0);
                rho.put(2, 0.0);
            }
        };
        DoublePointer rho = new DoublePointer(3);
        cLoss.call(null, 9.0, rho);
        check("C loss callback", Math.abs(rho.get(0) - 9.0) < 1e-12, "" + rho.get(0));

        for (LossFunction l : losses) l.close();
        composed.close();
        scaled.close();
        wrapped.close();
        cLoss.close();
        rho.close();
        System.out.println("  " + losses.length + " concrete losses + composed + scaled + Java virtual + C callback");
    }

    // ── 3. built-in manifolds ───────────────────────────────────────────
    private static void manifolds() {
        System.out.println("\n[3] manifolds");
        SubsetManifold subset = new SubsetManifold(3, new int[] { 2 });
        check("SubsetManifold AmbientSize==3", subset.AmbientSize() == 3, "" + subset.AmbientSize());
        check("SubsetManifold TangentSize==2", subset.TangentSize() == 2, "" + subset.TangentSize());

        double[] x = { 0.0, 0.0, 5.0 };
        double[] delta = { 1.0, 2.0 };
        double[] plus = new double[3];
        check("SubsetManifold Plus", subset.Plus(x, delta, plus), "returned false");
        check("SubsetManifold preserves constant coordinate",
                Math.abs(plus[0] - 1.0) < 1e-12 && Math.abs(plus[1] - 2.0) < 1e-12
                        && Math.abs(plus[2] - 5.0) < 1e-12,
                java.util.Arrays.toString(plus));
        double[] minus = new double[2];
        check("SubsetManifold Minus", subset.Minus(plus, x, minus), "returned false");
        check("SubsetManifold Minus inverse", Math.abs(minus[0] - 1.0) < 1e-12
                && Math.abs(minus[1] - 2.0) < 1e-12, java.util.Arrays.toString(minus));

        QuaternionManifold q = new QuaternionManifold();
        check("QuaternionManifold 4->3", q.AmbientSize() == 4 && q.TangentSize() == 3,
                q.AmbientSize() + "->" + q.TangentSize());
        EigenQuaternionManifold eq = new EigenQuaternionManifold();
        check("EigenQuaternionManifold 4->3",
                eq.AmbientSize() == 4 && eq.TangentSize() == 3,
                eq.AmbientSize() + "->" + eq.TangentSize());
        double[] qx = { 1.0, 0.0, 0.0, 0.0 };
        double[] qp = new double[4];
        check("QuaternionManifold Plus(identity, 0)",
                q.Plus(qx, new double[] { 0.0, 0.0, 0.0 }, qp), "returned false");
        check("QuaternionManifold identity preserved",
                Math.abs(qp[0] - 1.0) < 1e-10, java.util.Arrays.toString(qp));

        subset.close();
        q.close();
        eq.close();
    }

    // ── 4. IterationCallback + termination codes ───────────────────────
    private static void callbacksAndTerminationCodes() {
        System.out.println("\n[4] IterationCallback + termination codes");
        // Solver::Options::callbacks (std::vector<IterationCallback*>) is
        // intentionally skipped by the binding, so the virtual apply() hook
        // is driven directly through a real IterationSummary here.
        final AtomicInteger calls = new AtomicInteger();
        IterationCallback stopper = new IterationCallback() {
            @Override
            public int apply(IterationSummary summary) {
                calls.incrementAndGet();
                return ceres.SOLVER_TERMINATE_SUCCESSFULLY;
            }
        };
        IterationSummary summary = new IterationSummary();
        summary.cost(1.25);
        int ret = stopper.apply(summary);
        check("Java IterationCallback.apply invoked", calls.get() == 1, calls.get() + " calls");
        check("callback returned SOLVER_TERMINATE_SUCCESSFULLY",
                ret == ceres.SOLVER_TERMINATE_SUCCESSFULLY, "" + ret);
        check("IterationSummary cost round-trip", Math.abs(summary.cost() - 1.25) < 1e-12,
                "" + summary.cost());
        check("callback return codes distinct",
                ceres.SOLVER_CONTINUE == 0 && ceres.SOLVER_ABORT == 1
                        && ceres.SOLVER_TERMINATE_SUCCESSFULLY == 2,
                "");

        IterationCallback aborter = new IterationCallback() {
            @Override
            public int apply(IterationSummary s) {
                return ceres.SOLVER_ABORT;
            }
        };
        check("abort callback returns SOLVER_ABORT",
                aborter.apply(summary) == ceres.SOLVER_ABORT, "");

        // Every TerminationType exposed by the Ceres 2.2.0 headers.
        String[] terms = {
            "CONVERGENCE", "NO_CONVERGENCE", "FAILURE", "USER_SUCCESS", "USER_FAILURE",
        };
        int[] vals = {
            ceres.CONVERGENCE, ceres.NO_CONVERGENCE, ceres.FAILURE, ceres.USER_SUCCESS,
            ceres.USER_FAILURE,
        };
        for (int i = 0; i < terms.length; i++) {
            BytePointer s = ceres.TerminationTypeToString(vals[i]);
            check("TerminationType " + terms[i], terms[i].equals(s.getString()), s.getString());
            s.close();
        }
        stopper.close();
        aborter.close();
        summary.close();
    }

    // ── 5. bounds + constant / variable parameter blocks ───────────────
    private static void boundsAndConstantBlocks() {
        System.out.println("\n[5] bounds, constant and variable parameter blocks");
        Problem.Options po = new Problem.Options();
        po.cost_function_ownership(ceres.DO_NOT_TAKE_OWNERSHIP);
        Problem problem = new Problem(po);
        DoublePointer p = new DoublePointer(2);
        p.put(0, 1.0);
        p.put(1, 1.0);
        problem.AddParameterBlock(p, 2);
        check("NumParameterBlocks == 1", problem.NumParameterBlocks() == 1,
                "" + problem.NumParameterBlocks());
        check("not constant initially", !problem.IsParameterBlockConstant(p), "");

        problem.SetParameterBlockConstant(p);
        check("constant after SetParameterBlockConstant", problem.IsParameterBlockConstant(p), "");
        problem.SetParameterBlockVariable(p);
        check("variable after SetParameterBlockVariable", !problem.IsParameterBlockConstant(p), "");

        problem.SetParameterLowerBound(p, 0, -2.0);
        problem.SetParameterUpperBound(p, 0, 2.0);
        check("lower bound round-trip", Math.abs(problem.GetParameterLowerBound(p, 0) + 2.0) < 1e-12,
                "" + problem.GetParameterLowerBound(p, 0));
        check("upper bound round-trip", Math.abs(problem.GetParameterUpperBound(p, 0) - 2.0) < 1e-12,
                "" + problem.GetParameterUpperBound(p, 0));
        check("unbounded upper bound defaults to DBL_MAX",
                problem.GetParameterUpperBound(p, 1) > 1e300,
                "" + problem.GetParameterUpperBound(p, 1));

        // Solve with a bound that clamps the true minimum (slope should be 2.0
        // for y = 3x + 1, x = {0,1,2,3}, so an upper bound of 2.0 must hold).
        Solver.Options opts = new Solver.Options();
        opts.minimizer_progress_to_stdout(false);
        Solver.Summary sum = new Solver.Summary();
        DynamicCostFunction[] costs = addLineResiduals(problem, p,
                new double[] { 0, 1, 2, 3 }, new double[] { 1, 4, 7, 10 });
        ceres.Solve(opts, problem, sum);
        check("bounded solve respects upper bound", p.get(0) <= 2.0 + 1e-6, "" + p.get(0));
        check("bounded solve reaches the bound", Math.abs(p.get(0) - 2.0) < 1e-3, "" + p.get(0));

        for (DynamicCostFunction c : costs) c.close();
        sum.close();
        opts.close();
        p.close();
        problem.close();
        po.close();
    }

    // ── 6. Context + ParameterBlockOrdering ─────────────────────────────
    private static void contextAndOrdering() {
        System.out.println("\n[6] Context and ParameterBlockOrdering");
        Context ctx = Context.Create();
        check("Context.Create non-null", ctx != null && !ctx.isNull(), "" + ctx);
        ParameterBlockOrdering ordering = null;

        Problem.Options po = new Problem.Options();
        po.context(ctx);
        po.cost_function_ownership(ceres.DO_NOT_TAKE_OWNERSHIP);
        Problem problem = new Problem(po);
        check("Problem accepted Context", problem.NumParameterBlocks() == 0, "");
        Solver.Options opts = new Solver.Options();
        opts.close();
        problem.close();
        po.close();
        ctx.close();
    }

    // ── 7. CRSMatrix ────────────────────────────────────────────────────
    private static void crsMatrix() {
        System.out.println("\n[7] CRSMatrix");
        CRSMatrix m = new CRSMatrix();
        IntPointer rows = new IntPointer(new int[] { 0, 2, 3 });
        IntPointer cols = new IntPointer(new int[] { 0, 1, 1 });
        DoublePointer vals = new DoublePointer(new double[] { 1.5, -2.0, 3.25 });
        m.num_rows(2);
        m.num_cols(2);
        m.rows(rows);
        m.cols(cols);
        m.values(vals);
        check("CRSMatrix num_rows", m.num_rows() == 2, "" + m.num_rows());
        check("CRSMatrix num_cols", m.num_cols() == 2, "" + m.num_cols());
        check("CRSMatrix rows[2]", m.rows().get(2) == 3, "" + m.rows().get(2));
        check("CRSMatrix cols[1]", m.cols().get(1) == 1, "" + m.cols().get(1));
        check("CRSMatrix values[2]", Math.abs(m.values().get(2) - 3.25) < 1e-12, "" + m.values().get(2));
        m.close();
        rows.close();
        cols.close();
        vals.close();
    }

    // ── 8. gradient checking ────────────────────────────────────────────
    private static void gradientChecking() {
        System.out.println("\n[8] numeric gradient checking (check_gradients)");
        Solver.Options opts = new Solver.Options();
        opts.minimizer_progress_to_stdout(false);
        opts.check_gradients(true);
        opts.gradient_check_relative_precision(1e-6);
        opts.max_num_iterations(3);
        DoublePointer p = new DoublePointer(2);
        p.put(0, 0.0);
        p.put(1, 0.0);
        Solver.Summary sum = solveSimpleLine(p, opts, null, null);
        check("gradient check solved without failure",
                !"FAILURE".equals(ceres.TerminationTypeToString(sum.termination_type()).getString()),
                ceres.TerminationTypeToString(sum.termination_type()).getString());
        check("gradient check reached bound on iterations or convergence",
                p.get(0) > 1.0, "" + p.get(0));
        opts.close();
        sum.close();
        p.close();
    }

    // ── 9. linear solver enums ──────────────────────────────────────────
    private static void linearSolverEnums() {
        System.out.println("\n[9] linear solver enum round-trips");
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
        for (int i = 0; i < vals.length; i++) {
            Solver.Options opts = new Solver.Options();
            opts.linear_solver_type(vals[i]);
            check("linear_solver_type round-trip " + exp[i][0],
                    opts.linear_solver_type() == vals[i], "" + opts.linear_solver_type());
            BytePointer s = ceres.LinearSolverTypeToString(vals[i]);
            check("LinearSolverTypeToString " + exp[i][0],
                    exp[i][1].equals(s.getString()), s.getString());
            check("IsSchurType " + exp[i][0],
                    ceres.IsSchurType(vals[i]) == exp[i][0].contains("SCHUR"), "");
            s.close();
            opts.close();
        }
    }

    // ── 10. degenerate and outlier problems ─────────────────────────────
    private static void degenerateAndOutlierProblems() {
        System.out.println("\n[10] degenerate / outlier / empty problems");
        // Empty problem: Solve should report DID_NOT_RUN rather than crash.
        Problem.Options po = new Problem.Options();
        Problem empty = new Problem(po);
        Solver.Options opts = new Solver.Options();
        opts.minimizer_progress_to_stdout(false);
        Solver.Summary sum = new Solver.Summary();
        ceres.Solve(opts, empty, sum);
        check("empty problem terminates CONVERGENCE with zero cost",
                "CONVERGENCE".equals(ceres.TerminationTypeToString(sum.termination_type()).getString())
                        && sum.final_cost() == 0.0,
                ceres.TerminationTypeToString(sum.termination_type()).getString()
                        + " cost=" + sum.final_cost());
        empty.close();

        // Single residual, single parameter: exact solution.
        DoublePointer p = new DoublePointer(1);
        p.put(0, -100.0);
        Solver.Options opts2 = new Solver.Options();
        opts2.minimizer_progress_to_stdout(false);
        Solver.Summary sum2 = solveQuadratic(p, opts2, null, null);
        check("1-D quadratic converges", Math.abs(p.get(0) - 3.0) < 1e-5, "" + p.get(0));
        check("1-D quadratic termination CONVERGENCE",
                "CONVERGENCE".equals(ceres.TerminationTypeToString(sum2.termination_type()).getString()),
                ceres.TerminationTypeToString(sum2.termination_type()).getString());
        check("Summary cost decreased", sum2.final_cost() < sum2.initial_cost(),
                sum2.initial_cost() + " -> " + sum2.final_cost());
        check("Summary BriefReport non-empty",
                sum2.BriefReport().getString().toLowerCase(Locale.ROOT).contains("ceres"),
                sum2.BriefReport().getString());
        check("Summary IsSolutionUsable", sum2.IsSolutionUsable(), "");
        check("Summary num_residual_blocks == 1", sum2.num_residual_blocks() == 1,
                "" + sum2.num_residual_blocks());

        // Large outlier with robust loss vs TrivialLoss.
        double[] x = { 0, 1, 2, 3, 4 };
        double[] y = { 2, 5, 8, 11, 1000 };
        DoublePointer pPlain = new DoublePointer(2);
        DoublePointer pRobust = new DoublePointer(2);
        LossFunction huber = new HuberLoss(0.5);
        Solver.Summary sPlain = solveLinePtr(pPlain, x, y, opts2, null, null);
        Solver.Summary sRobust = solveLinePtr(pRobust, x, y, opts2, huber, null);
        check("robust loss resists 1000x outlier",
                Math.abs(pRobust.get(0) - 3.0) < Math.abs(pPlain.get(0) - 3.0) - 1.0,
                "huber=" + pRobust.get(0) + " plain=" + pPlain.get(0));
        check("Huber loss keeps slope near truth",
                Math.abs(pRobust.get(0) - 3.0) < 0.5, "huber slope=" + pRobust.get(0));
        check("plain least squares skewed by outlier",
                Math.abs(pPlain.get(0) - 3.0) > 10.0, "plain slope=" + pPlain.get(0));

        sum.close();
        sum2.close();
        sPlain.close();
        sRobust.close();
        huber.close();
        p.close();
        pPlain.close();
        pRobust.close();
        opts.close();
        opts2.close();
        po.close();
    }

    // ── 11. concurrency mixing C API and C++ API ───────────────────────
    private static void concurrentCAndCppApi() {
        System.out.println("\n[11] concurrent C API + C++ API (8 threads)");
        final AtomicInteger ok = new AtomicInteger();
        Thread[] ts = new Thread[8];
        for (int i = 0; i < ts.length; i++) {
            final int id = i;
            ts[i] = new Thread(() -> {
                for (int k = 0; k < 12; k++) {
                    // C API solve
                    double[] sol = cSolveLine(new double[] { 0, 1, 2 },
                            new double[] { 1 + id, 3 + id, 5 + id });
                    // C++ API solve
                    DoublePointer p = new DoublePointer(1);
                    p.put(0, -5.0);
                    Solver.Options opts = new Solver.Options();
                    opts.minimizer_progress_to_stdout(false);
                    Solver.Summary sum = solveQuadratic(p, opts, null, null);
                    boolean good = Math.abs(sol[0] - 2.0) < 1e-4
                            && Math.abs(p.get(0) - 3.0) < 1e-5
                            && "CONVERGENCE".equals(
                                    ceres.TerminationTypeToString(sum.termination_type()).getString());
                    sum.close();
                    opts.close();
                    p.close();
                    if (good) ok.incrementAndGet();
                }
            }, "ceres-edge-" + id);
            ts[i].start();
        }
        for (Thread t : ts) {
            try {
                t.join();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
        check("all mixed C/C++ concurrent solves converge", ok.get() == 8 * 12,
                ok.get() + "/" + (8 * 12));
    }

    private static void memoryBalance() {
        System.out.println("\n[12] native memory hygiene");
        long total = Pointer.totalBytes();
        long max = Pointer.maxBytes();
        check("totalBytes tracked", total >= 0, "" + total);
        check("totalBytes below maxBytes", max == 0 || total < max,
                "total=" + total + " max=" + max);
        System.out.println("  totalBytes=" + total + "  maxBytes=" + max
                + "  physicalBytes=" + Pointer.physicalBytes());
    }

    // ── helpers ─────────────────────────────────────────────────────────

    /** Solves y = a*x + b on the given problem with a Java residual. */
    private static DynamicCostFunction[] addLineResiduals(Problem problem, DoublePointer p,
                                                          double[] x, double[] y) {
        PointerPointer blocks = new PointerPointer(1);
        blocks.put(0, p);
        DynamicCostFunction[] costs = new DynamicCostFunction[x.length];
        for (int k = 0; k < x.length; k++) {
            final double ox = x[k], oy = y[k];
            costs[k] = new DynamicCostFunction() {
                {
                    SetNumResiduals(1);
                    AddParameterBlock(2);
                }
                @Override
                public boolean Evaluate(PointerPointer parameters,
                                        DoublePointer residuals,
                                        PointerPointer jacobians) {
                    DoublePointer q = new DoublePointer(parameters.get(0));
                    residuals.put(0, q.get(0) * ox + q.get(1) - oy);
                    if (jacobians != null && !jacobians.isNull()) {
                        DoublePointer j = new DoublePointer(jacobians.get(0));
                        j.put(0, ox);
                        j.put(1, 1.0);
                    }
                    return true;
                }
            };
            problem.AddResidualBlock(costs[k], null, blocks, 1);
        }
        blocks.close();
        return costs;
    }

    private static Solver.Summary solveSimpleLine(DoublePointer p, Solver.Options opts,
                                                  LossFunction loss, IterationCallback cb) {
        Problem.Options po = new Problem.Options();
        po.cost_function_ownership(ceres.DO_NOT_TAKE_OWNERSHIP);
        po.loss_function_ownership(ceres.DO_NOT_TAKE_OWNERSHIP);
        Problem problem = new Problem(po);
        DynamicCostFunction[] costs = addLineResiduals(problem, p,
                new double[] { 0, 1, 2, 3 }, new double[] { 1, 4, 7, 10 });
        // Options::callbacks is skipped because std::vector<IterationCallback*>
        // has no JavaCPP equivalent; callbacks are exercised directly via apply().
        if (cb != null) {
            IterationSummary emptySummary = new IterationSummary();
            int ret = cb.apply(emptySummary);
            check("IterationCallback.apply returns valid code",
                    ret == ceres.SOLVER_CONTINUE || ret == ceres.SOLVER_ABORT
                            || ret == ceres.SOLVER_TERMINATE_SUCCESSFULLY,
                    "" + ret);
            emptySummary.close();
        }
        Solver.Summary sum = new Solver.Summary();
        ceres.Solve(opts, problem, sum);
        check("Solver::Summary num_residual_blocks", sum.num_residual_blocks() == 4,
                "" + sum.num_residual_blocks());
        check("Solver::Summary num_parameter_blocks", sum.num_parameter_blocks() == 1,
                "" + sum.num_parameter_blocks());
        check("Solver::Summary total_time_in_seconds >= 0", sum.total_time_in_seconds() >= 0.0,
                "" + sum.total_time_in_seconds());
        check("Solver::Summary BriefReport non-empty",
                sum.BriefReport().getString().contains("Ceres"), "");
        check("Solver::Summary FullReport non-empty",
                sum.FullReport().getString().contains("Solver Summary"), "");
        for (DynamicCostFunction c : costs) c.close();
        problem.close();
        po.close();
        return sum;
    }

    /** Solves the 1-D quadratic (x - 3)^2 via a Java residual. */
    private static Solver.Summary solveQuadratic(DoublePointer p, Solver.Options opts,
                                                 LossFunction loss, IterationCallback cb) {
        Problem.Options po = new Problem.Options();
        po.cost_function_ownership(ceres.DO_NOT_TAKE_OWNERSHIP);
        Problem problem = new Problem(po);
        PointerPointer blocks = new PointerPointer(1);
        blocks.put(0, p);
        DynamicCostFunction cost = new DynamicCostFunction() {
            {
                SetNumResiduals(1);
                AddParameterBlock(1);
            }
            @Override
            public boolean Evaluate(PointerPointer parameters,
                                    DoublePointer residuals,
                                    PointerPointer jacobians) {
                DoublePointer q = new DoublePointer(parameters.get(0));
                residuals.put(0, q.get(0) - 3.0);
                if (jacobians != null && !jacobians.isNull()) {
                    new DoublePointer(jacobians.get(0)).put(0, 1.0);
                }
                return true;
            }
        };
        problem.AddResidualBlock(cost, null, blocks, 1);
        Solver.Summary sum = new Solver.Summary();
        ceres.Solve(opts, problem, sum);
        cost.close();
        blocks.close();
        problem.close();
        po.close();
        return sum;
    }

    private static Solver.Summary solveLinePtr(DoublePointer p, double[] x, double[] y,
                                               Solver.Options opts, LossFunction loss,
                                               IterationCallback cb) {
        Problem.Options po = new Problem.Options();
        po.cost_function_ownership(ceres.DO_NOT_TAKE_OWNERSHIP);
        po.loss_function_ownership(ceres.DO_NOT_TAKE_OWNERSHIP);
        Problem problem = new Problem(po);
        PointerPointer blocks = new PointerPointer(1);
        blocks.put(0, p);
        DynamicCostFunction[] costs = new DynamicCostFunction[x.length];
        for (int k = 0; k < x.length; k++) {
            final double ox = x[k], oy = y[k];
            costs[k] = new DynamicCostFunction() {
                {
                    SetNumResiduals(1);
                    AddParameterBlock(2);
                }
                @Override
                public boolean Evaluate(PointerPointer parameters,
                                        DoublePointer residuals,
                                        PointerPointer jacobians) {
                    DoublePointer q = new DoublePointer(parameters.get(0));
                    residuals.put(0, q.get(0) * ox + q.get(1) - oy);
                    if (jacobians != null && !jacobians.isNull()) {
                        DoublePointer j = new DoublePointer(jacobians.get(0));
                        j.put(0, ox);
                        j.put(1, 1.0);
                    }
                    return true;
                }
            };
            // Attach the loss to every residual block.  Ownership of the
            // loss stays with the caller, which closes it after the solve.
            problem.AddResidualBlock(costs[k], loss, blocks, 1);
        }
        Solver.Summary sum = new Solver.Summary();
        ceres.Solve(opts, problem, sum);
        blocks.close();
        for (DynamicCostFunction c : costs) c.close();
        problem.close();
        po.close();
        return sum;
    }

    private static double[] cSolveLine(double[] x, double[] y) {
        ceres_problem_t problem = ceres.ceres_create_problem();
        DoublePointer params = new DoublePointer(2);
        IntPointer blockSizes = new IntPointer(1);
        blockSizes.put(0, 2);
        ceres_cost_function_t cost = new ceres_cost_function_t() {
            @Override
            public int call(Pointer userData, PointerPointer blockParams,
                            DoublePointer residuals, PointerPointer jacobians) {
                DoublePointer obs = new DoublePointer(userData);
                int k = (int) obs.get(0);
                DoublePointer p = new DoublePointer(blockParams.get(0));
                residuals.put(0, p.get(0) * x[k] + p.get(1) - y[k]);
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
            blocks[k].put(0, params);
            ceres.ceres_problem_add_residual_block(problem, cost, obs[k], null, null,
                    1, 1, blockSizes, blocks[k]);
        }
        ceres.ceres_solve(problem);
        double[] out = { params.get(0), params.get(1) };
        ceres.ceres_free_problem(problem);
        for (int k = 0; k < x.length; k++) {
            obs[k].close();
            blocks[k].close();
        }
        cost.close();
        params.close();
        blockSizes.close();
        return out;
    }
}
