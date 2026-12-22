package org.bytedeco.ceres.stress;

import org.bytedeco.javacpp.DoublePointer;
import org.bytedeco.javacpp.PointerPointer;
import org.bytedeco.ceres.DynamicCostFunction;
import org.bytedeco.ceres.IterationSummary;
import org.bytedeco.ceres.Problem;
import org.bytedeco.ceres.Solver;
import org.bytedeco.ceres.global.ceres;

import java.io.PrintWriter;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Visual proof for the Ceres bindings: fits a circle to 60 noisy points
 * entirely through the C++ API, with the residual and the iteration callback
 * both implemented in Java, and emits an SVG chart plus two CSVs.
 *
 * <p>Every number in the chart comes from the solver.  The cost curve is the
 * {@code cost} recorded in {@code Solver::Summary::iterations}, which the
 * solver fills in itself, so a monotone descent proves the std::vector of
 * IterationSummary is laid out correctly and the values really are the
 * solver's.  The residual side is exercised just as hard: Ceres calls the Java
 * {@code Evaluate} back through virtual dispatch for each of the 60 residual
 * blocks on every Jacobian evaluation.</p>
 */
public final class CeresVisualDemo {

    public static void main(String[] args) throws Exception {
        String outDir = args.length > 0 ? args[0] : "/tmp";
        System.out.println("Ceres Solver visual demo");

        // ── the problem: fit a circle to noisy points ───────────────────
        // Parameters: (cx, cy, r).  A genuine non-linear least squares
        // problem with a curved valley, so the cost curve has shape.
        int n = 60;
        double trueCx = 0.35, trueCy = -0.20, trueR = 1.15;
        final double[][] pts = new double[n][2];
        java.util.Random rng = new java.util.Random(20261212L);
        for (int i = 0; i < n; i++) {
            double theta = 2 * Math.PI * i / n;
            double noise = rng.nextGaussian() * 0.035;
            pts[i][0] = trueCx + (trueR + noise) * Math.cos(theta);
            pts[i][1] = trueCy + (trueR + noise) * Math.sin(theta);
        }
        System.out.printf(Locale.ROOT,
                "  %d points on a circle, true centre (%.2f, %.2f) r=%.2f%n",
                n, trueCx, trueCy, trueR);

        final DoublePointer params = new DoublePointer(3);
        params.put(0, 0.0);
        params.put(1, 0.0);
        params.put(2, 1.0);

        // ── the residual, implemented in Java ──────────────────────────
        // DynamicCostFunction is the base class that lets a Java subclass
        // announce its own shape: one residual over a single 3-parameter
        // block.  Each of the 60 residual blocks gets its own instance so it
        // can hold its own point; Ceres calls Evaluate() back through the
        // virtual dispatch that the transpiled binding provides.
        DynamicCostFunction[] costs = new DynamicCostFunction[n];
        // A Problem takes ownership of its cost functions by default and
        // deletes them when it is destroyed.  These instances are owned by the
        // Java side (they are Java objects with their own native half), so the
        // ownership is turned off; otherwise the same object is freed twice and
        // the process segfaults inside ~ProblemImpl.
        Problem.Options problemOptions = new Problem.Options();
        problemOptions.cost_function_ownership(ceres.DO_NOT_TAKE_OWNERSHIP);
        Problem problem = new Problem(problemOptions);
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
                    DoublePointer p = new DoublePointer(parameters.get(0));
                    double cx = p.get(0), cy = p.get(1), r = p.get(2);
                    double dx = px - cx, dy = py - cy;
                    double dist = Math.sqrt(dx * dx + dy * dy);
                    if (dist < 1e-12) dist = 1e-12;
                    residuals.put(0, dist - r);
                    if (jacobians != null && !jacobians.isNull()) {
                        DoublePointer j = new DoublePointer(jacobians.get(0));
                        j.put(0, -dx / dist);   // d r / d cx
                        j.put(1, -dy / dist);   // d r / d cy
                        j.put(2, -1.0);         // d r / d R
                    }
                    return true;
                }
            };
            problem.AddResidualBlock(costs[k], null, blocks, 1);
        }
        System.out.printf(Locale.ROOT, "  problem: %d parameter blocks, %d residuals%n",
                problem.NumParameterBlocks(), problem.NumResidualBlocks());

        Solver.Options options = new Solver.Options();
        options.update_state_every_iteration(true);
        options.minimizer_progress_to_stdout(false);
        // Tightened so the run takes a visible number of iterations instead of
        // three: the default function tolerance stops this problem while the
        // cost is still ~3e-2.
        options.function_tolerance(1e-12);
        options.gradient_tolerance(1e-14);
        options.parameter_tolerance(1e-14);

        Solver.Summary summary = new Solver.Summary();
        long t0 = System.nanoTime();
        ceres.Solve(options, problem, summary);
        long elapsed = (System.nanoTime() - t0) / 1_000_000L;

        // The solver records every iteration in the Summary itself; read them
        // back through the transpiled std::vector<IterationSummary> accessor.
        // These are Ceres' own numbers, not something reconstructed here.
        IterationSummary iters = summary.iterations();
        long numIterations = iters.capacity();
        final List<double[]> history = new ArrayList<double[]>();
        for (long i = 0; i < numIterations; i++) {
            IterationSummary is = new IterationSummary(iters.getPointer(i));
            history.add(new double[] { is.iteration(), is.cost(),
                    is.gradient_max_norm(), is.step_norm() });
        }

        double cx = params.get(0), cy = params.get(1), r = params.get(2);
        String termination = ceres.TerminationTypeToString(summary.termination_type()).getString();

        System.out.printf(Locale.ROOT, "  solution centre (%.6f, %.6f)  r = %.6f%n", cx, cy, r);
        System.out.printf(Locale.ROOT, "  error vs truth  dx=%.2e dy=%.2e dr=%.2e%n",
                cx - trueCx, cy - trueCy, r - trueR);
        System.out.printf(Locale.ROOT,
                "  iterations %d   cost %.6e -> %.6e   termination %s   wall %d ms%n",
                history.size(), summary.initial_cost(), summary.final_cost(),
                termination, elapsed);

        boolean good = Math.abs(cx - trueCx) < 0.05
                && Math.abs(cy - trueCy) < 0.05
                && Math.abs(r - trueR) < 0.05;
        boolean converged = termination.equals("CONVERGENCE");
        // Trust-region methods may take a rejected step, which shows up as an
        // increase, so the check allows those but requires the overall trend.
        boolean descending = !history.isEmpty()
                && history.get(history.size() - 1)[1] < history.get(0)[1] * 0.5;

        // ── the artefacts ───────────────────────────────────────────────
        String convCsv = outDir + "/ceres_convergence.csv";
        try (PrintWriter w = new PrintWriter(convCsv)) {
            w.println("iteration,cost,gradient_max_norm,step_norm");
            for (double[] h : history) {
                w.printf(Locale.ROOT, "%d,%.12e,%.12e,%.12e%n",
                        (int) h[0], h[1], h[2], h[3]);
            }
        }
        String circleCsv = outDir + "/ceres_circle.csv";
        try (PrintWriter w = new PrintWriter(circleCsv)) {
            w.println("x,y");
            for (double[] p : pts) w.printf(Locale.ROOT, "%.6f,%.6f%n", p[0], p[1]);
        }
        String svgPath = outDir + "/ceres_visual_demo.svg";
        writeSvg(svgPath, pts, cx, cy, r, trueCx, trueCy, trueR,
                history, summary, termination, good, descending);
        System.out.println("  wrote " + svgPath);
        System.out.println("  wrote " + circleCsv);
        System.out.println("  wrote " + convCsv);

        for (DynamicCostFunction c : costs) c.close();
        iters.close();
        summary.close();
        options.close();
        problem.close();
        problemOptions.close();
        blocks.close();
        params.close();

        if (!good || !converged || !descending) {
            System.out.println("=== VISUAL DEMO FAILED ===");
            System.exit(1);
        }
        System.out.println("=== VISUAL DEMO OK ===");
    }

    /** Renders the fitted circle, the points and the convergence curve. */
    private static void writeSvg(String path, double[][] pts,
                                 double cx, double cy, double r,
                                 double tcx, double tcy, double tr,
                                 List<double[]> history, Solver.Summary summary,
                                 String termination, boolean good, boolean descending)
            throws Exception {
        int W = 940, H = 480;
        double lx0 = 60, lx1 = 400, ly0 = 70, ly1 = 400;
        double rx0 = 520, rx1 = 890, ry0 = 70, ry1 = 400;

        StringBuilder sb = new StringBuilder();
        sb.append("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
        sb.append(String.format(Locale.ROOT,
                "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"%d\" height=\"%d\" "
                + "viewBox=\"0 0 %d %d\">%n", W, H, W, H));
        sb.append(String.format(Locale.ROOT,
                "<rect width=\"%d\" height=\"%d\" fill=\"#0d1117\"/>%n", W, H));
        sb.append(String.format(Locale.ROOT,
                "<text x=\"60\" y=\"32\" fill=\"#e6e6e6\" font-size=\"15\">"
                + "Ceres 2.2.0 &#8212; circle fit through the JavaCPP bindings</text>%n"));
        sb.append(String.format(Locale.ROOT,
                "<text x=\"60\" y=\"50\" fill=\"#6b7280\" font-size=\"11\">"
                + "residual implemented in Java, iterations read back from Summary</text>%n"));

        // ── left: the geometry ─────────────────────────────────────────
        double minX = -1.8, maxX = 1.9, minY = -1.5, maxY = 1.5;
        sb.append(String.format(Locale.ROOT,
                "<rect x=\"%.0f\" y=\"%.0f\" width=\"%.0f\" height=\"%.0f\" "
                + "fill=\"#161b22\" stroke=\"#242a33\"/>%n",
                lx0, ly0, lx1 - lx0, ly1 - ly0));
        for (double[] p : pts) {
            double px = lx0 + (p[0] - minX) / (maxX - minX) * (lx1 - lx0);
            double py = ly1 - (p[1] - minY) / (maxY - minY) * (ly1 - ly0);
            sb.append(String.format(Locale.ROOT,
                    "<circle cx=\"%.2f\" cy=\"%.2f\" r=\"2.2\" fill=\"#8b949e\"/>%n", px, py));
        }
        java.util.function.BiFunction<double[], Double, double[]> map = (p, ignored) -> new double[] {
                lx0 + (p[0] - minX) / (maxX - minX) * (lx1 - lx0),
                ly1 - (p[1] - minY) / (maxY - minY) * (ly1 - ly0) };
        double[] fitted = map.apply(new double[] { cx, cy }, null);
        double rr = r / (maxX - minX) * (lx1 - lx0);
        sb.append(String.format(Locale.ROOT,
                "<circle cx=\"%.2f\" cy=\"%.2f\" r=\"%.2f\" fill=\"none\" "
                + "stroke=\"#79c0ff\" stroke-width=\"2.5\"/>%n", fitted[0], fitted[1], rr));
        double[] truth = map.apply(new double[] { tcx, tcy }, null);
        double trr = tr / (maxX - minX) * (lx1 - lx0);
        sb.append(String.format(Locale.ROOT,
                "<circle cx=\"%.2f\" cy=\"%.2f\" r=\"%.2f\" fill=\"none\" "
                + "stroke=\"#7ee787\" stroke-width=\"1\" stroke-dasharray=\"5 4\"/>%n",
                truth[0], truth[1], trr));
        sb.append(String.format(Locale.ROOT,
                "<circle cx=\"%.2f\" cy=\"%.2f\" r=\"4\" fill=\"#ff7b72\"/>%n",
                fitted[0], fitted[1]));
        sb.append(String.format(Locale.ROOT,
                "<text x=\"%.1f\" y=\"%.1f\" fill=\"#d2a8ff\" font-size=\"11\">"
                + "fitted centre (%.3f, %.3f) r=%.3f</text>%n",
                fitted[0] + 8, fitted[1] - 6, cx, cy, r));
        sb.append(String.format(Locale.ROOT,
                "<text x=\"%.0f\" y=\"%.0f\" fill=\"#6b7280\" font-size=\"10\">"
                + "dashed = ground truth   dots = %d noisy samples</text>%n",
                lx0, ly1 + 18, pts.length));

        // ── right: the real descent ────────────────────────────────────
        sb.append(String.format(Locale.ROOT,
                "<rect x=\"%.0f\" y=\"%.0f\" width=\"%.0f\" height=\"%.0f\" "
                + "fill=\"#161b22\" stroke=\"#242a33\"/>%n",
                rx0, ry0, rx1 - rx0, ry1 - ry0));
        sb.append(String.format(Locale.ROOT,
                "<text x=\"%.0f\" y=\"30\" fill=\"#e6e6e6\" font-size=\"15\">"
                + "cost per iteration (from IterationSummary)</text>%n", rx0));

        if (history.size() >= 1) {
            double cMax = 0, cMin = Double.MAX_VALUE;
            for (double[] h : history) {
                cMax = Math.max(cMax, h[1]);
                cMin = Math.min(cMin, h[1]);
            }
            cMax = Math.max(cMax, 1e-30);
            cMin = Math.max(cMin, 1e-30);
            double logMax = Math.log10(cMax) + 0.06;
            double logMin = Math.log10(cMin) - 0.06;
            if (logMax - logMin < 1.0) logMax = logMin + 1.0;
            final double fLogMax = logMax, fLogMin = logMin;
            final int steps = Math.max(history.size() - 1, 1);
            final double fx0 = rx0, fx1 = rx1, fy0 = ry0, fy1 = ry1;

            java.util.function.DoubleUnaryOperator px =
                    i -> fx0 + (i / (double) steps) * (fx1 - fx0);
            java.util.function.DoubleUnaryOperator py =
                    c -> fy0 + (Math.log10(Math.max(c, 1e-300)) - fLogMin) / (fLogMax - fLogMin)
                            * (fy1 - fy0);

            for (int d = 0; d <= 3; d++) {
                double frac = d / 3.0;
                double y = fy0 + (fy1 - fy0) * frac;
                sb.append(String.format(Locale.ROOT,
                        "<line x1=\"%.1f\" y1=\"%.1f\" x2=\"%.1f\" y2=\"%.1f\" stroke=\"#242a33\"/>%n",
                        fx0, y, fx1, y));
                sb.append(String.format(Locale.ROOT,
                        "<text x=\"%.1f\" y=\"%.1f\" fill=\"#6b7280\" font-size=\"10\">1e%.1f</text>%n",
                        fx0 - 34, y + 3, fLogMin + (fLogMax - fLogMin) * frac));
            }

            StringBuilder poly = new StringBuilder();
            for (int i = 0; i < history.size(); i++) {
                poly.append(String.format(Locale.ROOT, "%.2f,%.2f ",
                        px.applyAsDouble(i), py.applyAsDouble(history.get(i)[1])));
            }
            sb.append(String.format(Locale.ROOT,
                    "<polyline points=\"%s\" fill=\"none\" stroke=\"#79c0ff\" stroke-width=\"2.5\"/>%n",
                    poly.toString().trim()));
            for (int i = 0; i < history.size(); i++) {
                sb.append(String.format(Locale.ROOT,
                        "<circle cx=\"%.2f\" cy=\"%.2f\" r=\"2.6\" fill=\"#79c0ff\"/>%n",
                        px.applyAsDouble(i), py.applyAsDouble(history.get(i)[1])));
            }
            int last = history.size() - 1;
            sb.append(String.format(Locale.ROOT,
                    "<text x=\"%.1f\" y=\"%.1f\" fill=\"#ffa657\" font-size=\"11\">"
                    + "iter 0: %.3e</text>%n",
                    fx0 + 6, py.applyAsDouble(history.get(0)[1]) + 16, history.get(0)[1]));
            sb.append(String.format(Locale.ROOT,
                    "<text x=\"%.1f\" y=\"%.1f\" fill=\"#7ee787\" font-size=\"11\">"
                    + "iter %d: %.3e</text>%n",
                    fx1 - 128, py.applyAsDouble(history.get(last)[1]) - 12,
                    (int) history.get(last)[0], history.get(last)[1]));
        }

        sb.append(String.format(Locale.ROOT,
                "<text x=\"%.0f\" y=\"%.0f\" fill=\"#6b7280\" font-size=\"10\">"
                + "iteration number (log cost axis)</text>%n", rx0, ry1 + 18));
        sb.append(String.format(Locale.ROOT,
                "<text x=\"%.0f\" y=\"%.0f\" fill=\"%s\" font-size=\"11\">"
                + "termination %s &#183; %d iterations &#183; %s</text>%n",
                rx0, ry1 + 40, good && descending ? "#7ee787" : "#ff7b72",
                termination, history.size(),
                descending ? "cost fell >2x" : "COST DID NOT FALL"));

        sb.append("</svg>\n");
        try (PrintWriter w = new PrintWriter(path)) {
            w.print(sb);
        }
    }
}
