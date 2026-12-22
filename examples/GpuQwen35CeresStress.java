import java.nio.charset.StandardCharsets;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicLong;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.DoublePointer;
import org.bytedeco.javacpp.IntPointer;
import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.Pointer;
import org.bytedeco.javacpp.PointerPointer;
import org.bytedeco.ceres.DynamicCostFunction;
import org.bytedeco.ceres.ceres_cost_function_t;
import org.bytedeco.ceres.ceres_problem_t;
import org.bytedeco.ceres.Problem;
import org.bytedeco.ceres.Solver;
import org.bytedeco.ceres.global.ceres;
import org.bytedeco.llamacpp.ggml_backend_device;
import org.bytedeco.llamacpp.llama_batch;
import org.bytedeco.llamacpp.llama_context;
import org.bytedeco.llamacpp.llama_context_params;
import org.bytedeco.llamacpp.llama_model;
import org.bytedeco.llamacpp.llama_model_params;
import org.bytedeco.llamacpp.llama_sampler;
import org.bytedeco.llamacpp.llama_vocab;
import org.bytedeco.llamacpp.global.llamacpp;

/**
 * Combined GPU inference + Ceres Solver stress using the local Qwen3.5 GGUF
 * model through the transpiled llama.cpp JavaCPP bindings.
 *
 * <p>Each round runs real CUDA inference (n_gpu_layers=99) and then solves a
 * fresh non-linear least-squares problem through the Ceres JavaCPP binding
 * while the CUDA context is still hot.  This detects hidden bugs such as
 * native symbol collisions, JNI loader interference, CUDA/C++ allocator
 * pressure, callback dispatch corruption, or resource leaks when a numeric
 * solver and an inference engine coexist in one JVM.</p>
 *
 * Usage:
 *   GpuQwen35CeresStress <qwen3.5-0.8b-f16.gguf> [rounds] [tokensPerRound]
 */
public final class GpuQwen35CeresStress {

    static final String[] PROMPTS = {
        "用一句话解释什么是非线性最小二乘优化。",
        "Explain Ceres Solver in one sentence.",
        "What is bundle adjustment in SLAM?",
        "用一句话解释高斯-牛顿法和列文伯格-马夸尔特法的区别。",
        "Write one short sentence about GPU inference.",
        "Give a one-line definition of a Jacobian matrix.",
    };

    public static void main(String[] args) {
        if (args.length < 1) {
            System.out.println("usage: GpuQwen35CeresStress <qwen3.5-0.8b-f16.gguf> [rounds] [tokensPerRound]");
            System.exit(2);
        }
        String modelPath = args[0];
        int rounds = args.length > 1 ? Integer.parseInt(args[1]) : 6;
        int nPredict = args.length > 2 ? Integer.parseInt(args[2]) : 12;
        try {
            run(modelPath, rounds, nPredict);
        } catch (Throwable t) {
            t.printStackTrace();
            System.exit(1);
        }
    }

    private static void check(boolean ok, String msg) {
        if (!ok) {
            throw new AssertionError(msg);
        }
    }

    private static void run(String modelPath, int rounds, int nPredict) throws Exception {
        // Load both native bridges up front so any symbol or loader clash
        // surfaces immediately, before inference starts.
        Loader.load(org.bytedeco.ceres.presets.ceres.class);
        Loader.load(org.bytedeco.llamacpp.presets.llamacpp.class);
        ceres.ceres_init();
        System.out.println("Ceres 2.2.0 + Qwen3.5 GPU inference stress");

        llamacpp.llama_backend_init();
        int nDevices = (int) llamacpp.ggml_backend_dev_count();
        boolean gpuFound = false;
        for (int i = 0; i < nDevices; i++) {
            ggml_backend_device dev = llamacpp.ggml_backend_dev_get(i);
            String type = llamacpp.ggml_backend_dev_type(dev).intern().name();
            String name = llamacpp.ggml_backend_dev_name(dev).getString();
            System.out.printf("  device[%d] %-32s %s%n", i, type, name);
            if ("GGML_BACKEND_DEVICE_TYPE_GPU".equals(type)) {
                gpuFound = true;
            }
        }
        check(gpuFound, "no GPU backend available; GPU inference required");

        llama_model_params mparams = llamacpp.llama_model_default_params();
        mparams.n_gpu_layers(99);
        mparams.load_mtp(false);
        llama_model model = llamacpp.llama_model_load_from_file(modelPath, mparams);
        check(model != null, "failed to load model " + modelPath);
        llama_vocab vocab = llamacpp.llama_model_get_vocab(model);
        System.out.println("  model loaded: " + llamacpp.llama_model_n_params(model)
                + " params, " + llamacpp.llama_vocab_n_tokens(vocab) + " vocab tokens");

        long totalTokens = 0;
        double totalSec = 0;
        double worstFitErr = 0.0;
        long ceresEvals = 0;

        for (int r = 0; r < rounds; r++) {
            long t0 = System.nanoTime();
            int tokens = inferOnce(model, vocab, PROMPTS[r % PROMPTS.length], nPredict);
            double sec = (System.nanoTime() - t0) / 1e9;
            check(tokens > 0, "GPU round " + r + " generated 0 tokens");
            totalTokens += tokens;
            totalSec += sec;
            System.out.printf(Locale.ROOT,
                "  GPU round %02d: %d tokens in %.2f s (%.1f tok/s)%n",
                r, tokens, sec, tokens / Math.max(sec, 1e-9));

            // Solve a non-linear problem immediately while CUDA is hot.
            double err = ceresUnderGpuLoad(r);
            worstFitErr = Math.max(worstFitErr, err);
            check(err < 0.05, "Ceres fit diverged under GPU load in round "
                    + r + ": err=" + err);
            ceresEvals += nPredict;
        }

        System.out.printf(Locale.ROOT, "  total GPU: %d tokens in %.2f s (%.1f tok/s)%n",
                totalTokens, totalSec, totalTokens / Math.max(totalSec, 1e-9));
        System.out.printf(Locale.ROOT, "  Ceres: %d rounds, worst circle-fit error %.3e%n",
                rounds, worstFitErr);

        llamacpp.llama_model_free(model);
        llamacpp.llama_backend_free();
        ceresFinalCheck();
        check(Pointer.totalBytes() < 4_000_000L,
                "native memory leak after GPU+Ceres stress: " + Pointer.totalBytes());
        System.out.println("=== PASS: Qwen3.5 GPU inference + Ceres combined stress ===");
    }

    private static int inferOnce(llama_model model, llama_vocab vocab, String prompt, int nPredict) throws Exception {
        final int nCtx = 4096;
        llama_context_params cparams = llamacpp.llama_context_default_params();
        cparams.n_ctx(nCtx);
        cparams.n_batch(nCtx);
        cparams.n_ubatch(512);
        cparams.n_threads(4);
        cparams.n_threads_batch(4);
        llama_context ctx = llamacpp.llama_init_from_model(model, cparams);
        check(ctx != null, "context creation failed");
        llama_sampler smpl = llamacpp.llama_sampler_chain_init(
                llamacpp.llama_sampler_chain_default_params());
        llamacpp.llama_sampler_chain_add(smpl, llamacpp.llama_sampler_init_greedy());

        byte[] bytes = prompt.getBytes(StandardCharsets.UTF_8);
        BytePointer textPtr = new BytePointer(prompt, "UTF-8");
        int[] tokens = new int[bytes.length + 16];
        int nTok = llamacpp.llama_tokenize(vocab, textPtr, bytes.length, tokens, tokens.length, true, true);
        if (nTok < 0) nTok = -nTok;
        check(nTok > 0 && nTok < nCtx, "bad prompt token count: " + nTok);

        IntPointer promptTokens = new IntPointer(nTok);
        promptTokens.put(tokens, 0, nTok);
        llama_batch batch = llamacpp.llama_batch_get_one(promptTokens, nTok);
        check(llamacpp.llama_decode(ctx, batch) == 0, "prompt decode failed");

        int generated = 0;
        StringBuilder out = new StringBuilder();
        while (generated < nPredict) {
            int tok = llamacpp.llama_sampler_sample(smpl, ctx, -1);
            if (tok < 0 || llamacpp.llama_vocab_is_eog(vocab, tok)) break;
            BytePointer pieceBuf = new BytePointer(128);
            int len = llamacpp.llama_token_to_piece(vocab, tok, pieceBuf, 128, 0, true);
            if (len > 0) {
                byte[] raw = new byte[len];
                pieceBuf.get(raw);
                out.append(new String(raw, StandardCharsets.UTF_8));
            }
            pieceBuf.close();
            generated++;
            IntPointer one = new IntPointer(1);
            one.put(0, tok);
            llama_batch b2 = llamacpp.llama_batch_get_one(one, 1);
            int rc = llamacpp.llama_decode(ctx, b2);
            one.close();
            if (rc != 0) break;
        }
        if (generated > 0) {
            System.out.println("    sample: " + out.toString().replace('\n', ' ').trim());
        }
        llamacpp.llama_sampler_free(smpl);
        llamacpp.llama_free(ctx);
        textPtr.close();
        promptTokens.close();
        return generated;
    }

    /** Fits a circle with Java-implemented residuals under GPU load. */
    private static double ceresUnderGpuLoad(int round) {
        final int n = 24;
        final double tcx = 0.3 + 0.01 * round;
        final double tcy = -0.2;
        final double tr = 1.2;
        final double[][] pts = new double[n][2];
        java.util.Random rng = new java.util.Random(9001L + round);
        for (int i = 0; i < n; i++) {
            double th = 2 * Math.PI * i / n;
            double noise = rng.nextGaussian() * 0.01;
            pts[i][0] = tcx + (tr + noise) * Math.cos(th);
            pts[i][1] = tcy + (tr + noise) * Math.sin(th);
        }

        final DoublePointer params = new DoublePointer(3);
        params.put(0, 0.0);
        params.put(1, 0.0);
        params.put(2, 1.0);

        Problem.Options po = new Problem.Options();
        po.cost_function_ownership(ceres.DO_NOT_TAKE_OWNERSHIP);
        Problem problem = new Problem(po);
        PointerPointer blocks = new PointerPointer(1);
        blocks.put(0, params);
        DynamicCostFunction[] costs = new DynamicCostFunction[n];
        final AtomicLong evals = new AtomicLong();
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
                    evals.incrementAndGet();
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
        check(problem.NumResidualBlocks() == n, "Ceres residual registration failed under GPU load");

        Solver.Options opts = new Solver.Options();
        opts.minimizer_progress_to_stdout(false);
        opts.function_tolerance(1e-12);
        Solver.Summary sum = new Solver.Summary();
        ceres.Solve(opts, problem, sum);
        String term = ceres.TerminationTypeToString(sum.termination_type()).getString();
        check("CONVERGENCE".equals(term), "Ceres did not converge under GPU load: " + term);
        check(evals.get() >= n, "Java residual callback not invoked under GPU load");
        check(sum.final_cost() < sum.initial_cost() / 100,
                "Ceres cost failed to drop under GPU load: "
                        + sum.initial_cost() + " -> " + sum.final_cost());

        double err = Math.abs(params.get(0) - tcx)
                + Math.abs(params.get(1) - tcy)
                + Math.abs(params.get(2) - tr);
        System.out.printf(Locale.ROOT,
                "    Ceres round %02d: %d Java residuals, %d Evaluate calls, fit err %.3e%n",
                round, problem.NumResidualBlocks(), evals.get(), err);

        for (DynamicCostFunction c : costs) c.close();
        sum.close();
        opts.close();
        problem.close();
        po.close();
        blocks.close();
        params.close();
        return err;
    }

    private static void ceresFinalCheck() {
        // A C API solve after CUDA shutdown verifies the native library is
        // still healthy and the JNI callbacks remain dispatchable.
        ceres_problem_t p = ceres.ceres_create_problem();
        check(p != null && !p.isNull(), "Ceres C API unusable after GPU shutdown");
        DoublePointer params = new DoublePointer(2);
        IntPointer blockSizes = new IntPointer(1);
        blockSizes.put(0, 2);
        final double[] x = { 0, 1, 2, 3 };
        final double[] y = { 2, 5, 8, 11 };
        ceres_cost_function_t cost = new ceres_cost_function_t() {
            @Override
            public int call(Pointer userData, PointerPointer blockParams,
                            DoublePointer residuals, PointerPointer jacobians) {
                DoublePointer obs = new DoublePointer(userData);
                int k = (int) obs.get(0);
                DoublePointer q = new DoublePointer(blockParams.get(0));
                residuals.put(0, q.get(0) * x[k] + q.get(1) - y[k]);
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
            ceres.ceres_problem_add_residual_block(p, cost, obs[k], null, null,
                    1, 1, blockSizes, blocks[k]);
        }
        ceres.ceres_solve(p);
        check(Math.abs(params.get(0) - 3.0) < 1e-6, "final Ceres C API slope wrong: " + params.get(0));
        check(Math.abs(params.get(1) - 2.0) < 1e-6, "final Ceres C API intercept wrong: " + params.get(1));
        ceres.ceres_free_problem(p);
        for (int k = 0; k < x.length; k++) {
            obs[k].close();
            blocks[k].close();
        }
        cost.close();
        params.close();
        blockSizes.close();
        System.out.println("  post-GPU Ceres C API solve: y = 3x + 2 OK");
    }
}
