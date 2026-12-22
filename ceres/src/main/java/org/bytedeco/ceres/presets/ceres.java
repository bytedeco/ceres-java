/*
 * JavaCPP Preset for Ceres Solver 2.2.0
 *
 * Ceres is a large-scale non-linear least squares solver.  Its Java binding
 * exposes two layers:
 *
 *   1. The C API (ceres/c_api.h), a minimal facade that lets a foreign
 *      language describe a problem out of opaque handles and plain
 *      callbacks.
 *   2. The C++ API (ceres/types.h, cost_function.h, loss_function.h,
 *      manifold.h, problem.h, solver.h), which is what the C API is built
 *      on and which gives access to the whole solver configuration.
 *
 * The two layers need different treatment.  The C API is pure C and parses
 * as-is.  The C++ layer is Eigen-aware and template-heavy, so the parts the
 * parser cannot digest are mapped explicitly in the InfoMapper below.
 *
 * The native library is built by scripts/stage_ceres.sh + CMake from the
 * same 2.2.0 tree the headers are parsed from, so the transpiled API and
 * the linked ABI cannot drift apart.
 */
package org.bytedeco.ceres.presets;

import org.bytedeco.javacpp.ClassProperties;
import org.bytedeco.javacpp.LoadEnabled;
import org.bytedeco.javacpp.annotation.Platform;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.javacpp.tools.Info;
import org.bytedeco.javacpp.tools.InfoMap;
import org.bytedeco.javacpp.tools.InfoMapper;

import java.util.List;

/**
 * The presets for Ceres Solver 2.2.0
 *
 * @author the javacpp-mini-torch project
 */
@Properties(
    target = "org.bytedeco.ceres",
    global = "org.bytedeco.ceres.global.ceres",
    value = {
    @Platform(
        include = {
            /* ── Parser prelude ──────────────────────────────────────────
               Has to come first: it neutralises the CERES_EXPORT
               visibility attribute and pins the feature macros, so that
               the headers below parse the same way they were compiled. */
            "<ceres_prelude.h>",

            /* ── C API ───────────────────────────────────────────────────
               A plain C facade: opaque problem/block handles plus two
               function-pointer typedefs.  It has to come first because it
               is the only layer that is free of Eigen. */
            "<ceres/c_api.h>",

            /* ── Base types and solver configuration ────────────────────
               types.h defines every enum the solver options are made of,
               plus the TerminationType that Summaries report and the
               string conversion helpers. */
            "<ceres/types.h>",

            /* ── The modelling layer ────────────────────────────────────
               CostFunction, LossFunction and Manifold are the three ways
               a user describes a residual to Ceres.  All of them are
               abstract base classes with a single virtual method, which is
               exactly what JavaCPP's callback subclasses expect. */
            "<ceres/cost_function.h>",
            /* DynamicCostFunction is the base class meant for bindings: it makes
               the two pieces of metadata every CostFunction needs - how many
               residuals it produces and how large each parameter block is -
               settable through public virtual methods.  The plain CostFunction
               keeps them in protected setters that a foreign subclass cannot
               reach, so without this header a Java CostFunction would always
               report zero residuals and Ceres would reject it. */
            "<ceres/dynamic_cost_function.h>",
            "<ceres/loss_function.h>",
            "<ceres/manifold.h>",

            /* ── Context and the parameter-block ordering ───────────────
               Context bundles the per-solve scratch space and is reached
               through Problem::Options.  ordered_groups.h defines the
               OrderedGroups<T> template, whose double* instantiation is
               what Solver::Options::linear_solver_ordering points at. */
            "<ceres/context.h>",
            "<ceres/ordered_groups.h>",

            /* ── The problem and the solver ─────────────────────────────
               problem.h owns the parameter blocks and residual blocks;
               solver.h carries the Options struct and the Summary the
               solve produces. */
            "<ceres/problem.h>",
            "<ceres/iteration_callback.h>",
            "<ceres/crs_matrix.h>",
            "<ceres/solver.h>",
        },
        link = {"ceres"},
        compiler = {"-std=c++17", "-fexceptions", "-Wno-unused-parameter",
                    "-Wno-deprecated-declarations"},
        define = {
            /* Match the configuration the native library was compiled with.
               The generated ceres/internal/config.h says the same thing, but
               defining these up front keeps the parser and the compiler in
               agreement even before that header is reached. */
            "CERES_NO_LAPACK",
            "CERES_NO_SUITESPARSE",
            "CERES_NO_CUDA",
            "CERES_NO_ACCELERATE_SPARSE",
            "CERES_NO_SPARSE",
            "CERES_NO_CHOLMOD_PARTITION",
            "CERES_NO_EIGEN_METIS",
            /* miniglog is the bundled logging backend; without this the
               headers would look for the real glog. */
            "CERES_NO_GLOG",
            /* export.h defines CERES_EXPORT to a visibility attribute unless
               CERES_STATIC_DEFINE is set.  The parser does not strip that
               attribute and ends up mistaking CERES_EXPORT for a return
               type, so the macro is neutralised the same way CMake does for
               a static build.  It only affects symbol visibility markers,
               not the ABI we link against. */
            "CERES_STATIC_DEFINE",
        }
    ),
    @Platform(value = "macosx", define = {"CERES_NO_GLOG"}),
    @Platform(value = "linux", link = {"ceres", "pthread"}),
    @Platform(value = "windows", link = {"ceres"}),
    }
)
public class ceres implements InfoMapper {
    @Override
    public void map(InfoMap infoMap) {
        /* ── The C API's opaque handles ──────────────────────────────────
           ceres_problem_t and ceres_residual_block_id_t are forward-declared
           structs with no definition anywhere in the public headers.  They
           must stay opaque: the binding only ever passes them back to the C
           API, never dereferences them. */
        infoMap.put(new Info("ceres_problem_s").pointerTypes("ceres_problem_t"))
               .put(new Info("ceres_residual_block_id_s").pointerTypes("ceres_residual_block_id_t"));

        /* ── std::vector food ────────────────────────────────────────────
           The parser maps std::vector<T> onto @StdVector T* by itself, as
           long as the element type is a known pointer type.  Only the
           element types it cannot resolve on its own are pinned here; the
           containers are left to the default mapping. */
        infoMap.put(new Info("std::vector<ceres::ResidualBlockId*>")
                        .skip());
        infoMap.put(new Info("std::unordered_set<ceres::ResidualBlockId>")
                        .skip());
        infoMap.put(new Info("std::set<ceres::ResidualBlockId>")
                        .skip());
        /* Solver::Options::callbacks.  A std::vector of pointers to a mapped
           polymorphic class has no @StdVector equivalent: JavaCPP would have
           to materialise concrete IterationCallback objects to fill the vector,
           and the class is abstract, so the generated code does not compile.
           The per-iteration state is still reachable: Solver::Summary keeps the
           full IterationSummary vector that the solver filled in itself, and
           Summary::iterations() is bound (see Solver.java).  Callbacks remain
           constructible and usable wherever a single IterationCallback* is
           what the API asks for. */
        infoMap.put(new Info("std::vector<ceres::IterationCallback*>").skip());

        /* ── The abstract hooks Java has to be able to implement ─────────
           CostFunction, LossFunction, Manifold and IterationCallback are all
           abstract base classes whose single virtual method is the point of
           the class: a user supplies it.  JavaCPP only emits an overridable
           Java method for a virtual function when the type is marked
           virtualize(), so without this the whole C++ layer would be
           read-only for Java callers.

           That matters for more than convenience.  ceres::Problem takes its
           residuals as CostFunction*, so a Problem that Java cannot fill is
           a Problem Java cannot solve, and ceres::Solver::Solve would be
           unreachable.  Virtualising the two interfaces is what makes the
           C++ API usable at all and not just introspectable.  The concrete
           subclasses (HuberLoss, CauchyLoss, SubsetManifold, ...) inherit
           the generated plumbing from their base class. */
        infoMap.put(new Info("ceres::CostFunction").virtualize());
        infoMap.put(new Info("ceres::IterationCallback").virtualize());
        infoMap.put(new Info("ceres::LossFunction").virtualize());
        /* The hook a Java residual actually hangs off.  AddParameterBlock and
           SetNumResiduals are ordinary public virtuals, so a Java subclass can
           declare its own shape the same way a C++ one does. */
        infoMap.put(new Info("ceres::DynamicCostFunction").virtualize());
        /* Manifold is deliberately left out.  Virtualising a base class makes
           JavaCPP emit a C++ subclass for every type that derives from it, and
           in 2.2.0 all four concrete manifolds - EuclideanManifold,
           SubsetManifold, QuaternionManifold and EigenQuaternionManifold - are
           declared final, which forbids exactly that.  Info.virtualize() can
           only switch virtualisation on, never off for a subclass, so the
           whole hierarchy would have to lose it.  Custom manifolds are the one
           thing Java cannot supply; the four built-in ones stay usable through
           their constructors.  A Manifold is optional anyway - every parameter
           block is a plain vector unless a manifold is attached. */

        /* ── OrderedGroups / ParameterBlockOrdering ──────────────────────
           OrderedGroups<T> is a class template, and the parser will not
           generate a Java class for an instantiation.  Its only use in the
           public API is the double* instantiation, which ceres aliases as
           ParameterBlockOrdering and reaches through
           Solver::Options::linear_solver_ordering.  Pinning that one
           instantiation to a concrete class name keeps the member
           addressable without having to model the template.

           Its accessors return std::map / std::set of pointers, which have
           no JavaCPP equivalent.  The class stays usable as an opaque
           handle, which is all Solver::Options needs: callers can hold a
           reference and hand it over, but never walk the groups. */
        infoMap.put(new Info("ceres::OrderedGroups<double*>")
                        .pointerTypes("ParameterBlockOrdering")
                        .purify());
        /* The two map accessors return std::map<int, std::set<double*> > and
           std::map<double*, int>, which have no JavaCPP equivalent and which
           the parser would emit verbatim as illegal Java.

           Skipping them is not just cosmetic: ordered_groups.h is buggy in
           2.2.0.  It declares

               const std::map<T, int>& element_to_group() const {
                 return element_to_group_;      // actually unordered_map<T,int>
               }

           which only compiles because the inline function is never
           instantiated.  Binding it would fail to compile, so it has to go. */
        infoMap.put(new Info("group_to_elements", "element_to_group").skip());

        /* ── std::vector<double*> out-parameters ─────────────────────────
           Problem::GetParameterBlocks, GetResidualBlocks and their per-block
           variants take a std::vector<double*>* to write the result into.
           JavaCPP maps the element type double* onto an adapter that cannot
           be converted back to std::vector<double*>, and the sibling
           GetParameterBlocksForResidualBlock overloads would silently bind
           the wrong shape.  The Java side can enumerate the same data through
           NumParameterBlocks / NumResidualBlocks plus the block accessors, so
           these four are left out. */
        infoMap.put(new Info("ceres::Problem::GetParameterBlocks").skip());
        infoMap.put(new Info("ceres::Problem::GetResidualBlocks").skip());
        infoMap.put(new Info("ceres::Problem::GetParameterBlocksForResidualBlock").skip());
        infoMap.put(new Info("ceres::Problem::GetResidualBlocksForParameterBlock").skip());

        /* std::string* out-parameters: IsValid reports configuration
           problems and takes a std::string* to write the reason into.
           JavaCPP's @StdString on a BytePointer produces reference semantics,
           which does not match the pointer the header declares.  The method
           is diagnostic only, so it is skipped rather than mismapped. */
        infoMap.put(new Info("ceres::Solver::Options::IsValid").skip());

        /* ── Template overloads with no symbol behind them ───────────────
           AddResidualBlock is variadic in the header; only the
           std::vector and the raw-pointer overloads are instantiated in the
           library, so only those are bound.  The same goes for the
           autodiff helpers, which are header-only templates. */
        infoMap.put(new Info("ceres::Problem::AddResidualBlock").skip(false));

        /* ── Things the C++ layer exposes only as templates ──────────────
           CostFunctionToFunctor, DynamicCostFunction and friends are
           header-only adapters.  The Java side builds the equivalent by
           subclassing CostFunction directly. */
        infoMap.put(new Info("ceres::internal::Preprocessor").skip());
        infoMap.put(new Info("ceres::Preprocessor").skip());

        /* ── Manifold subclasses ─────────────────────────────────────────
           SubsetManifold keeps its constant dimensions in a std::vector that
           has no public accessor, so only the constructor is useful.  The
           pointer-based constructors are the ones the Java side can drive. */
        infoMap.put(new Info("ceres::Manifold::PlusJacobian").skip(false));

        /* ── Deprecated shims ────────────────────────────────────────────
           The LocalParameterization family was removed in 2.2; nothing to
           bind, but a stale reference would otherwise be reported as an
           unknown type. */
        infoMap.put(new Info("ceres::LocalParameterization").skip());
    }
}
