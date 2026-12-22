/*
 * Parser prelude for Ceres Solver 2.2.0.
 *
 * ceres/internal/export.h turns CERES_EXPORT into a GCC visibility
 * attribute:
 *
 *     #define CERES_EXPORT __attribute__((visibility("default")))
 *
 * JavaCPP's parser does not strip function attributes from a declaration,
 * so it reads CERES_EXPORT as if it were the return type and emits
 * nonsense such as
 *
 *     public static native @ByVal CERES_EXPORT StringToLinearSolverType(...)
 *
 * which then fails to compile because no such type exists.
 *
 * export.h skips its whole definition block when CERES_STATIC_DEFINE is
 * set (that is what CMake does for a static build), so defining it here,
 * before any Ceres header is reached, leaves the macros empty.  Only the
 * visibility markers are affected; the functions and classes the parser
 * sees are the same ones the shared library exports.
 */
#ifndef CERES_PARSER_PRELUDE_H_
#define CERES_PARSER_PRELUDE_H_

#define CERES_STATIC_DEFINE 1

/* Belt and braces: export.h guards each definition with #ifndef, so
   pre-defining the macros to nothing works even if some translation unit
   pulls export.h in before the flag above is honoured. */
#define CERES_EXPORT
#define CERES_NO_EXPORT
#define CERES_DEPRECATED
#define CERES_DEPRECATED_EXPORT
#define CERES_DEPRECATED_NO_EXPORT

/* Ceres bundles miniglog and selects it with this flag. */
#define CERES_NO_GLOG 1

/* Match the configuration the native library was built with, so the
   #ifdef branches of the headers resolve the same way they did when the
   .so was compiled (see the generated ceres/internal/config.h). */
#define CERES_NO_LAPACK 1
#define CERES_NO_SUITESPARSE 1
#define CERES_NO_CUDA 1
#define CERES_NO_ACCELERATE_SPARSE 1
#define CERES_NO_SPARSE 1
#define CERES_NO_CHOLMOD_PARTITION 1
#define CERES_NO_EIGEN_METIS 1

#endif  /* CERES_PARSER_PRELUDE_H_ */
