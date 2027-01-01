// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once
#include "../field/concepts.hpp"
#include "fv/cell_based_scheme_assembly.hpp"
#include "fv/flux_based_scheme_assembly.hpp"
#include "fv/operator_sum_assembly.hpp"
#include "utils.hpp"
#include <petsc.h>

#include <fmt/format.h>
#include <functional>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace samurai
{
    namespace petsc
    {
        template <class Scheme>
        class NonLinearLocalSolvers
        {
            // clang-format off

#define SAMURAI_STRINGIFY(x) #x
#define SAMURAI_VERSIONIFY(M, m, v) SAMURAI_STRINGIFY(M.m.v)


#ifdef SAMURAI_WITH_OPENMP
    #if !PetscDefined(HAVE_THREADSAFETY)
        #pragma message("To enable OpenMP for independent non-linear systems, PETSc must be configured with option --with-threadsafety.")
    #endif
    #if PETSC_VERSION_LT(3, 20, 6)
        #pragma message("To enable OpenMP for independent non-linear systems, upgrade PETSc to version 3.20.6 or upper (current version: " SAMURAI_VERSIONIFY(PETSC_VERSION_MAJOR, PETSC_VERSION_MINOR, PETSC_VERSION_SUBMINOR) ")")
    #endif
    #if PetscDefined(HAVE_THREADSAFETY) && PETSC_VERSION_GE(3, 20, 6)
        #define ENABLE_PARALLEL_NONLINEAR_SOLVES
    #endif
#endif
            // clang-format on

            using scheme_t      = Scheme;
            using cfg_t         = typename scheme_t::cfg_t;
            using field_t       = typename scheme_t::field_t;
            using mesh_t        = typename field_t::mesh_t;
            using field_value_t = typename field_t::value_type;
            using cell_t        = Cell<mesh_t::dim, typename mesh_t::interval_t>;

            static constexpr PetscInt n_comp = field_t::n_comp;

          protected:

            field_t* m_unknown = nullptr;
            // Held through a pointer: the schemes have no move operations (a move falls back to a copy, which can throw), so the
            // move assignment hands the pointer over instead.
            std::unique_ptr<scheme_t> m_scheme;
            bool m_is_set_up = false;

            std::vector<SNES> m_snes;
            std::vector<JacobianMatrix<cfg_t>> m_J_coeffs;
            std::vector<Mat> m_J;
            std::vector<SchemeValue<cfg_t>> m_f_scheme_value;
            std::vector<Vec> m_r;
            std::vector<Vec> m_x;
            std::vector<Vec> m_b;

            std::size_t m_n_threads = 1;

          public:

            // User callback to configure the solver
            std::function<void(SNES&, KSP&, PC&)> configure = nullptr;

            explicit NonLinearLocalSolvers(const scheme_t& scheme)
                : m_scheme(std::make_unique<scheme_t>(scheme))
            {
                if (!m_scheme->scheme_definition().local_scheme_function)
                {
                    throw std::runtime_error(
                        fmt::format("The scheme function 'local_scheme_function' of operator '{}' has not been implemented.", scheme.name()));
                }
                if (!m_scheme->scheme_definition().local_jacobian_function)
                {
                    throw std::runtime_error(
                        fmt::format("The function 'local_jacobian_function' of operator '{}' has not been implemented.", scheme.name()));
                }

#ifdef ENABLE_PARALLEL_NONLINEAR_SOLVES
                m_n_threads = static_cast<std::size_t>(omp_get_max_threads());
#else
                m_n_threads = 1;
#endif
                m_snes.resize(m_n_threads);
                m_J_coeffs.resize(m_n_threads);
                m_J.resize(m_n_threads);
                m_f_scheme_value.resize(m_n_threads);
                m_r.resize(m_n_threads);
                m_x.resize(m_n_threads);
                m_b.resize(m_n_threads);

                allocate_petsc_objects();
            }

            ~NonLinearLocalSolvers()
            {
                destroy_petsc_objects();
            }

            void allocate_petsc_objects()
            {
                for (std::size_t thread_num = 0; thread_num < m_n_threads; ++thread_num)
                {
                    SNESCreate(PETSC_COMM_SELF, &m_snes[thread_num]);
                    MatCreateSeqDense(PETSC_COMM_SELF, n_comp, n_comp, nullptr, &m_J[thread_num]);
                    VecCreateSeq(PETSC_COMM_SELF, n_comp, &m_r[thread_num]);
                    VecCreateSeq(PETSC_COMM_SELF, n_comp, &m_x[thread_num]);
                    VecCreateSeq(PETSC_COMM_SELF, n_comp, &m_b[thread_num]);
                }
            }

            void destroy_petsc_objects() noexcept
            {
                for (std::size_t thread_num = 0; thread_num < m_n_threads; ++thread_num)
                {
                    MatDestroy(&m_J[thread_num]);
                    VecDestroy(&m_r[thread_num]);
                    VecDestroy(&m_x[thread_num]);
                    VecDestroy(&m_b[thread_num]);
                    SNESDestroy(&m_snes[thread_num]);
                }
            }

          public:

            // The solvers own their PETSc objects: a copy would share them and destroy them twice.
            NonLinearLocalSolvers(const NonLinearLocalSolvers&)            = delete;
            NonLinearLocalSolvers& operator=(const NonLinearLocalSolvers&) = delete;

            // The scheme changes hands as a pointer, the vectors use the standard allocator (their move assignment is noexcept) and
            // the PETSc destroy functions report errors through their return code: nothing here can throw.
            NonLinearLocalSolvers& operator=(NonLinearLocalSolvers&& other) noexcept
            {
                static_assert(std::is_nothrow_move_assignable_v<decltype(configure)>,
                              "the move assignment of the user callback must not throw");
                if (this != &other)
                {
                    destroy_petsc_objects();
                    m_unknown = std::exchange(other.m_unknown, nullptr);
                    // 'other' gets the scheme of this solver, so that it never holds a null scheme.
                    m_scheme.swap(other.m_scheme);
                    m_is_set_up      = std::exchange(other.m_is_set_up, false);
                    m_snes           = std::move(other.m_snes);
                    m_J_coeffs       = std::move(other.m_J_coeffs);
                    m_J              = std::move(other.m_J);
                    m_f_scheme_value = std::move(other.m_f_scheme_value);
                    m_r              = std::move(other.m_r);
                    m_x              = std::move(other.m_x);
                    m_b              = std::move(other.m_b);
                    // 'other' must not destroy the PETSc objects it no longer owns.
                    m_n_threads = std::exchange(other.m_n_threads, 0);
                    configure   = std::move(other.configure);
                }
                return *this;
            }

            auto& scheme()
            {
                return *m_scheme;
            }

            void set_unknown(field_t& u)
            {
                m_unknown = &u;
            }

            field_t& unknown()
            {
                return *m_unknown;
            }

            bool is_set_up()
            {
                return m_is_set_up;
            }

            void setup()
            {
                if (is_set_up())
                {
                    return;
                }

                if (!m_unknown)
                {
                    throw std::runtime_error("Undefined unknown for this non-linear system. Please set the unknowns using the instruction "
                                             "'[solver].set_unknown(u);'.");
                }

                // Configure the solvers
                for (std::size_t thread_num = 0; thread_num < m_n_threads; ++thread_num)
                {
                    KSP ksp;
                    PC pc;
                    SNESGetKSP(m_snes[thread_num], &ksp);
                    KSPGetPC(ksp, &pc);
                    // Default configuration: LU
                    KSPSetType(ksp, KSPPREONLY);
                    PCSetType(pc, PCLU);
                    if (configure)
                    {
                        configure(m_snes[thread_num], ksp, pc);
                    }
                    SNESSetFromOptions(m_snes[thread_num]);
                }

                m_is_set_up = true;
            }

            void reset()
            {
                destroy_petsc_objects();
                allocate_petsc_objects();
                m_is_set_up = false;
            }

            void set_scheme(const scheme_t& s)
            {
                *m_scheme = s;
            }

          private:

            struct CellContextForPETSc
            {
                scheme_t* scheme;
                cell_t* cell;
                JacobianMatrix<cfg_t>* jac_coeffs;
                SchemeValue<cfg_t>* f_scheme_value;
            };

          public:

            void solve(field_t& rhs)
            {
                if (!m_is_set_up)
                {
                    this->setup();
                }

                times::timers.start("non-linear local solves");

#ifdef ENABLE_PARALLEL_NONLINEAR_SOLVES
                static constexpr Run run_type = Run::Parallel;
#else
                static constexpr Run run_type = Run::Sequential;
#endif
                for_each_cell<run_type>(unknown().mesh(),
                                        [&](auto& cell)
                                        {
#ifdef ENABLE_PARALLEL_NONLINEAR_SOLVES
                                            std::size_t thread_num = static_cast<std::size_t>(omp_get_thread_num());
#else
                                            std::size_t thread_num = 0;
#endif
                                            SNES& snes           = m_snes[thread_num];
                                            auto& J_coeffs       = m_J_coeffs[thread_num];
                                            Mat& J               = m_J[thread_num];
                                            Vec& r               = m_r[thread_num];
                                            auto& f_scheme_value = m_f_scheme_value[thread_num];
                                            Vec& x               = m_x[thread_num];
                                            Vec& b               = m_b[thread_num];

                                            copy(unknown(), cell, x); // local initial guess
                                            copy(rhs, cell, b);       // local right-hand side

                                            CellContextForPETSc ctx{m_scheme.get(), &cell, &J_coeffs, &f_scheme_value};
                                            SNESSetFunction(snes, r, PETSC_nonlinear_function, &ctx);
                                            SNESSetJacobian(snes, J, J, PETSC_jacobian_function, &ctx);

                                            solve_system(snes, b, x); // solve the local non-linear system

                                            copy(x, unknown(), cell);
                                        });

                times::timers.stop("non-linear local solves");
            }

          private:

            static PetscErrorCode PETSC_nonlinear_function(SNES, Vec x, Vec f, void* ctx)
            {
                auto petsc_ctx       = reinterpret_cast<CellContextForPETSc*>(ctx);
                auto& scheme         = *petsc_ctx->scheme;
                auto& cell           = *petsc_ctx->cell;
                auto& f_scheme_value = *petsc_ctx->f_scheme_value; // worker object for storing the computed scheme value

                // Wrap a LocalField structure around the data of the Petsc vector x
                const PetscScalar* x_data;
                VecGetArrayRead(x, &x_data);
                LocalField<field_t> x_field(cell, x_data);

                // Apply explicit scheme function to compute f = scheme(x)
                scheme.scheme_definition().local_scheme_function(f_scheme_value, cell, x_field);
                // Copy the computed f_scheme_value into the Petsc vector f
                copy(f_scheme_value, f);

                VecRestoreArrayRead(x, &x_data);
                return PETSC_SUCCESS;
            }

            static PetscErrorCode PETSC_jacobian_function(SNES, Vec x, Mat jac, Mat B, void* ctx)
            {
                // Assembly of the Jacobian matrix.
                // In this case, jac = B, but Petsc recommends we assemble B for more general cases.

                auto petsc_ctx   = reinterpret_cast<CellContextForPETSc*>(ctx);
                auto& scheme     = *petsc_ctx->scheme;
                auto& cell       = *petsc_ctx->cell;
                auto& jac_coeffs = *petsc_ctx->jac_coeffs; // worker for storing the Jacobian coefficients

                // Wrap a LocalField structure around the data of the Petsc vector x
                const PetscScalar* x_data;
                VecGetArrayRead(x, &x_data);
                LocalField<field_t> x_field(cell, x_data);

                scheme.scheme_definition().local_jacobian_function(jac_coeffs, cell, x_field);

                VecRestoreArrayRead(x, &x_data);

                // Copy the Jacobian coefficients into the PETSc matrix (careful: the dense matrices are stored in column-major order)
                PetscScalar* array;
                MatDenseGetArray(B, &array);
                if constexpr (scalar_field<field_t>)
                {
                    array[0] = jac_coeffs; // the Jacobian of a scalar field is a scalar
                }
                else
                {
                    for (int j = 0; j < n_comp; j++)
                    {
                        for (int i = 0; i < n_comp; i++)
                        {
                            array[j * n_comp + i] = jac_coeffs(i, j);
                        }
                    }
                }
                MatDenseRestoreArray(B, &array);

                MatAssemblyBegin(B, MAT_FINAL_ASSEMBLY);
                MatAssemblyEnd(B, MAT_FINAL_ASSEMBLY);
                if (jac != B)
                {
                    MatAssemblyBegin(jac, MAT_FINAL_ASSEMBLY);
                    MatAssemblyEnd(jac, MAT_FINAL_ASSEMBLY);
                }

                // MatView(B, PETSC_VIEWER_STDOUT_(PETSC_COMM_SELF));
                // std::cout << std::endl;
                return PETSC_SUCCESS;
            }

          protected:

            void solve_system(SNES snes, Vec& b, Vec& x)
            {
                // Solve the system
                SNESSolve(snes, b, x);

                SNESConvergedReason reason_code;
                SNESGetConvergedReason(snes, &reason_code);
                if (reason_code < 0)
                {
                    using namespace std::string_literals;
                    const char* reason_text;
                    SNESGetConvergedReasonString(snes, &reason_text);
                    throw std::runtime_error("Divergence of the non-linear solver ("s + reason_text + ")");
                }
                // VecView(x, PETSC_VIEWER_STDOUT_(PETSC_COMM_SELF)); std::cout << std::endl;
            }

          public:

            void solve(field_t& unknown, field_t& rhs)
            {
                set_unknown(unknown);
                solve(rhs);
            }
        };

    } // end namespace petsc
} // end namespace samurai
