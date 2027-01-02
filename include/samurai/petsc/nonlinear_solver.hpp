// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once
#include "fv/cell_based_scheme_assembly.hpp"
#include "fv/flux_based_scheme_assembly.hpp"
#include "fv/operator_sum_assembly.hpp"
#include "utils.hpp"
#include <petsc.h>

#include <functional>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace samurai
{
    namespace petsc
    {
        template <class Assembly>
        class NonLinearSolverBase
        {
            using scheme_t = typename Assembly::scheme_t;

            static constexpr bool is_block_solver = IsBlockOperator<scheme_t>;

            using output_field_t = typename scheme_t::output_field_t;

            // Helper to conditionally access output_field_no_ref_t only when it exists
            template <class Scheme, bool is_block>
            struct worker_output_field_type_helper
            {
                using type = output_field_t;
            };

            template <class Scheme>
            struct worker_output_field_type_helper<Scheme, true>
            {
                using type = typename Scheme::output_field_no_ref_t;
            };

            // If not a block solver, worker_output_field_t = output_field_t
            using worker_output_field_t = typename worker_output_field_type_helper<scheme_t, is_block_solver>::type;

          protected:

            // Held through a pointer: the assemblies have no move operations (a move falls back to a copy, which can throw and
            // shares the numbering they own), so the move assignment hands the pointer over instead.
            std::unique_ptr<Assembly> m_assembly;
            SNES m_snes                       = nullptr;
            Mat m_J                           = nullptr;
            bool m_is_set_up                  = false;
            bool m_reuse_allocated_matrix     = false;
            bool m_stop_program_on_divergence = true;

            worker_output_field_t m_worker_output_field;

            // Context given to the PETSc callbacks: it points to this solver and follows the SNES when the solver is moved, so the
            // callbacks of a set-up SNES always reach the solver that owns it.
            std::unique_ptr<NonLinearSolverBase*> m_petsc_context = std::make_unique<NonLinearSolverBase*>(this);

          public:

            // User callback to configure the solver
            std::function<void(SNES&, KSP&, PC&)> configure                                = nullptr;
            std::function<void(SNES&, KSP&, PC&, Mat&)> after_matrix_assembly              = nullptr;
            std::function<void(PetscInt, PetscReal, const worker_output_field_t&)> monitor = nullptr;

            explicit NonLinearSolverBase(const scheme_t& scheme)
                : m_assembly(std::make_unique<Assembly>(scheme))
            {
                SNESCreate(PETSC_COMM_WORLD, &m_snes);
            }

            virtual ~NonLinearSolverBase()
            {
                _destroy_petsc_objects();
            }

          private:

            void _destroy_petsc_objects() noexcept
            {
                if (m_J)
                {
                    MatDestroy(&m_J);
                    m_J                      = nullptr;
                    m_reuse_allocated_matrix = false;
                }
                if (m_snes)
                {
                    SNESDestroy(&m_snes);
                    m_snes = nullptr;
                }
            }

          public:

            virtual void destroy_petsc_objects()
            {
                _destroy_petsc_objects();
            }

            // The solver owns its PETSc objects: a copy would share them and destroy them twice.
            NonLinearSolverBase(const NonLinearSolverBase&)            = delete;
            NonLinearSolverBase& operator=(const NonLinearSolverBase&) = delete;

            // The PETSc objects, the assembly and the PETSc context change hands as pointers, and the PETSc destroy functions
            // report errors through their return code: nothing here can throw.
            NonLinearSolverBase& operator=(NonLinearSolverBase&& other) noexcept
            {
                static_assert(std::is_nothrow_move_assignable_v<worker_output_field_t>,
                              "the move assignment of the worker field must not throw");
                static_assert(std::is_nothrow_move_assignable_v<decltype(configure)>
                                  && std::is_nothrow_move_assignable_v<decltype(after_matrix_assembly)>
                                  && std::is_nothrow_move_assignable_v<decltype(monitor)>,
                              "the move assignment of the user callbacks must not throw");
                if (this != &other)
                {
                    // Non-virtual on purpose: the derived classes move-assign their own PETSc objects.
                    _destroy_petsc_objects();
                    // 'other' gets the assembly and the PETSc context of this solver, so that it stays usable after a reset().
                    m_assembly.swap(other.m_assembly);
                    m_petsc_context.swap(other.m_petsc_context);
                    *m_petsc_context             = this;
                    *other.m_petsc_context       = &other;
                    m_snes                       = std::exchange(other.m_snes, nullptr);
                    m_J                          = std::exchange(other.m_J, nullptr);
                    m_is_set_up                  = std::exchange(other.m_is_set_up, false);
                    m_reuse_allocated_matrix     = std::exchange(other.m_reuse_allocated_matrix, false);
                    m_stop_program_on_divergence = other.m_stop_program_on_divergence;
                    m_worker_output_field        = std::move(other.m_worker_output_field);
                    configure                    = std::move(other.configure);
                    after_matrix_assembly        = std::move(other.after_matrix_assembly);
                    monitor                      = std::move(other.monitor);
                }
                return *this;
            }

            SNES& Snes()
            {
                return m_snes;
            }

            bool is_set_up()
            {
                return m_is_set_up;
            }

            auto& assembly()
            {
                return *m_assembly;
            }

            auto& scheme()
            {
                return assembly().scheme();
            }

            void stop_program_on_divergence(bool value)
            {
                m_stop_program_on_divergence = value;
            }

          protected:

            virtual void default_solver_configuration()
            {
            }

          public:

            virtual void setup()
            {
                if (is_set_up())
                {
                    return;
                }

                if (assembly().undefined_unknown())
                {
                    throw std::runtime_error("Undefined unknown(s) for this non-linear system. Please set the unknowns using the instruction "
                                             "'[solver].set_unknown(u);' or '[solver].set_unknowns(u1, u2...);'.");
                }

                // Non-linear function
                SNESSetFunction(m_snes, nullptr, PETSC_nonlinear_function, m_petsc_context.get());

                // Jacobian matrix
                if (!m_reuse_allocated_matrix)
                {
                    assembly().create_matrix(m_J);
                }

                // Jacobian function
                SNESSetJacobian(m_snes, m_J, m_J, PETSC_jacobian_function, m_petsc_context.get());

                // Sends the successive residuals to the user if he monitors the convergence
                if (monitor)
                {
                    SNESMonitorSet(m_snes, PETSC_monitor, m_petsc_context.get(), nullptr);
                }

                KSP ksp;
                PC pc;
                SNESGetKSP(m_snes, &ksp);
                KSPGetPC(ksp, &pc);
                if (configure)
                {
                    configure(m_snes, ksp, pc);
                }
                SNESSetFromOptions(m_snes);

                m_is_set_up = true;
            }

          private:

            static PetscErrorCode PETSC_nonlinear_function(SNES /*snes*/, Vec x, Vec f, void* ctx)
            {
                times::timers.stop("nonlinear system solve");

                auto self      = *static_cast<NonLinearSolverBase**>(ctx); // the solver that owns the SNES
                auto& assembly = self->assembly();

                if constexpr (!is_block_solver)
                {
                    // Ideally, we would like to wrap a field structure around the data of the Petsc vectors x and f,
                    // but we don't have such a Field constructor.
                    // So, instead, we use worker fields and copy the data.
                    auto& x_field = assembly.unknown();          // for x, we reuse the unknown field
                    auto& f_field = self->m_worker_output_field; // for f, we use an actual worker field

                    assembly.copy_unknown(x, x_field);

                    // Apply explicit scheme: f = scheme(x)
                    f_field.fill(0); // initialize to zero because we accumulate the results
                    self->scheme().apply(f_field, x_field);

                    // Copy the result into the Petsc vector f
                    assembly.copy_rhs(f_field, f);
                    // Set to zero the right-hand side of the ghost equations and apply BCs attached to the unknown field
                    self->prepare_rhs(x, f);
                }
                else
                {
                    assembly.update_unknowns(x);                  // for x, we reuse the unknown fields
                    auto& f_fields = self->m_worker_output_field; // for f, we use an actual worker field, which is a tuple of fields

                    // Apply explicit scheme: f = scheme(x)
                    for_each(f_fields,
                             [](auto& f_field)
                             {
                                 f_field.fill(0); // initialize to zero because we accumulate the results
                             });

                    auto unknown_tuple = assembly.unknown(); // tuple containing references to the unknown fields
                    assembly.block_operator().apply(f_fields, unknown_tuple);

                    // Copy the result into the Petsc vector f
                    assembly.copy_rhs(f_fields, f);
                    // Set to zero the right-hand side of the ghost equations and apply BCs attached to the unknown field
                    self->prepare_rhs(x, f);
                }

#ifdef SAMURAI_CHECK_NAN
                assert(check_nan_or_inf(f));
#endif
                times::timers.start("nonlinear system solve");
                return PETSC_SUCCESS;
            }

            static PetscErrorCode PETSC_jacobian_function(SNES snes, Vec x, Mat jac, Mat B, void* ctx)
            {
                times::timers.stop("nonlinear system solve");

                // Here, jac = B = this.m_J

                auto self      = *static_cast<NonLinearSolverBase**>(ctx); // the solver that owns the SNES
                auto& assembly = self->assembly();

                // Ideally, we would like to wrap a field structure around the data of the Petsc vector x,
                // but we don't have such a Field constructor.
                // So, instead, we reuse the unknown field and copy the data.
                if constexpr (!is_block_solver)
                {
                    assembly.copy_unknown(x, assembly.unknown());
                }
                else
                {
                    assembly.update_unknowns(x);
                }

                // Assembly of the Jacobian matrix.
                // In this case, jac = B, but Petsc recommends we assemble B for more general cases.
                MatZeroEntries(B);
                assembly.assemble_matrix(B);
                PetscObjectSetName(reinterpret_cast<PetscObject>(B), "Jacobian");
                if (jac != B)
                {
                    MatAssemblyBegin(jac, MAT_FINAL_ASSEMBLY);
                    MatAssemblyEnd(jac, MAT_FINAL_ASSEMBLY);
                }

                if (self->after_matrix_assembly)
                {
                    KSP ksp;
                    PC pc;
                    SNESGetKSP(snes, &ksp);
                    KSPGetPC(ksp, &pc);
                    self->after_matrix_assembly(snes, ksp, pc, B);
                }

                // MatView(B, PETSC_VIEWER_STDOUT_(PETSC_COMM_WORLD));
                // std::cout << std::endl;

                times::timers.start("nonlinear system solve");
                return PETSC_SUCCESS;
            }

            static PetscErrorCode PETSC_monitor(SNES snes, PetscInt it, PetscReal rnorm, void* ctx)
            {
                Vec r;
                SNESGetFunction(snes, &r, NULL, NULL);

                auto self      = *static_cast<NonLinearSolverBase**>(ctx); // the solver that owns the SNES
                auto& assembly = self->assembly();

                auto& r_field = self->m_worker_output_field;
                assembly.copy_rhs(r, r_field);
                assert(self->monitor);
                self->monitor(it, rnorm, r_field);

                return PETSC_SUCCESS;
            }

          protected:

            void prepare_rhs(Vec& /* x */, Vec& b)
            {
                // assembly().copy_values_for_all_ghosts(x, b);
                assembly().set_0_for_all_ghosts(b);
                // Update the right-hand side with the boundary conditions stored in the solution field
                assembly().enforce_bc(b);
                // Set to zero the right-hand side of the ghost equations
                // assembly().enforce_projection_prediction(b);
                // Set to zero the right-hand side of the useless ghosts' equations
                // assembly().set_0_for_useless_ghosts(b);

                // VecView(b, PETSC_VIEWER_STDOUT_(PETSC_COMM_WORLD));
                // std::cout << std::endl;
                // assert(check_nan_or_inf(b));
            }

            SNESConvergedReason solve_system(Vec& x, const Vec& b)
            {
#ifdef SAMURAI_CHECK_NAN
                assert(check_nan_or_inf(x));
                assert(check_nan_or_inf(b));
#endif
                // Solve the system
                times::timers.start("nonlinear system solve");
                SNESSolve(m_snes, b, x);
                times::timers.stop("nonlinear system solve");

                SNESConvergedReason reason_code;
                SNESGetConvergedReason(m_snes, &reason_code);
                if (reason_code < 0 && m_stop_program_on_divergence)
                {
                    using namespace std::string_literals;
                    const char* reason_text;
                    SNESGetConvergedReasonString(m_snes, &reason_text);
                    throw std::runtime_error("Divergence of the non-linear solver ("s + reason_text + ")");
                }
                // VecView(x, PETSC_VIEWER_STDOUT_(PETSC_COMM_WORLD)); std::cout << std::endl;
                return reason_code;
            }

          public:

            int iterations()
            {
                PetscInt n_iterations;
                SNESGetIterationNumber(m_snes, &n_iterations);
                return n_iterations;
            }

            virtual void reset()
            {
                destroy_petsc_objects();
                SNESCreate(PETSC_COMM_WORLD, &m_snes);
                m_assembly->is_set_up(false);
                m_is_set_up = false;
                default_solver_configuration();
            }

            void set_scheme(const scheme_t& s)
            {
                m_assembly->set_scheme(s);
                if (m_snes)
                {
                    SNESDestroy(&m_snes);
                    SNESCreate(PETSC_COMM_WORLD, &m_snes);
                }
                default_solver_configuration();
                m_is_set_up              = false;
                m_reuse_allocated_matrix = m_J != nullptr;
            }
        };

        template <class Scheme>
        class NonLinearSolver : public NonLinearSolverBase<Assembly<Scheme>>
        {
            using base_class = NonLinearSolverBase<Assembly<Scheme>>;

          public:

            using scheme_t       = Scheme;
            using input_field_t  = typename scheme_t::input_field_t;
            using output_field_t = typename scheme_t::output_field_t;
            using Mesh           = typename input_field_t::mesh_t;

            using base_class::assembly;
            using base_class::m_is_set_up;
            using base_class::m_J;
            using base_class::m_worker_output_field;

            explicit NonLinearSolver(const scheme_t& scheme)
                : base_class(scheme)
            {
            }

            void set_unknown(input_field_t& unknown)
            {
                assembly().set_unknown(unknown);
            }

            SNESConvergedReason solve(output_field_t& rhs)
            {
                m_worker_output_field = output_field_t("worker_output", rhs.mesh());

                if (!m_is_set_up)
                {
                    this->setup();
                }

                Vec b = assembly().create_rhs_vector(rhs);
                Vec x = assembly().create_solution_vector(assembly().unknown());

                this->prepare_rhs(x, b);

                SNESConvergedReason reason_code = this->solve_system(x, b);

#ifdef SAMURAI_WITH_MPI
                assembly().copy_unknown(x, assembly().unknown());
#endif
                VecDestroy(&b);
                VecDestroy(&x);
                return reason_code;
            }

            void solve(input_field_t& unknown, output_field_t& rhs)
            {
                set_unknown(unknown);
                solve(rhs);
            }
        };

    } // end namespace petsc
} // end namespace samurai
