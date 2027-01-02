// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

// #define ENABLE_MG
#include "fv/cell_based_scheme_assembly.hpp"
#include "fv/flux_based_scheme_assembly.hpp"
#include "fv/operator_sum_assembly.hpp"
#ifdef ENABLE_MG
#include "multigrid/petsc/GeometricMultigrid.hpp"
#else
#include "utils.hpp"
#endif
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
        class LinearSolverBase
        {
            using scheme_t = typename Assembly::scheme_t;

          protected:

            // Held through a pointer: the assemblies have no move operations (a move falls back to a copy, which can throw and
            // shares the numbering they own), so the move assignment hands the pointer over instead.
            std::unique_ptr<Assembly> m_assembly;
            KSP m_ksp                     = nullptr;
            Mat m_A                       = nullptr;
            bool m_is_set_up              = false;
            bool m_reuse_allocated_matrix = false;

          public:

            // User callbacks to configure the solver
            std::function<void(KSP&, PC&)> configure                   = nullptr;
            std::function<void(KSP&, PC&, Mat&)> after_matrix_assembly = nullptr;
            std::function<void(KSP&, PC&, Mat&)> after_setup           = nullptr;

            explicit LinearSolverBase(const scheme_t& scheme)
                : m_assembly(std::make_unique<Assembly>(scheme))
            {
                KSPCreate(PETSC_COMM_WORLD, &m_ksp);
            }

            virtual ~LinearSolverBase()
            {
                _destroy_petsc_objects();
            }

          private:

            void _destroy_petsc_objects() noexcept
            {
                if (m_A)
                {
                    MatDestroy(&m_A);
                    m_A                      = nullptr;
                    m_reuse_allocated_matrix = false;
                }
                if (m_ksp)
                {
                    KSPDestroy(&m_ksp);
                    m_ksp = nullptr;
                }
            }

          public:

            virtual void destroy_petsc_objects()
            {
                _destroy_petsc_objects();
            }

            // The solver owns its PETSc objects: a copy would share them and destroy them twice.
            LinearSolverBase(const LinearSolverBase&)            = delete;
            LinearSolverBase& operator=(const LinearSolverBase&) = delete;

            // The PETSc objects and the assembly change hands as pointers, and the PETSc destroy functions report errors through
            // their return code: nothing here can throw.
            LinearSolverBase& operator=(LinearSolverBase&& other) noexcept
            {
                static_assert(std::is_nothrow_move_assignable_v<decltype(configure)>
                                  && std::is_nothrow_move_assignable_v<decltype(after_matrix_assembly)>
                                  && std::is_nothrow_move_assignable_v<decltype(after_setup)>,
                              "the move assignment of the user callbacks must not throw");
                if (this != &other)
                {
                    // Non-virtual on purpose: the derived classes move-assign their own PETSc objects.
                    _destroy_petsc_objects();
                    // 'other' gets the assembly of this solver, so that it stays usable after a reset().
                    m_assembly.swap(other.m_assembly);
                    m_ksp                    = std::exchange(other.m_ksp, nullptr);
                    m_A                      = std::exchange(other.m_A, nullptr);
                    m_is_set_up              = std::exchange(other.m_is_set_up, false);
                    m_reuse_allocated_matrix = std::exchange(other.m_reuse_allocated_matrix, false);
                    configure                = std::move(other.configure);
                    after_matrix_assembly    = std::move(other.after_matrix_assembly);
                    after_setup              = std::move(other.after_setup);
                }
                return *this;
            }

            KSP& Ksp()
            {
                return m_ksp;
            }

            bool is_set_up()
            {
                return m_is_set_up;
            }

            auto& assembly()
            {
                return *m_assembly;
            }

          protected:

            virtual void default_solver_configuration()
            {
            }

          public:

            void assemble_matrix()
            {
                if (assembly().undefined_unknown())
                {
                    throw std::runtime_error("Undefined unknown(s) for this linear system. Please set the unknowns using the instruction "
                                             "'[solver].set_unknown(u);' or '[solver].set_unknowns(u1, u2...);'.");
                }

                if (m_reuse_allocated_matrix)
                {
                    MatZeroEntries(m_A);
                }
                else
                {
                    assembly().create_matrix(m_A);
                }
                assembly().assemble_matrix(m_A);

                PetscObjectSetName(reinterpret_cast<PetscObject>(m_A), "A");
            }

            virtual void setup()
            {
                if (is_set_up())
                {
                    return;
                }

                PC pc;
                KSPGetPC(m_ksp, &pc);
                if (configure)
                {
                    configure(m_ksp, pc);
                }
                KSPSetFromOptions(m_ksp);

                assemble_matrix();

                // PetscBool is_symmetric;
                // MatIsSymmetric(m_A, 0, &is_symmetric);

                KSPSetOperators(m_ksp, m_A, m_A);
                if (after_matrix_assembly)
                {
                    after_matrix_assembly(m_ksp, pc, m_A);
                }

                times::timers.start("solver setup");
                PetscErrorCode err = KSPSetUp(m_ksp);
                times::timers.stop("solver setup");

                if (err != PETSC_SUCCESS)
                {
                    throw std::runtime_error("The setup of the solver failed!");
                }

                if (after_setup)
                {
                    after_setup(m_ksp, pc, m_A);
                }
                m_is_set_up = true;
            }

          protected:

            void prepare_rhs_and_solve(Vec& b, Vec& x)
            {
                times::timers.start("system solve");

                assembly().set_0_for_all_ghosts(b);
                // Update the right-hand side with the boundary conditions stored in the solution field
                assembly().enforce_bc(b);
                // // Set to zero the right-hand side of the ghost equations
                // assembly().enforce_projection_prediction(b);
                // // Set to zero the right-hand side of the useless ghosts' equations
                // assembly().set_0_for_useless_ghosts(b);
                // VecView(b, PETSC_VIEWER_STDOUT_(PETSC_COMM_SELF)); std::cout << std::endl;
                // assert(check_nan_or_inf(b));

                // VecView(b, PETSC_VIEWER_STDOUT_WORLD);
                // std::cout << std::endl;

                MatNullSpace ns = NULL;
                MatGetNullSpace(m_A, &ns);
                if (ns)
                {
                    /* remove nullspace components from b (in place) so b \in Range(A) */
                    MatNullSpaceRemove(ns, b);
                }

                times::timers.stop("system solve");

                solve_system(b, x);
            }

            void solve_system(Vec& b, Vec& x)
            {
                times::timers.start("system solve");

                //  Solve the system
                KSPSolve(m_ksp, b, x);

                times::timers.stop("system solve");

                KSPConvergedReason reason_code;
                KSPGetConvergedReason(m_ksp, &reason_code);
                if (reason_code < 0)
                {
                    using namespace std::string_literals;
                    const char* reason_text;
                    KSPGetConvergedReasonString(m_ksp, &reason_text);
                    throw std::runtime_error("Divergence of the solver ("s + reason_text + ")");
                }
                // VecView(x, PETSC_VIEWER_STDOUT_(PETSC_COMM_SELF)); std::cout << std::endl;
            }

          public:

            int iterations()
            {
                PetscInt n_iterations;
                KSPGetIterationNumber(m_ksp, &n_iterations);
                return n_iterations;
            }

            virtual void reset()
            {
                destroy_petsc_objects();
                KSPCreate(PETSC_COMM_WORLD, &m_ksp);
                m_assembly->is_set_up(false);
                m_is_set_up = false;
                default_solver_configuration();
            }

            void set_scheme(const scheme_t& s)
            {
                m_assembly->set_scheme(s);
                if (m_ksp)
                {
                    KSPDestroy(&m_ksp);
                    KSPCreate(PETSC_COMM_WORLD, &m_ksp);
                }
                default_solver_configuration();
                m_is_set_up              = false;
                m_reuse_allocated_matrix = true;
            }
        };

        template <class Scheme>
        class LinearSolver : public LinearSolverBase<Assembly<Scheme>>
        {
            using base_class = LinearSolverBase<Assembly<Scheme>>;
            using scheme_t   = Scheme;
            using Field      = typename scheme_t::field_t;
            using Mesh       = typename Field::mesh_t;

            using base_class::assembly;
            using base_class::m_A;
            using base_class::m_is_set_up;
            using base_class::m_ksp;

          private:

            bool m_use_samurai_mg = false;
#ifdef ENABLE_MG
            GeometricMultigrid<Assembly<Scheme>> _samurai_mg;
#endif

          public:

            explicit LinearSolver(const scheme_t& scheme)
                : base_class(scheme)
            {
                //_default_solver_configuration();
            }

#ifdef ENABLE_MG
            void destroy_petsc_objects() override
            {
                base_class::destroy_petsc_objects();
                _samurai_mg.destroy_petsc_objects();
            }
#endif

          protected:

            void default_solver_configuration() override
            {
#ifdef ENABLE_MG
                KSP user_ksp;
                KSPCreate(PETSC_COMM_WORLD, &user_ksp);
                KSPSetFromOptions(user_ksp);
                PC user_pc;
                KSPGetPC(user_ksp, &user_pc);
                PCType user_pc_type;
                PCGetType(user_pc, &user_pc_type);

                m_use_samurai_mg = strcmp(user_pc_type, PCMG) == 0;
                KSPDestroy(&user_ksp);
#endif
                KSPSetFromOptions(m_ksp);
#ifdef ENABLE_MG
                if (m_use_samurai_mg)
                {
                    if constexpr (Mesh::dim > 2)
                    {
                        throw std::runtime_error("Samurai Multigrid is not implemented for dim > 2.");
                    }
                    _samurai_mg = GeometricMultigrid(assembly(), assembly().mesh());
                    _samurai_mg.apply_as_pc(m_ksp);
                }
#endif
            }

          public:

            void set_unknown(Field& unknown)
            {
                assembly().set_unknown(unknown);
            }

#ifdef ENABLE_MG
            void setup() override
            {
                if (m_is_set_up)
                {
                    return;
                }

                if (assembly().undefined_unknown())
                {
                    throw std::runtime_error(
                        "Undefined unknown for this linear system. Please set the unknown using the instruction '[solver].set_unknown(u);'.");
                }
                if (!m_use_samurai_mg)
                {
                    assembly().create_matrix(m_A);
                    assembly().assemble_matrix(m_A);
                    PetscObjectSetName(reinterpret_cast<PetscObject>(m_A), "A");

                    // PetscBool is_symmetric;
                    // MatIsSymmetric(m_A, 0, &is_symmetric);

                    KSPSetOperators(m_ksp, m_A, m_A);
                }

                times::timers.start("solver setup");
                KSPSetUp(m_ksp);
                times::timers.stop("solver setup");
                m_is_set_up = true;
            }
#endif

            void solve(const Field& rhs)
            {
                if (!m_is_set_up)
                {
                    this->setup();
                }

                Vec b = assembly().create_rhs_vector(rhs);
                Vec x = assembly().create_solution_vector(assembly().unknown());

                PetscObjectSetName(reinterpret_cast<PetscObject>(b), "b");

                this->prepare_rhs_and_solve(b, x);

#ifdef SAMURAI_WITH_MPI
                assembly().copy_unknown(x, assembly().unknown());
#endif
                VecDestroy(&b);
                VecDestroy(&x);
            }

            void solve(Field& unknown, const Field& rhs)
            {
                set_unknown(unknown);
                solve(rhs);
            }
        };

    } // end namespace petsc
} // end namespace samurai
