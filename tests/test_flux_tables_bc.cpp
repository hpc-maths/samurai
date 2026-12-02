// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// End to end: the schemes evaluated from the flux tables, with a std::function flux that opts in and with a flux kernel, against
// the legacy application, on a vector field whose ghosts are filled by real boundary conditions (non-constant Dirichlet and
// Neumann on two regions of the boundary) through the ghost update that the scheme runs itself, on an adapted mesh with level
// jumps, in both directions, with and without the fluxes through the boundary.
//
// What is compared, and how:
// - The std::function with tables against the legacy application: the flux function and the order in which the contributions
//   reach a cell are the same, so the values are equal bit for bit (the tables do not change the arithmetic). With OpenMP the
//   legacy application adds the contributions with atomic updates in an order of its own, and the comparison is to a round-off
//   tolerance (expect_same_as_legacy).
// - The flux kernel against the legacy application: the kernel is inlined in the loop over the faces, where the compiler may
//   contract a multiplication and an addition into a fused multiply-add and reorder the evaluation of the formula differently
//   than through the std::function, so the values agree to round-off only (relative tolerance 1e-11).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

#include <samurai/bc.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/schemes/fv.hpp>

#include "flux_table_test_utils.hpp"

namespace samurai
{
    using namespace test;

    namespace
    {
        // test_flux as a kernel
        template <std::size_t S, std::size_t n_comp>
        struct BcKernel
        {
            void operator()(std::size_t d, const std::array<const double*, S>& values, double h, double* flux) const
            {
                std::array<std::array<double, n_comp>, S> u;
                for (std::size_t s = 0; s < S; ++s)
                {
                    for (std::size_t c = 0; c < n_comp; ++c)
                    {
                        u[s][c] = values[s][c];
                    }
                }
                std::array<double, n_comp> result;
                test_flux<S, n_comp>(d, u, h, result);
                for (std::size_t c = 0; c < n_comp; ++c)
                {
                    flux[c] = result[c];
                }
            }
        };

        // A vector field with a smooth profile and boundary conditions of order `order`: a Dirichlet value that depends on the
        // position and on the component everywhere, and, at the first order, in the upper half of the boundary, a Neumann flux that
        // depends on the position and on the direction. Its ghosts are not up to date: the scheme updates them.
        template <std::size_t order, class Mesh>
        auto make_field_with_boundary_conditions(Mesh& mesh)
        {
            using Field = VectorField<Mesh, double, 2>;
            Field u("u", mesh);
            for_each_cell(mesh,
                          [&](const auto& cell)
                          {
                              const double x = cell.center(0);
                              const double y = cell.center(1);
                              u[cell](0)     = 1. + std::sin(3. * x) * std::cos(2. * y) + 0.5 * std::tanh(20. * (x - 0.4));
                              u[cell](1)     = 0.5 + 0.3 * x * y - 0.2 * std::cos(5. * (x + y));
                          });

            make_bc<Dirichlet<order>>(u,
                                      [](const auto& /* direction */, const auto& /* cell */, const auto& coords)
                                      {
                                          return xt::xtensor_fixed<double, xt::xshape<2>>{0.3 + 0.5 * coords[0] - 0.2 * coords[1],
                                                                                          0.7 * std::sin(4. * coords[0]) + 0.1 * coords[1]};
                                      });
            // The Neumann conditions only exist at the first order
            if constexpr (order == 1)
            {
                auto upper = [](const auto& x)
                {
                    return x[1] > 0.5;
                };
                make_bc<Neumann<order>>(u,
                                        [](const auto& direction, const auto& /* cell */, const auto& coords)
                                        {
                                            return xt::xtensor_fixed<double, xt::xshape<2>>{
                                                0.4 * static_cast<double>(direction[0]) + 0.3 * coords[1],
                                                -0.2 * static_cast<double>(direction[1]) * coords[0]};
                                        })
                    ->on(upper);
            }
            return u;
        }

        double max_relative_difference(const std::vector<double>& a, const std::vector<double>& b)
        {
            EXPECT_EQ(a.size(), b.size());
            double scale = 0;
            double diff  = 0;
            for (std::size_t k = 0; k < a.size() && k < b.size(); ++k)
            {
                scale = std::max(scale, std::abs(b[k]));
                diff  = std::max(diff, std::abs(a[k] - b[k]));
            }
            return diff / std::max(scale, 1e-300);
        }

        template <std::size_t order, class Mesh>
        void expect_tables_same_as_legacy(Mesh& mesh, bool include_boundary_fluxes)
        {
            constexpr std::size_t S = 2 * order;
            using Field             = VectorField<Mesh, double, 2>;
            using cfg               = FluxConfig<SchemeType::NonLinear, S, Field, Field>;

            // the mesh has level jumps
            EXPECT_LT(mesh[Mesh::mesh_id_t::cells].min_level(), mesh[Mesh::mesh_id_t::cells].max_level());

            // each evaluation gets a field of its own, so that each one runs the ghost update and the boundary conditions
            auto run = [&](auto&& scheme)
            {
                scheme.include_boundary_fluxes(include_boundary_fluxes);
                auto u = make_field_with_boundary_conditions<order>(mesh);
                EXPECT_FALSE(u.ghosts_updated());
                auto v = scheme(u);
                return std::vector<double>(v.data(), v.data() + v.array().size());
            };

            const auto legacy = run(make_test_scheme<Field, S>());

            auto tables = make_test_scheme<Field, S>();
            tables.use_flux_tables();
            const auto with_tables = run(std::move(tables));
            expect_same_as_legacy(with_tables, legacy);

            auto typed             = make_flux_based_scheme<cfg>(BcKernel<S, 2>{});
            const auto with_kernel = run(std::move(typed));
            EXPECT_LT(max_relative_difference(with_kernel, legacy), 1e-11);

            // the tables were used, not the legacy path, and the boundary fluxes change the result
            auto check = make_test_scheme<Field, S>();
            check.use_flux_tables();
            check.include_boundary_fluxes(include_boundary_fluxes);
            auto u = make_field_with_boundary_conditions<order>(mesh);
            auto v = check(u);
            for (std::size_t d = 0; d < 2; ++d)
            {
                EXPECT_TRUE(check.flux_tables_report(d).used) << "direction " << d;
            }
            const auto other = [&]()
            {
                auto scheme = make_test_scheme<Field, S>();
                scheme.include_boundary_fluxes(!include_boundary_fluxes);
                auto w = make_field_with_boundary_conditions<order>(mesh);
                auto r = scheme(w);
                return std::vector<double>(r.data(), r.data() + r.array().size());
            }();
            EXPECT_GT(max_relative_difference(other, legacy), 1e-6);
        }
    }

    TEST(flux_tables_bc, stencil_of_two_cells)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          expect_tables_same_as_legacy<1>(mesh, true);
                          expect_tables_same_as_legacy<1>(mesh, false);
                      });
    }

    TEST(flux_tables_bc, stencil_of_four_cells)
    {
        with_box_mesh(2,
                      [&](auto& mesh)
                      {
                          expect_tables_same_as_legacy<2>(mesh, true);
                          expect_tables_same_as_legacy<2>(mesh, false);
                      });
    }
}
