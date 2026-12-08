// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The flux tables with the fluxes at finer levels on WENO5 (a stencil of 6 cells) with Dirichlet conditions: the result
// of the traversal of the interfaces, for a scalar and a vector field. Apart from test_flux_tables_finer_level.cpp to
// bound the memory a translation unit needs to compile.

#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include "flux_table_test_utils.hpp"

namespace samurai
{
    using namespace test;

    namespace
    {
        // WENO5 on the field that `make_field` gives, whose ghosts are filled by its boundary conditions through the ghost
        // update the scheme runs itself, with the tables against the legacy traversal. Each evaluation gets a field of its own.
        template <class MakeField>
        void expect_weno5_same_as_legacy(MakeField&& make_field, int finer_level_flux)
        {
            auto run = [&](bool use_tables)
            {
                auto u                    = make_field();
                using Field               = std::decay_t<decltype(u)>;
                auto scheme               = make_convection_weno5<Field>();
                scheme.finer_level_flux() = finer_level_flux;
                scheme.use_flux_tables(use_tables);
                auto result = scheme(u);
                if (use_tables)
                {
                    expect_tables_used(scheme);
                }
                return std::vector<double>(result.data(), result.data() + result.array().size());
            };
            expect_same_as_legacy(run(true), run(false));
        }
    }

    // WENO5 (a stencil of 6 cells) on a scalar field and on a vector field, with Dirichlet conditions
    TEST(flux_tables_finer_level, weno5_with_dirichlet_conditions)
    {
        with_box_mesh(3,
                      [&](auto& mesh)
                      {
                          auto make_scalar = [&]()
                          {
                              auto u = make_scalar_field<double>("u", mesh);
                              for_each_cell(mesh,
                                            [&](const auto& cell)
                                            {
                                                u[cell] = std::tanh(20 * (cell.center(0) - 0.4)) + 0.3 * std::sin(5 * cell.center(1));
                                            });
                              make_bc<Dirichlet<3>>(u, 0.2);
                              return u;
                          };
                          auto make_vector = [&]()
                          {
                              auto v = make_vector_field<double, 2>("v", mesh);
                              for_each_cell(mesh,
                                            [&](const auto& cell)
                                            {
                                                const double x = cell.center(0);
                                                const double y = cell.center(1);
                                                v[cell](0)     = 1. + 0.5 * std::cos(3 * x * y);
                                                v[cell](1)     = std::tanh(15 * (y - 0.6)) - 0.2 * x;
                                            });
                              make_bc<Dirichlet<3>>(v,
                                                    [](const auto&, const auto&, const auto& coords)
                                                    {
                                                        return xt::xtensor_fixed<double, xt::xshape<2>>{0.5 + coords[0], 0.3 - coords[1]};
                                                    });
                              return v;
                          };
                          for (const int finer_level_flux : finer_level_settings)
                          {
                              SCOPED_TRACE(testing::Message() << "finer_level_flux " << finer_level_flux);
                              expect_weno5_same_as_legacy(make_scalar, finer_level_flux);
                              expect_weno5_same_as_legacy(make_vector, finer_level_flux);
                          }
                      });
    }
}
