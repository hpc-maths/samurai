// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The ghosts beyond a corner of a periodic domain that the multiresolution adaptation reads.
//
// The periodic ghosts are copied one direction after the other: the ghost beyond a periodic face and
// another face is the image of a ghost beyond the other face only. The reference must hold that ghost
// too, or nothing fills the one beyond the corner and a detail reads whatever the memory holds.

#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

#include <samurai/algorithm/update.hpp>
#include <samurai/bc.hpp>
#include <samurai/box.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/mr/operators.hpp>

#include "test_common.hpp"

namespace samurai
{
    namespace
    {
        // The unit box adapted to the indicator of the cells within `half_width` of `centre`.
        template <std::size_t dim>
        auto mesh_around_a_square(const std::array<bool, dim>& periodic, double centre_x, double centre_y, double half_width)
        {
            xt::xtensor_fixed<double, xt::xshape<dim>> min_corner;
            min_corner.fill(0.);
            auto config = mesh_config<dim>().min_level(1).max_level(dim == 2 ? 6 : 5).periodic(periodic).disable_args_parse();
            auto mesh   = mra::make_mesh(Box<double, dim>(min_corner, min_corner + 1.), config);
            auto u      = make_scalar_field<double>("u", mesh);
            for_each_cell(mesh,
                          [&](const auto& cell)
                          {
                              const auto x = cell.center();
                              u[cell]      = std::abs(x[0] - centre_x) < half_width && std::abs(x[1] - centre_y) < half_width ? 1. : 0.;
                          });
            make_bc<Dirichlet<1>>(u, 0.);
            auto mra_config = samurai::mra_config().epsilon(1e-3);
            make_MRAdapt(u)(mra_config);
            return mesh;
        }

        // The number of details of the cells above the min level, and of their parents, that read a ghost
        // that the ghost update leaves unfilled: every ghost holds NaN before the update.
        template <class Mesh>
        std::size_t nb_details_reading_unfilled_ghosts(Mesh& mesh)
        {
            using mesh_id_t = typename Mesh::mesh_id_t;

            auto u = make_scalar_field<double>("u", mesh);
            u.fill(std::nan(""));
            for_each_cell(mesh,
                          [&](const auto& cell)
                          {
                              u[cell] = 1.;
                          });
            make_bc<Dirichlet<1>>(u, 1.);
            update_ghost_mr(u);

            auto detail = make_scalar_field<double>("detail", mesh);
            detail.fill(0.);
            const std::size_t min_level = mesh.min_level();
            for (std::size_t level = min_level > 0 ? min_level - 1 : 0; level < mesh.max_level(); ++level)
            {
                ghosts_below_cells(mesh, level).apply_op(compute_detail(detail, u));
            }

            std::size_t nb_nan = 0;
            auto count_nan     = [&](std::size_t level, auto&& cells)
            {
                cells(
                    [&](const auto& i, const auto& index)
                    {
                        for (const double value : detail(level, i, index))
                        {
                            nb_nan += std::isnan(value) ? 1 : 0;
                        }
                    });
            };
            for (std::size_t level = min_level + 1; level <= mesh.max_level(); ++level)
            {
                count_nan(level, self(mesh[mesh_id_t::cells][level]));
                count_nan(level - 1, intersection(mesh[mesh_id_t::cells][level], mesh[mesh_id_t::all_cells][level - 1]).on(level - 1));
            }
            return nb_nan;
        }

        template <std::size_t dim>
        void check_squares(const std::vector<std::array<bool, dim>>& periodicities)
        {
            for (const auto& periodic : periodicities)
            {
                for (double half_width : {0.25, 0.1, 0.07})
                {
                    for (double x : {0.05, 0.2, 0.3})
                    {
                        for (double y : {0.05, 0.1, 0.3})
                        {
                            auto mesh = mesh_around_a_square<dim>(periodic, x, y, half_width);
                            EXPECT_EQ(nb_details_reading_unfilled_ghosts(mesh), 0)
                                << "periodic " << periodic[0] << " " << periodic[1] << ", square centred at (" << x << ", " << y
                                << "), half width " << half_width;
                        }
                    }
                }
            }
        }
    }

    TEST(mr_periodic_corner_ghosts, details_read_filled_ghosts_2d)
    {
        check_squares<2>({
            {true,  true },
            {true,  false},
            {false, true }
        });
    }

    TEST(mr_periodic_corner_ghosts, details_read_filled_ghosts_3d)
    {
        check_squares<3>({
            {true, true,  true },
            {true, false, false}
        });
    }
}
