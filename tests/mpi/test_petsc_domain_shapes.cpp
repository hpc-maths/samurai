// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// Implicit diffusion assembled with PETSc on several ranks, on a domain with a hole and on a box
// built from cells.
//
// At a corner of a hole, a ghost lies beyond the faces of two boundary cells, which can be on two
// ranks, and the PETSc assembly does not give it one owner: it refuses a domain that is not a box
// on several ranks. A box built from a list of cells, for which is_box() is false, is accepted:
// one backward Euler step of the heat equation with a homogeneous Dirichlet condition,
//
//   [Id + dt Diff] u^{n+1} = u^n,
//
// gives the same solution whatever the partition.

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include <samurai/mr/mesh.hpp>
#include <samurai/schemes/fv.hpp>

#include "mpi_test_utils.hpp"

namespace
{
    constexpr std::size_t dim = 2;
    using mesh_t              = samurai::MRMesh<samurai::mesh_config<dim>>;
    using key_t               = std::array<int, 3>; // level, i, j

    // The cells of level 4 of the square [0, 16)^2, without the hole [4, 12)^2 when `hole` is set.
    // The cell (i, j) is on rank owner(i, j).
    template <class Owner>
    mesh_t::cl_type square(Owner owner, bool hole)
    {
        boost::mpi::communicator world;
        mesh_t::cl_type cl;
        for (int j = 0; j < 16; ++j)
        {
            for (int i = 0; i < 16; ++i)
            {
                const bool in_hole = hole && i >= 4 && i < 12 && j >= 4 && j < 12;
                if (in_hole || owner(i, j) != world.rank())
                {
                    continue;
                }
                cl[4][{j}].add_interval({i, i + 1});
            }
        }
        return cl;
    }

    // The quarters of the square on the ranks, modulo their number: no rank is empty up to 4 ranks,
    // which the PETSc assembly does not support.
    int by_quarter(int i, int j)
    {
        boost::mpi::communicator world;
        return ((i >= 8 ? 1 : 0) + (j >= 8 ? 2 : 0)) % world.size();
    }

    // Blocks of 2 x 2 cells scattered over the ranks: the subdomains touch each other everywhere.
    int scattered(int i, int j)
    {
        boost::mpi::communicator world;
        return ((i / 2) * 5 + (j / 2) * 3) % world.size();
    }

    std::map<key_t, double> solve_heat_step(const mesh_t::cl_type& cl)
    {
        auto config = samurai::mesh_config<dim>().min_level(4).max_level(4).disable_args_parse();
        auto mesh   = samurai::mra::make_mesh(cl, config);
        using id_t  = typename decltype(mesh)::mesh_id_t;

        auto u    = samurai::make_scalar_field<double>("u",
                                                    mesh,
                                                    [](const auto& x)
                                                    {
                                                        return std::sin(3 * x[0]) * std::cos(2 * x[1]) + 1;
                                                    });
        auto unp1 = samurai::make_scalar_field<double>("unp1", mesh, 0.);
        samurai::make_bc<samurai::Dirichlet<1>>(u, 0.);
        samurai::make_bc<samurai::Dirichlet<1>>(unp1, 0.);

        const double dt = 0.5;
        auto diff       = samurai::make_diffusion_order2<decltype(u)>();
        auto id         = samurai::make_identity<decltype(u)>();
        auto scheme     = id + dt * diff;

        std::map<key_t, double> solution;
        auto solver = samurai::petsc::make_solver(scheme);
        solver.set_unknown(unp1);
        solver.configure = [](KSP& ksp, PC&)
        {
            KSPSetTolerances(ksp, 1e-13, 1e-15, PETSC_CURRENT, PETSC_CURRENT);
        };
        solver.solve(u);
        samurai::for_each_cell(
            mesh[id_t::cells],
            [&](const auto& cell)
            {
                solution[{static_cast<int>(cell.level), static_cast<int>(cell.indices[0]), static_cast<int>(cell.indices[1])}] = unp1[cell];
            });
        return solution;
    }

    // The values of every rank, gathered on every rank
    std::map<key_t, double> gathered(const std::map<key_t, double>& values)
    {
        std::vector<double> flat;
        for (const auto& [key, value] : values)
        {
            flat.insert(flat.end(), {static_cast<double>(key[0]), static_cast<double>(key[1]), static_cast<double>(key[2]), value});
        }
        boost::mpi::communicator world;
        std::vector<std::vector<double>> all;
        boost::mpi::all_gather(world, flat, all);
        std::map<key_t, double> result;
        for (const auto& part : all)
        {
            for (std::size_t k = 0; k < part.size(); k += 4)
            {
                result[{static_cast<int>(part[k]), static_cast<int>(part[k + 1]), static_cast<int>(part[k + 2])}] = part[k + 3];
            }
        }
        return result;
    }

    double max_difference(const std::map<key_t, double>& values, const std::map<key_t, double>& reference)
    {
        if (values.size() != reference.size())
        {
            return std::numeric_limits<double>::infinity();
        }
        double diff = 0;
        for (const auto& [key, value] : reference)
        {
            const auto it = values.find(key);
            if (it == values.end())
            {
                return std::numeric_limits<double>::infinity();
            }
            diff = std::max(diff, std::abs(it->second - value));
        }
        return diff;
    }

    class petsc_domain_shapes : public samurai_test::MpiTest
    {
    };

    TEST_F(petsc_domain_shapes, a_domain_with_a_hole_on_several_ranks_is_refused)
    {
        if (boost::mpi::communicator().size() == 1)
        {
            GTEST_SKIP() << "one rank assembles the whole domain";
        }
        EXPECT_THROW(solve_heat_step(square(scattered, true)), std::runtime_error);
    }

    TEST_F(petsc_domain_shapes, a_box_built_from_cells_gives_the_same_solution_whatever_the_partition)
    {
        const auto reference = solve_heat_step(square(by_quarter, false));
        const auto split     = solve_heat_step(square(scattered, false));
        EXPECT_TRUE_ALL_RANKS(max_difference(gathered(split), gathered(reference)) < 1e-10);
    }
}
