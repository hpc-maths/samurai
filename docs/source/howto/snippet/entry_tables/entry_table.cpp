// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <cmath>
#include <cstddef>
#include <iostream>
#include <span>

#include <samurai/algorithm.hpp>
#include <samurai/bc.hpp>
#include <samurai/box.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/samurai.hpp>
#include <samurai/tables.hpp>

static constexpr std::size_t dim = 2;

// A family: each cell of the set, one at a time. A row is an interval of the
// set, kept as the storage index of its first cell and its length.
struct CellRow
{
    std::size_t first;
    std::size_t len;
};

struct EachCell
{
    template <class... Params>
    using row_type = CellRow;

    // the rows of the cells of the set
    template <class Mesh, class Set, class Emit, class... Params>
    void record(const Mesh& mesh, Set& set, Emit& emit, const Params&...) const
    {
        samurai::for_each_table_interval(
            mesh,
            set,
            [&](const auto& mi)
            {
                emit(CellRow{
                    samurai::memory_offset(mesh, {mi.level, mi.i.start, mi.index}),
                    mi.i.size()});
            });
    }

    // the kernel, once per cell of a row
    template <class... Params>
    auto visitor(const Params&...) const
    {
        return [](const CellRow& row, std::span<const std::size_t>, auto& kernel)
        {
            for (std::size_t k = 0; k < row.len; ++k)
            {
                kernel(samurai::CellRef{row.first + k});
            }
        };
    }
};

int main(int argc, char* argv[])
{
    samurai::initialize(argc, argv);

    samurai::Box<double, dim> box({0.0, 0.0}, {1.0, 1.0});
    auto config = samurai::mesh_config<dim>();
    config.min_level(2).max_level(6);
    auto mesh       = samurai::mra::make_mesh(box, config);
    using mesh_id_t = typename decltype(mesh)::mesh_id_t;

    auto u = samurai::make_scalar_field<double>("u", mesh);
    samurai::for_each_cell(mesh,
                           [&](const auto& cell)
                           {
                               const double x = cell.center(0) - 0.5;
                               const double y = cell.center(1) - 0.5;
                               u[cell] = std::exp(-200 * (x * x + y * y));
                           });
    samurai::make_bc<samurai::Neumann<1>>(u, 0.);
    samurai::make_MRAdapt(u)(samurai::mra_config().epsilon(1e-3));

    // The cells of one level whose next cell along x is also a cell of that
    // level, and the stencil laid on each of them
    auto cells_with_next = [](const auto& m, std::size_t level)
    {
        const auto& cells = m[mesh_id_t::cells][level];
        const samurai::DirectionVector<dim> to_previous{-1, 0};
        return samurai::intersection(cells,
                                     samurai::translate(cells, to_previous));
    };
    const samurai::Stencil<2, dim> cell_then_next{
        {0, 0}, // s[0]: the cell
        {1, 0}  // s[1]: its next cell
    };
    auto cell_and_next = samurai::stencil_table(cells_with_next, cell_then_next);

    auto du = samurai::make_scalar_field<double>("du", mesh, 0.);

    // the kernel: the difference between a cell and its next cell
    std::size_t n_differences = 0;
    for (int step = 0; step < 3; ++step)
    {
        for (std::size_t level = mesh.min_level(); level <= mesh.max_level();
             ++level)
        {
            samurai::for_each_entry(mesh,
                                    cell_and_next(level),
                                    [&](const auto& s)
                                    {
                                        du[s[0]] = u[s[1]] - u[s[0]];
                                        ++n_differences;
                                    });
        }
    }
    std::cout << n_differences / 3 << " differences per step" << std::endl;

    // The cells of the reference mesh at one level that the cells of the next
    // level cover
    auto covered_cells = samurai::children_table(
        [](const auto& m, std::size_t level)
        {
            return samurai::intersection(
                m[mesh_id_t::reference][level],
                samurai::self(m[mesh_id_t::cells][level + 1]).on(level));
        });

    // the kernel: the mean of the children
    std::size_t n_means = 0;
    for (std::size_t level = mesh.max_level(); level-- > mesh.min_level();)
    {
        samurai::for_each_entry(
            mesh,
            covered_cells(level),
            [&](const auto& e)
            {
                double sum = 0;
                for (auto child : e.children)
                {
                    sum += u[child];
                }
                u[e.cell] = sum / static_cast<double>(e.children.size());
                ++n_means;
            });
    }
    std::cout << n_means << " means of children" << std::endl;

    // A table of the family above: the cells of the finest level
    auto finest_cells = samurai::table(
        [](const auto& m)
        {
            return samurai::self(m[mesh_id_t::cells][m.max_level()]);
        },
        EachCell{});

    std::size_t n_finest = 0;
    samurai::for_each_entry(mesh,
                            finest_cells(),
                            [&](samurai::CellRef c)
                            {
                                u[c] *= 2;
                                ++n_finest;
                            });
    std::cout << n_finest << " cells at the finest level" << std::endl;

    samurai::finalize();
    return 0;
}
