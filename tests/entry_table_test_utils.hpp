// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// What the tests of the entry tables share.

#pragma once

#include <cmath>
#include <cstddef>
#include <cstring>

#include <samurai/bc.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/tables/entry_table.hpp>
#include <samurai/utils.hpp>

namespace samurai::test
{
    // Sets entry_tables_enabled() for the time of a scope.
    class WithEntryTables
    {
      public:

        explicit WithEntryTables(bool enabled)
            : m_previous(entry_tables_enabled())
        {
            set_entry_tables_enabled(enabled);
        }

        ~WithEntryTables()
        {
            set_entry_tables_enabled(m_previous);
        }

        WithEntryTables(const WithEntryTables&)            = delete;
        WithEntryTables& operator=(const WithEntryTables&) = delete;

      private:

        bool m_previous;
    };

    // Every stored value, ghosts included, different from one slot to the next.
    template <class Field>
    void fill_all(Field& f, double seed)
    {
        auto* data = f.data();
        for (std::size_t k = 0; k < f.array().size(); ++k)
        {
            data[k] = static_cast<std::remove_reference_t<decltype(*data)>>(std::sin(seed + 0.37 * static_cast<double>(k)));
        }
    }

    template <class Field>
    bool same_bits(const Field& a, const Field& b)
    {
        return std::memcmp(a.data(), b.data(), a.array().size() * sizeof(*a.data())) == 0;
    }

    // The rows of `len` cells along x from each of the given cells:
    //     make_rows(mesh, i.size(), {{level, i.start, index}, {level + 1, 2 * i.start, 2 * index}})
    template <class Mesh, std::size_t N>
    auto
    make_rows(const Mesh& mesh, std::size_t len, const detail::CellCoord<Mesh::dim, typename Mesh::interval_t::value_t> (&first_cells)[N])
    {
        detail::Rows<N> rows{len, {}};
        for (std::size_t k = 0; k < N; ++k)
        {
            rows.at[k] = memory_offset(mesh, first_cells[k]);
        }
        return rows;
    }

    // A field adapted around a ball, so that every level has ghosts. A finest level of 0 is the
    // default one, 7 in 1D and 2D and 5 in 3D.
    template <std::size_t dim, class Func>
    void with_adapted_field(bool periodic, Func&& f, std::size_t radius = 1, std::size_t finest_level = 0)
    {
        const std::size_t max_level = finest_level != 0 ? finest_level : (dim == 3 ? 5 : 7);
        auto config                 = mesh_config<dim>()
                          .min_level(2)
                          .max_level(max_level)
                          .max_stencil_radius(static_cast<int>(radius))
                          .periodic(periodic)
                          .disable_minimal_ghost_width()
                          .disable_args_parse();
        auto mesh = mra::make_mesh(Box<double, dim>(xt::zeros<double>({dim}), xt::ones<double>({dim})), config);

        auto u = make_scalar_field<double>("u", mesh);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          double r2 = 0;
                          for (std::size_t d = 0; d < dim; ++d)
                          {
                              r2 += (cell.center(d) - 0.4) * (cell.center(d) - 0.4);
                          }
                          u[cell] = std::tanh(50 * (std::sqrt(r2) - 0.2));
                      });
        if (!periodic)
        {
            make_bc<Dirichlet<1>>(u, 0.);
        }
        make_MRAdapt(u)(mra_config().epsilon(1e-3));
        f(u);
    }
}
