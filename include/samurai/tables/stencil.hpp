// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "../stencil.hpp"
#include "cell_ref.hpp"
#include "row_lookup.hpp"
#include "table.hpp"

// The stencil family of entry tables: a stencil laid on each cell of a set.
//
//     auto next_cells = samurai::stencil_table(
//         [](const auto& mesh, std::size_t level) { return /* set expression */; },
//         samurai::Stencil<2, dim>{{0, 0}, {1, 0}}); // s[0]: the cell, s[1]: the next one
//
//     samurai::for_each_entry(mesh, next_cells(level), [&](const auto& s)
//     {
//         du[s[0]] = u[s[1]] - u[s[0]];
//     });
//
// The stencil is a Stencil, on the level of the cell, or a LevelStencil, whose
// cells may sit at other levels. It is given as a value, or as a function of
// the parameters of the table, a lambda without captures: then the parameters
// alone name the table. The function runs when the table is recorded and, when
// it returns a LevelStencil, at each call too, for the level shifts the kernel
// sees.
//
// The kernel sees every cell of the stencil, but a row of the table keeps one
// storage index per run of the stencil only, the cells that differ by
// consecutive offsets along x on one row of one level (detail::StencilRuns):
// they are next to each other in storage.
namespace samurai
{
    // A stencil whose cells may sit at other levels than the cell it is laid
    // on: cell k is level_shift[k] levels finer (> 0) or coarser (< 0), at
    // offsets(k, .) from the position of the cell at that level, which is
    // x * 2^shift for a finer level and x / 2^-shift, rounded down, for a
    // coarser one.
    template <std::size_t N, std::size_t dim>
    struct LevelStencil
    {
        std::array<int, N> level_shift;
        Stencil<N, dim> offsets;
    };

    // What a table does with a cell of the set where a cell of its stencil is
    // not in the reference mesh. By default, the set function must only select
    // cells whose stencil is complete, and the table throws std::out_of_range
    // otherwise; with MissingCells::skip as last argument of stencil_table,
    // such a cell gets no entry.
    struct MissingCells
    {
        struct skip_t
        {
        };

        static constexpr skip_t skip{};
    };

    // The cells of one stencil, by their role in the stencil: s[0], s[1], ...,
    // and the coordinates of the cell of the set it is laid on.
    template <std::size_t N, std::size_t dim>
    struct StencilEntry
    {
        std::array<std::size_t, N> indices;
        std::array<std::ptrdiff_t, dim> coords;

        CellRef operator[](std::size_t role) const
        {
            return {indices[role]};
        }
    };

    namespace detail
    {
        // The position at level + shift of the coordinate v of a cell of level.
        inline std::ptrdiff_t shifted_position(std::ptrdiff_t v, std::ptrdiff_t shift)
        {
            return shift >= 0 ? v * (std::ptrdiff_t{1} << shift) : v >> (-shift);
        }

        // Consecutive cells of a set, from `first`, and their stencils: `at` is
        // where the pool of the table keeps, for the cell `first`, the storage
        // index of the first cell of each run of the stencil (StencilRuns).
        template <std::size_t dim>
        struct StencilRow
        {
            std::size_t len;
            std::array<std::ptrdiff_t, dim> first;
            std::size_t at;
        };

        // The storage indices of the first cells of the `n_runs` runs of the
        // stencil of the first cell of `row`, for a kernel that reads rows.
        template <std::size_t n_runs, std::size_t dim>
        std::span<const std::size_t, n_runs> run_starts(const StencilRow<dim>& row, std::span<const std::size_t> pool)
        {
            return pool.subspan(row.at).template first<n_runs>();
        }

        // The runs of a stencil: its cells grouped by level shift and offsets
        // along y and z, then by consecutive offsets along x. The cells of a run
        // that are all in the reference mesh are in one of its intervals, next
        // to each other in storage, so that a row keeps one storage index per
        // run, the one of its first cell, and finds the others from it. The runs
        // come in the order of their first cell in the stencil, then along x.
        template <std::size_t N>
        struct StencilRuns
        {
            std::size_t count = 0;
            std::array<std::ptrdiff_t, N> shift{}; // the level shift of each run
            std::array<std::size_t, N> cell{};     // a cell of each run, for its offsets along y and z
            std::array<std::ptrdiff_t, N> x_min{}; // the offsets along x of the first and the last cell of each run
            std::array<std::ptrdiff_t, N> x_max{};
            std::array<std::size_t, N> run{};   // the run of each cell of the stencil
            std::array<std::ptrdiff_t, N> dx{}; // its offset along x from the first cell of its run
        };

        // Whether the stencil cells j and k are on one row: same level shift,
        // same offsets along y and z.
        template <std::size_t N, std::size_t dim>
        bool same_stencil_row(const std::array<std::ptrdiff_t, N>& shifts,
                              const std::array<std::ptrdiff_t, N * dim>& offsets,
                              std::size_t j,
                              std::size_t k)
        {
            bool same = shifts[j] == shifts[k];
            for (std::size_t d = 1; d < dim && same; ++d)
            {
                same = offsets[j * dim + d] == offsets[k * dim + d];
            }
            return same;
        }

        template <std::size_t N, std::size_t dim>
        StencilRuns<N> stencil_runs(const std::array<std::ptrdiff_t, N>& shifts, const std::array<std::ptrdiff_t, N * dim>& offsets)
        {
            StencilRuns<N> runs;
            std::array<bool, N> done{};
            for (std::size_t k = 0; k < N; ++k)
            {
                if (done[k])
                {
                    continue;
                }
                // the offsets along x of the cells on the row of the cell k
                std::array<std::ptrdiff_t, N> xs{};
                std::size_t n = 0;
                for (std::size_t j = k; j < N; ++j)
                {
                    if (!done[j] && same_stencil_row<N, dim>(shifts, offsets, j, k))
                    {
                        xs[n++] = offsets[j * dim];
                    }
                }
                std::sort(xs.begin(), xs.begin() + static_cast<std::ptrdiff_t>(n));
                const std::size_t first_run = runs.count;
                for (std::size_t m = 0; m < n; ++m)
                {
                    if (m == 0 || xs[m] > xs[m - 1] + 1)
                    {
                        runs.shift[runs.count] = shifts[k];
                        runs.cell[runs.count]  = k;
                        runs.x_min[runs.count] = xs[m];
                        ++runs.count;
                    }
                    runs.x_max[runs.count - 1] = xs[m];
                }
                for (std::size_t j = k; j < N; ++j)
                {
                    if (done[j] || !same_stencil_row<N, dim>(shifts, offsets, j, k))
                    {
                        continue;
                    }
                    const auto x  = offsets[j * dim];
                    std::size_t g = first_run;
                    while (x > runs.x_max[g])
                    {
                        ++g;
                    }
                    runs.run[j] = g;
                    runs.dx[j]  = x - runs.x_min[g];
                    done[j]     = true;
                }
            }
            return runs;
        }

        // A stencil given as a Stencil, on the level of the cell, or as a LevelStencil.
        template <std::size_t N, std::size_t dim>
        LevelStencil<N, dim> as_level_stencil(const Stencil<N, dim>& stencil)
        {
            return {{}, stencil};
        }

        template <std::size_t N, std::size_t dim>
        const LevelStencil<N, dim>& as_level_stencil(const LevelStencil<N, dim>& stencil)
        {
            return stencil;
        }

        template <std::size_t N, std::size_t dim>
        void
        split_stencil(const LevelStencil<N, dim>& stencil, std::array<std::ptrdiff_t, N>& shifts, std::array<std::ptrdiff_t, N * dim>& offsets)
        {
            for (std::size_t k = 0; k < N; ++k)
            {
                shifts[k] = stencil.level_shift[k];
                for (std::size_t d = 0; d < dim; ++d)
                {
                    offsets[k * dim + d] = stencil.offsets(k, d);
                }
            }
        }

        template <class Stencil>
        struct stencil_shape;

        template <std::size_t N, std::size_t dim>
        struct stencil_shape<LevelStencil<N, dim>>
        {
            static constexpr std::size_t size      = N;
            static constexpr std::size_t dimension = dim;
        };

        template <class T>
        concept stencil_value = requires(const T& stencil) { as_level_stencil(stencil); };

        // The cell x of `level`, for an error message.
        template <std::size_t dim>
        std::string
        describe_stencil_cell(std::ptrdiff_t level, std::ptrdiff_t x, const std::array<std::ptrdiff_t, dim>& coords, std::size_t k)
        {
            std::string cell = "(" + std::to_string(x);
            for (std::size_t d = 1; d < dim; ++d)
            {
                cell += ", " + std::to_string(coords[d]);
            }
            return "the stencil cell " + std::to_string(k) + " of the cell " + cell + ") of level " + std::to_string(level)
                 + " is not in the reference mesh: restrict the set to complete stencils, or pass MissingCells::skip to stencil_table";
        }

        // Records the rows of the stencil (shifts, offsets) laid on the cells of `set`.
        template <std::size_t N, std::size_t dim, bool skip, class Mesh, class Set, class Emit>
        void record_stencil_rows(const Mesh& mesh,
                                 Set& set,
                                 const std::array<std::ptrdiff_t, N>& shifts,
                                 const std::array<std::ptrdiff_t, N * dim>& offsets,
                                 Emit& emit)
        {
            static_assert(dim == Mesh::dim, "the stencil of a stencil table has the dimension of the mesh");
            using mesh_id_t = typename Mesh::mesh_id_t;
            using lca_t     = typename Mesh::lca_type;
            using value_t   = typename lca_t::value_t;
            const auto& ref = mesh[mesh_id_t::reference];
            const auto runs = stencil_runs<N, dim>(shifts, offsets);

            // The pool starts with the run of each stencil cell and its offset
            // along x from the first cell of the run, for the visitor: the runs
            // are computed once per table, not at each call.
            auto header = emit.new_range();
            assert(header.first == 0 && "the stencil runs open the pool of the table");
            for (std::size_t k = 0; k < N; ++k)
            {
                emit.add(header, runs.run[k]);
                emit.add(header, static_cast<std::size_t>(runs.dx[k]));
            }

            // a row keeps in the pool the storage index of the first cell of each run
            auto emit_row = [&](std::size_t len, const std::array<std::ptrdiff_t, dim>& first, const std::array<std::size_t, N>& starts)
            {
                auto range = emit.new_range();
                for (std::size_t g = 0; g < runs.count; ++g)
                {
                    emit.add(range, starts[g]);
                }
                emit(StencilRow<dim>{len, first, range.first});
            };

            // Sized by the stencil, made once: a row only uses the first runs.count of them.
            std::array<std::optional<RowLookup<lca_t>>, N> lookups;
            std::array<RowLookup<lca_t>*, N> rows;
            std::array<std::size_t, N> starts{};

            for_each_table_interval(
                mesh,
                set,
                [&](const auto& mesh_interval)
                {
                    const auto level  = static_cast<std::ptrdiff_t>(mesh_interval.level);
                    const auto& i     = mesh_interval.i;
                    const auto& index = mesh_interval.index;

                    std::array<std::ptrdiff_t, dim> coords{};
                    for (std::size_t d = 1; d < dim; ++d)
                    {
                        coords[d] = index[d - 1];
                    }
                    // a stencil cell below level 0 or above the finest level of the
                    // reference mesh is missing: the cells of the interval get no entry
                    for (std::size_t g = 0; g < runs.count; ++g)
                    {
                        const auto target_level = level + runs.shift[g];
                        if (target_level < 0 || target_level > static_cast<std::ptrdiff_t>(ref.max_level()))
                        {
                            if constexpr (!skip)
                            {
                                throw std::out_of_range(describe_stencil_cell(level, i.start, coords, runs.cell[g]));
                            }
                            return;
                        }
                    }
                    // the row of each run, at its level; the runs on one row share its lookup
                    for (std::size_t g = 0; g < runs.count; ++g)
                    {
                        std::size_t same = g;
                        for (std::size_t h = 0; h < g && same == g; ++h)
                        {
                            same = same_stencil_row<N, dim>(shifts, offsets, runs.cell[h], runs.cell[g]) ? h : g;
                        }
                        if (same != g)
                        {
                            rows[g] = rows[same];
                            continue;
                        }
                        std::array<std::ptrdiff_t, dim> target{};
                        for (std::size_t d = 1; d < dim; ++d)
                        {
                            target[d] = shifted_position(coords[d], runs.shift[g]) + offsets[runs.cell[g] * dim + d];
                        }
                        lookups[g].emplace(ref[static_cast<std::size_t>(level + runs.shift[g])], target);
                        rows[g] = &*lookups[g];
                    }

                    // The storage index of the first cell of the run g of the cell x,
                    // when the whole run sits in one interval of its row.
                    auto run_start = [&](std::size_t g, std::ptrdiff_t first_cell, std::ptrdiff_t last_cell, std::size_t& start)
                    {
                        const auto first_x = shifted_position(first_cell, runs.shift[g]) + runs.x_min[g];
                        const auto last_x  = shifted_position(last_cell, runs.shift[g]) + runs.x_max[g];
                        const auto* found  = rows[g]->interval_of(static_cast<value_t>(first_x));
                        if (found == nullptr || !found->contains(static_cast<value_t>(last_x)))
                        {
                            return false;
                        }
                        start = static_cast<std::size_t>(found->index + first_x);
                        return true;
                    };

                    // When each run of the first and of the last cell of the interval
                    // sits in one interval of its row, so do those of all its cells:
                    // one row, without looking them up one by one.
                    bool whole = true;
                    for (std::size_t g = 0; g < runs.count && whole; ++g)
                    {
                        whole = run_start(g, i.start, i.end - 1, starts[g]);
                    }
                    std::array<std::ptrdiff_t, dim> first = coords;
                    if (whole)
                    {
                        first[0] = i.start;
                        emit_row(static_cast<std::size_t>(i.end - i.start), first, starts);
                        return;
                    }

                    // The stencil cell of the run g that the cell x misses, for the error message.
                    auto missing_cell = [&](std::size_t g, std::ptrdiff_t x)
                    {
                        for (std::size_t k = 0; k < N; ++k)
                        {
                            if (runs.run[k] == g
                                && rows[g]->interval_of(static_cast<value_t>(shifted_position(x, runs.shift[g]) + offsets[k * dim]))
                                       == nullptr)
                            {
                                return k;
                            }
                        }
                        return runs.cell[g];
                    };

                    std::size_t len = 0;
                    auto flush      = [&]
                    {
                        if (len > 0)
                        {
                            emit_row(len, first, starts);
                        }
                        len = 0;
                    };
                    for (std::ptrdiff_t x = i.start; x < i.end; ++x)
                    {
                        std::array<std::size_t, N> at{};
                        std::size_t missing = runs.count;
                        for (std::size_t g = 0; g < runs.count && missing == runs.count; ++g)
                        {
                            missing = run_start(g, x, x, at[g]) ? runs.count : g;
                        }
                        if (missing != runs.count)
                        {
                            if constexpr (!skip)
                            {
                                throw std::out_of_range(describe_stencil_cell(level, x, coords, missing_cell(missing, x)));
                            }
                            flush();
                            continue;
                        }
                        bool follows = len > 0 && x == first[0] + static_cast<std::ptrdiff_t>(len);
                        for (std::size_t g = 0; g < runs.count && follows; ++g)
                        {
                            follows = at[g]
                                   == starts[g]
                                          + static_cast<std::size_t>(shifted_position(x, runs.shift[g])
                                                                     - shifted_position(first[0], runs.shift[g]));
                        }
                        if (!follows)
                        {
                            flush();
                            first[0] = x;
                            starts   = at;
                        }
                        ++len;
                    }
                    flush();
                });
        }

        // Calls the kernel once per cell of a row, with the cells of its stencil:
        // a stencil cell `shift` levels finer moves by 2^shift cells from one
        // cell to the next, one coarser by one cell every 2^-shift cells.
        template <std::size_t N, std::size_t dim>
        class StencilVisitor
        {
          public:

            explicit StencilVisitor(const std::array<std::ptrdiff_t, N>& shifts)
            {
                for (std::size_t r = 0; r < N; ++r)
                {
                    m_steps[r]       = shifts[r] >= 0 ? std::size_t{1} << shifts[r] : 0;
                    m_shifts_down[r] = shifts[r] >= 0 ? 0 : -shifts[r];
                    m_on_one_level   = m_on_one_level && shifts[r] == 0;
                }
            }

            template <class Kernel>
            void operator()(const StencilRow<dim>& row, std::span<const std::size_t> pool, Kernel& kernel) const
            {
                // the stencil cells of the first cell of the row, from the first
                // cell of their run, with the runs that open the pool
                assert(pool.size() >= 2 * N && "the stencil runs open the pool of the table");
                const std::size_t* runs   = pool.data();
                const std::size_t* starts = pool.data() + row.at;
                std::array<std::size_t, N> at;
                for (std::size_t r = 0; r < N; ++r)
                {
                    at[r] = starts[runs[2 * r]] + runs[2 * r + 1];
                }
                StencilEntry<N, dim> s{at, row.first};
                if (m_on_one_level)
                {
                    for (std::size_t k = 0; k < row.len; ++k)
                    {
                        kernel(std::as_const(s));
                        ++s.coords[0];
                        std::transform(s.indices.begin(),
                                       s.indices.end(),
                                       s.indices.begin(),
                                       [](std::size_t index)
                                       {
                                           return index + 1;
                                       });
                    }
                    return;
                }
                const auto x0 = row.first[0];
                for (std::size_t k = 0; k < row.len; ++k)
                {
                    const auto x = x0 + static_cast<std::ptrdiff_t>(k);
                    s.coords[0]  = x;
                    for (std::size_t r = 0; r < N; ++r)
                    {
                        s.indices[r] = at[r]
                                     + (m_steps[r] != 0 ? k * m_steps[r]
                                                        : static_cast<std::size_t>((x >> m_shifts_down[r]) - (x0 >> m_shifts_down[r])));
                    }
                    kernel(std::as_const(s));
                }
            }

          private:

            std::array<std::size_t, N> m_steps{};
            std::array<std::ptrdiff_t, N> m_shifts_down{};
            bool m_on_one_level = true;
        };
    }

    // The stencil family, the stencil given as a value: it names the table
    // with the parameters. A cell whose stencil is not complete gets no entry
    // when skip is true.
    template <std::size_t N, std::size_t dim, bool skip>
    struct StencilFamily
    {
        template <class...>
        using row_type = detail::StencilRow<dim>;

        std::array<std::ptrdiff_t, N> shifts;
        std::array<std::ptrdiff_t, N * dim> offsets;

        template <class Mesh, class Set, class Emit, class... Params>
        void record(const Mesh& mesh, Set& set, Emit& emit, const Params&...) const
        {
            detail::record_stencil_rows<N, dim, skip>(mesh, set, shifts, offsets, emit);
        }

        template <class... Params>
        auto visitor(const Params&...) const
        {
            return detail::StencilVisitor<N, dim>(shifts);
        }
    };

    // The stencil family, the stencil computed from the parameters by StencilFn.
    template <class StencilFn, bool skip>
    struct StencilFnFamily
    {
        static_assert(std::is_empty_v<StencilFn> && std::is_default_constructible_v<StencilFn>,
                      "the stencil function of a table must not capture anything, and be written with [] (no capture-default): pass "
                      "what it depends on as parameters");

        template <class... Params>
        using stencil_type = std::remove_cvref_t<std::invoke_result_t<StencilFn, const Params&...>>;

        template <class... Params>
        using shape = detail::stencil_shape<std::remove_cvref_t<decltype(detail::as_level_stencil(std::declval<stencil_type<Params...>>()))>>;

        template <class... Params>
        using row_type = detail::StencilRow<shape<Params...>::dimension>;

        // A Stencil is on one level: the shifts are known without computing it.
        // A LevelStencil, or a type derived from it, has its shifts computed.
        template <class... Params>
        static constexpr bool
            one_level = !std::is_base_of_v<LevelStencil<shape<Params...>::size, shape<Params...>::dimension>, stencil_type<Params...>>;

        template <class Mesh, class Set, class Emit, class... Params>
        void record(const Mesh& mesh, Set& set, Emit& emit, const Params&... params) const
        {
            constexpr std::size_t N   = shape<Params...>::size;
            constexpr std::size_t dim = shape<Params...>::dimension;
            std::array<std::ptrdiff_t, N> shifts{};
            std::array<std::ptrdiff_t, N * dim> offsets{};
            detail::split_stencil(detail::as_level_stencil(StencilFn{}(params...)), shifts, offsets);
            detail::record_stencil_rows<N, dim, skip>(mesh, set, shifts, offsets, emit);
        }

        template <class... Params>
        auto visitor(const Params&... params) const
        {
            constexpr std::size_t N   = shape<Params...>::size;
            constexpr std::size_t dim = shape<Params...>::dimension;
            std::array<std::ptrdiff_t, N> shifts{};
            if constexpr (!one_level<Params...>)
            {
                std::array<std::ptrdiff_t, N * dim> offsets{};
                detail::split_stencil(StencilFn{}(params...), shifts, offsets);
            }
            return detail::StencilVisitor<N, dim>(shifts);
        }
    };

    namespace detail
    {
        template <bool skip, class SetFn, class StencilOrFn>
        auto make_stencil_table(SetFn set_fn, const StencilOrFn& stencil)
        {
            if constexpr (stencil_value<StencilOrFn>)
            {
                using shape = stencil_shape<std::remove_cvref_t<decltype(as_level_stencil(stencil))>>;
                StencilFamily<shape::size, shape::dimension, skip> family{};
                split_stencil(as_level_stencil(stencil), family.shifts, family.offsets);
                return samurai::table(set_fn, family);
            }
            else
            {
                return samurai::table(set_fn, StencilFnFamily<StencilOrFn, skip>{});
            }
        }
    }

    // stencil_table(set_fn, stencil): the stencil laid on each cell of the set
    // that set_fn(mesh, parameters...) builds. The stencil is a Stencil, a
    // LevelStencil, or a lambda without captures that computes one from the
    // parameters of the table.
    template <class SetFn, class StencilOrFn>
    auto stencil_table(SetFn set_fn, const StencilOrFn& stencil)
    {
        return detail::make_stencil_table<false>(set_fn, stencil);
    }

    // The same, where a cell whose stencil is not complete gets no entry.
    template <class SetFn, class StencilOrFn>
    auto stencil_table(SetFn set_fn, const StencilOrFn& stencil, MissingCells::skip_t)
    {
        return detail::make_stencil_table<true>(set_fn, stencil);
    }
}
