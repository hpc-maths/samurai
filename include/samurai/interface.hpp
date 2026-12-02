#pragma once
#include "boundary.hpp"
#include "stencil.hpp"

namespace samurai
{
    /**
     * Which interfaces the iterators of this file visit: those inside the subdomain (and through its periodic
     * boundary), those with the MPI neighbours (all the neighbours, after the former), or both.
     */
    enum class InterfaceScope
    {
        all,
        own,
        neighbours
    };

    template <Get get_type, class interface_iterator_t, class stencil_iterator_t, class Func>
    SAMURAI_INLINE void apply_on_interval(const typename interface_iterator_t::mesh_interval_t& mesh_interval,
                                          interface_iterator_t& interface_it,
                                          stencil_iterator_t& comput_stencil_it,
                                          Func&& f)
    {
        comput_stencil_it.init(mesh_interval);
        interface_it.init(mesh_interval);

        if constexpr (get_type == Get::Intervals)
        {
            f(interface_it, comput_stencil_it);
        }
        else if constexpr (get_type == Get::Cells)
        {
            for (std::size_t ii = 0; ii < mesh_interval.i.size(); ++ii)
            {
                f(interface_it.cells(), comput_stencil_it.cells());
                interface_it.move_next();
                comput_stencil_it.move_next();
            }
        }
    }

    namespace detail
    {
        /**
         * Iterators over the two cells of an interface (in_out_stencil of the direction) and over the computational stencil,
         * one pair per OpenMP thread.
         */
        template <class Mesh, std::size_t comput_stencil_size>
        class InterfaceIterators
        {
            static constexpr std::size_t dim = Mesh::dim;

            using interface_iterator_t      = IteratorStencil<Mesh, 2>;
            using comput_stencil_iterator_t = IteratorStencil<Mesh, comput_stencil_size>;

          public:

            InterfaceIterators(const Mesh& mesh,
                               const DirectionVector<dim>& direction,
                               const StencilAnalyzer<comput_stencil_size, dim>& comput_stencil)
                : m_interface_stencil(in_out_stencil<dim>(direction))
#ifndef SAMURAI_WITH_OPENMP
                , m_interface_it(mesh, m_interface_stencil)
                , m_comput_stencil_it(mesh, comput_stencil)
#endif
            {
#ifdef SAMURAI_WITH_OPENMP
                std::size_t num_threads = static_cast<std::size_t>(omp_get_max_threads());
                for (std::size_t i = 0; i < num_threads; ++i)
                {
                    m_interface_its.push_back(make_stencil_iterator(mesh, m_interface_stencil));
                    m_comput_stencil_its.push_back(make_stencil_iterator(mesh, comput_stencil));
                }
#endif
            }

            // The iterators hold a reference to m_interface_stencil
            InterfaceIterators(const InterfaceIterators&)            = delete;
            InterfaceIterators& operator=(const InterfaceIterators&) = delete;

            // Iterator over the interface cells, for the calling thread
            SAMURAI_INLINE interface_iterator_t& interface_it()
            {
#ifdef SAMURAI_WITH_OPENMP
                return m_interface_its[static_cast<std::size_t>(omp_get_thread_num())];
#else
                return m_interface_it;
#endif
            }

            // Iterator over the computational stencil, for the calling thread
            SAMURAI_INLINE comput_stencil_iterator_t& comput_stencil_it()
            {
#ifdef SAMURAI_WITH_OPENMP
                return m_comput_stencil_its[static_cast<std::size_t>(omp_get_thread_num())];
#else
                return m_comput_stencil_it;
#endif
            }

          private:

            StencilAnalyzer<2, dim> m_interface_stencil;
#ifdef SAMURAI_WITH_OPENMP
            std::vector<interface_iterator_t> m_interface_its;
            std::vector<comput_stencil_iterator_t> m_comput_stencil_its;
#else
            interface_iterator_t m_interface_it;
            comput_stencil_iterator_t m_comput_stencil_it;
#endif
        };

        /**
         * Calls apply_on_interface(coarse_cells, fine_cells) on the cells of the levels l and l+1 between which a level
         * jump interface of direction d can lie: inside the subdomain, through the periodic boundary and with the MPI
         * neighbours.
         * fine_after_coarse tells whether the fine cells come after the coarse cells in the direction (true) or before.
         */
        template <bool include_periodic, bool fine_after_coarse, InterfaceScope scope = InterfaceScope::all, class Mesh, class Func>
        void for_each_level_jump_cells(const Mesh& mesh, std::size_t level, std::size_t d, Func&& apply_on_interface)
        {
            using mesh_id_t = typename Mesh::mesh_id_t;

            const auto& coarse_cells = mesh[mesh_id_t::cells][level];
            const auto& fine_cells   = mesh[mesh_id_t::cells][level + 1];

            // Periodic shifts that bring the fine cells, resp. the coarse cells, next to the other ones
            [[maybe_unused]] auto periodic_shifts = [&]()
            {
                auto fine_shift   = get_periodic_shift(mesh.domain(), level + 1, d);
                auto coarse_shift = get_periodic_shift(mesh.domain(), level, d);
                if constexpr (fine_after_coarse)
                {
                    coarse_shift = -coarse_shift;
                }
                else
                {
                    fine_shift = -fine_shift;
                }
                return std::make_pair(fine_shift, coarse_shift);
            };

            if constexpr (scope != InterfaceScope::neighbours)
            {
                apply_on_interface(coarse_cells, fine_cells);
                if constexpr (include_periodic)
                {
                    if (mesh.periodicity()[d])
                    {
                        const auto [fine_shift, coarse_shift] = periodic_shifts();
                        apply_on_interface(coarse_cells, translate(fine_cells, fine_shift));
                        apply_on_interface(translate(coarse_cells, coarse_shift), fine_cells);
                    }
                }
            }
#ifdef SAMURAI_WITH_MPI
            if constexpr (scope != InterfaceScope::own)
            {
                for (const auto& neigh : mesh.mpi_neighbourhood())
                {
                    const auto& neigh_coarse_cells = neigh.mesh[mesh_id_t::cells][level];
                    const auto& neigh_fine_cells   = neigh.mesh[mesh_id_t::cells][level + 1];

                    apply_on_interface(coarse_cells, neigh_fine_cells);
                    apply_on_interface(neigh_coarse_cells, fine_cells);
                    if constexpr (include_periodic)
                    {
                        if (mesh.periodicity()[d])
                        {
                            const auto [fine_shift, coarse_shift] = periodic_shifts();
                            apply_on_interface(coarse_cells, translate(neigh_fine_cells, fine_shift));
                            apply_on_interface(translate(neigh_coarse_cells, coarse_shift), fine_cells);
                        }
                    }
                }
            }
#endif
        }
    }

    /**
     * Iterates over the interfaces of same level only (no level jump).
     * Same parameters as the preceding function.
     */
    template <Run run_type          = Run::Sequential,
              Get get_type          = Get::Cells,
              bool include_periodic = true,
              InterfaceScope scope  = InterfaceScope::all,
              class Mesh,
              std::size_t comput_stencil_size,
              class Func>
    void for_each_interior_interface__same_level(const Mesh& mesh,
                                                 std::size_t level,
                                                 const DirectionVector<Mesh::dim>& direction,
                                                 const StencilAnalyzer<comput_stencil_size, Mesh::dim>& comput_stencil,
                                                 Func&& f)
    {
        using mesh_id_t       = typename Mesh::mesh_id_t;
        using mesh_interval_t = typename Mesh::mesh_interval_t;

        detail::InterfaceIterators<Mesh, comput_stencil_size> iterators(mesh, direction, comput_stencil);

        auto apply_on_interface = [&](const auto& cells, const auto& shifted_cells)
        {
            auto intersect = intersection(cells, shifted_cells);

            for_each_meshinterval<mesh_interval_t, run_type>(
                intersect,
                [&](auto mesh_interval)
                {
                    apply_on_interval<get_type>(mesh_interval, iterators.interface_it(), iterators.comput_stencil_it(), std::forward<Func>(f));
                });
        };

        [[maybe_unused]] auto d = find_direction_index(direction);
        if constexpr (scope != InterfaceScope::neighbours)
        {
            apply_on_interface(mesh[mesh_id_t::cells][level], translate(mesh[mesh_id_t::cells][level], -direction));

            if constexpr (include_periodic)
            {
                if (mesh.periodicity()[d])
                {
                    auto shift = get_periodic_shift(mesh.domain(), level, d);
                    apply_on_interface(mesh[mesh_id_t::cells][level], translate(translate(mesh[mesh_id_t::cells][level], shift), -direction));
                    apply_on_interface(translate(mesh[mesh_id_t::cells][level], -shift),
                                       translate(mesh[mesh_id_t::cells][level], -direction));
                }
            }
        }
#ifdef SAMURAI_WITH_MPI
        if constexpr (scope != InterfaceScope::own)
        {
            for (const auto& neigh : mesh.mpi_neighbourhood())
            {
                apply_on_interface(mesh[mesh_id_t::cells][level], translate(neigh.mesh[mesh_id_t::cells][level], -direction));
                apply_on_interface(neigh.mesh[mesh_id_t::cells][level], translate(mesh[mesh_id_t::cells][level], -direction));
                if constexpr (include_periodic)
                {
                    if (mesh.periodicity()[d])
                    {
                        auto shift = get_periodic_shift(mesh.domain(), level, d);
                        apply_on_interface(mesh[mesh_id_t::cells][level],
                                           translate(translate(neigh.mesh[mesh_id_t::cells][level], shift), -direction));
                        apply_on_interface(translate(neigh.mesh[mesh_id_t::cells][level], -shift),
                                           translate(mesh[mesh_id_t::cells][level], -direction));
                    }
                }
            }
        }
#endif
    }

    /**
     * Iterates over the level jumps (level --> level+1) that occur in the chosen direction.
     *
     *         |__|   l+1
     *    |____|      l
     *    --------->
     *    direction
     *
     * @param mesh           the mesh.
     * @param level          the coarse level l of the level jumps.
     * @param direction      the direction of the level jumps.
     * @param comput_stencil the computational stencil, defining the set of cells (all of the same level)
     *                       passed as second argument of @a f.
     * @param f              callback with the signature `void f(auto& interface_cells, auto& comput_cells)`,
     *                       where 'interface_cells' = [cell_{l}, cell_{l+1}].
     */
    template <Run run_type          = Run::Sequential,
              Get get_type          = Get::Cells,
              bool include_periodic = true,
              InterfaceScope scope  = InterfaceScope::all,
              class Mesh,
              std::size_t comput_stencil_size,
              class Func>
    void for_each_interior_interface__level_jump_direction(const Mesh& mesh,
                                                           std::size_t level,
                                                           const DirectionVector<Mesh::dim>& direction,
                                                           const StencilAnalyzer<comput_stencil_size, Mesh::dim>& comput_stencil,
                                                           Func&& f)
    {
        using mesh_interval_t = typename Mesh::mesh_interval_t;

        if (level >= mesh.max_level())
        {
            return;
        }

        int direction_index_int = comput_stencil.find(direction);
        auto direction_index    = static_cast<std::size_t>(direction_index_int);
#ifdef SAMURAI_WITH_OPENMP
        std::size_t num_threads = static_cast<std::size_t>(omp_get_max_threads());
        std::vector<IteratorStencil<Mesh, comput_stencil_size>> comput_stencil_its;
        comput_stencil_its.reserve(num_threads);
        std::vector<LevelJumpIterator<0, Mesh, comput_stencil_size>> interface_its;
        interface_its.reserve(num_threads);
        for (std::size_t i = 0; i < num_threads; ++i)
        {
            comput_stencil_its.emplace_back(mesh, comput_stencil);
            interface_its.emplace_back(comput_stencil_its[i], direction_index);
        }
#else
        auto comput_stencil_it = make_stencil_iterator(mesh, comput_stencil);
        auto interface_it      = make_leveljump_iterator<0>(comput_stencil_it, direction_index);
#endif

        auto apply_on_interface = [&](const auto& coarse_cells, const auto& fine_cells)
        {
            auto shifted_fine_cells = translate(fine_cells, -direction);
            auto fine_intersect     = intersection(coarse_cells, shifted_fine_cells).on(level + 1);

            for_each_meshinterval<mesh_interval_t, run_type>(
                fine_intersect,
                [&](auto fine_mesh_interval)
                {
#ifdef SAMURAI_WITH_OPENMP
                    std::size_t thread      = static_cast<std::size_t>(omp_get_thread_num());
                    auto& interface_it      = interface_its[thread];
                    auto& comput_stencil_it = comput_stencil_its[thread];
#endif
                    apply_on_interval<get_type>(fine_mesh_interval, interface_it, comput_stencil_it, std::forward<Func>(f));
                });
        };

        static constexpr bool fine_after_coarse = true;
        detail::for_each_level_jump_cells<include_periodic, fine_after_coarse, scope>(mesh,
                                                                                      level,
                                                                                      find_direction_index(direction),
                                                                                      apply_on_interface);
    }

    /**
     * Iterates over the level jumps (level --> level+1) that occur in the OPPOSITE direction of @a direction.
     *
     *    |__|        l+1
     *       |____|   l
     *    --------->
     *    direction
     *
     * @param mesh           the mesh.
     * @param level          the coarse level l of the level jumps.
     * @param direction      the opposite of the direction of the level jumps.
     * @param comput_stencil the computational stencil, defining the set of cells (all of the same level)
     *                       passed as second argument of @a f.
     * @param f              callback with the signature `void f(auto& interface_cells, auto& comput_cells)`,
     *                       where 'interface_cells' = [cell_{l+1}, cell_{l}].
     */
    template <Run run_type          = Run::Sequential,
              Get get_type          = Get::Cells,
              bool include_periodic = true,
              InterfaceScope scope  = InterfaceScope::all,
              class Mesh,
              std::size_t comput_stencil_size,
              class Func>
    void for_each_interior_interface__level_jump_opposite_direction(const Mesh& mesh,
                                                                    std::size_t level,
                                                                    const DirectionVector<Mesh::dim>& direction,
                                                                    const StencilAnalyzer<comput_stencil_size, Mesh::dim>& comput_stencil,
                                                                    Func&& f)
    {
        static constexpr std::size_t dim = Mesh::dim;
        using mesh_interval_t            = typename Mesh::mesh_interval_t;

        if (level >= mesh.max_level())
        {
            return;
        }

        Stencil<comput_stencil_size, dim> minus_comput_stencil_ = comput_stencil.stencil - direction;
        auto minus_comput_stencil                               = make_stencil_analyzer(minus_comput_stencil_);
        DirectionVector<dim> minus_direction                    = -direction;
        int minus_direction_index_int                           = minus_comput_stencil.find(minus_direction);
        auto minus_direction_index                              = static_cast<std::size_t>(minus_direction_index_int);

#ifdef SAMURAI_WITH_OPENMP
        std::size_t num_threads = static_cast<std::size_t>(omp_get_max_threads());
        std::vector<IteratorStencil<Mesh, comput_stencil_size>> comput_stencil_its;
        comput_stencil_its.reserve(num_threads);
        std::vector<LevelJumpIterator<1, Mesh, comput_stencil_size>> interface_its;
        interface_its.reserve(num_threads);
        for (std::size_t i = 0; i < num_threads; ++i)
        {
            comput_stencil_its.emplace_back(mesh, minus_comput_stencil);
            interface_its.emplace_back(comput_stencil_its[i], minus_direction_index);
        }
#else
        auto minus_comput_stencil_it = make_stencil_iterator(mesh, minus_comput_stencil);
        auto interface_it            = make_leveljump_iterator<1>(minus_comput_stencil_it, minus_direction_index);
#endif

        auto apply_on_interface = [&](const auto& coarse_cells, const auto& fine_cells)
        {
            auto shifted_fine_cells = translate(fine_cells, direction);
            auto fine_intersect     = intersection(coarse_cells, shifted_fine_cells).on(level + 1);

            for_each_meshinterval<mesh_interval_t, run_type>(
                fine_intersect,
                [&](auto fine_mesh_interval)
                {
#ifdef SAMURAI_WITH_OPENMP
                    std::size_t thread            = static_cast<std::size_t>(omp_get_thread_num());
                    auto& interface_it            = interface_its[thread];
                    auto& minus_comput_stencil_it = comput_stencil_its[thread];
#endif
                    apply_on_interval<get_type>(fine_mesh_interval, interface_it, minus_comput_stencil_it, std::forward<Func>(f));
                });
        };

        static constexpr bool fine_after_coarse = false;
        detail::for_each_level_jump_cells<include_periodic, fine_after_coarse, scope>(mesh,
                                                                                      level,
                                                                                      find_direction_index(direction),
                                                                                      apply_on_interface);

        // DirectionVector<Mesh::dim> opposite_direction    = -direction;
        // decltype(comput_stencil) opposite_comput_stencil = comput_stencil - direction;
        // for_each_interior_interface__level_jump_direction<run_type, get_type>(mesh,
        //                                                                       level,
        //                                                                       opposite_direction,
        //                                                                       opposite_comput_stencil,
        //                                                                       std::forward<Func>(f));
    }

    /**
     * Iterates over the interior interfaces of the mesh level in the chosen direction.
     *
     * @param mesh           the mesh.
     * @param level          the browsed interfaces are defined by two cells of this level,
     *                       or by one cell of this level and another one level higher.
     * @param direction      positive Cartesian direction: for each cell, the neighbour in this direction
     *                       defines the interface. In 2D, {1,0} gives the interfaces with the right
     *                       neighbour, {0,1} the interfaces with the top neighbour.
     * @param comput_stencil the computational stencil, defining the set of cells (all of the same level)
     *                       passed as second argument of @a f.
     * @param f              callback with the signature `void f(auto& interface_cells, auto& comput_cells)`, where
     *                       'interface_cells' is an array containing the two real cells on both sides of the
     *                       interface (might be of different levels), and 'comput_cells' is an array containing
     *                       the set of cells/ghosts defined by @a comput_stencil (all of same level).
     */
    template <Run run_type = Run::Sequential, Get get_type = Get::Cells, bool include_periodic = true, class Mesh, std::size_t comput_stencil_size, class Func>
    void for_each_interior_interface(const Mesh& mesh,
                                     std::size_t level,
                                     const DirectionVector<Mesh::dim>& direction,
                                     const StencilAnalyzer<comput_stencil_size, Mesh::dim>& comput_stencil,
                                     Func&& f)
    {
        for_each_interior_interface__same_level<run_type, get_type, include_periodic>(mesh,
                                                                                      level,
                                                                                      direction,
                                                                                      comput_stencil,
                                                                                      std::forward<Func>(f));
        for_each_interior_interface__level_jump_direction<run_type, get_type, include_periodic>(mesh,
                                                                                                level,
                                                                                                direction,
                                                                                                comput_stencil,
                                                                                                std::forward<Func>(f));
        for_each_interior_interface__level_jump_opposite_direction<run_type, get_type, include_periodic>(mesh,
                                                                                                         level,
                                                                                                         direction,
                                                                                                         comput_stencil,
                                                                                                         std::forward<Func>(f));
    }

    /**
     * Iterates over the interior interfaces of the mesh in the chosen direction.
     *
     * @param mesh           the mesh.
     * @param direction      positive Cartesian direction: for each cell, the neighbour in this direction
     *                       defines the interface. In 2D, {1,0} gives the interfaces with the right
     *                       neighbour, {0,1} the interfaces with the top neighbour.
     * @param comput_stencil the computational stencil, defining the set of cells (all of the same level)
     *                       passed as second argument of @a f.
     * @param f              callback with the signature `void f(auto& interface_cells, auto& comput_cells)`, where
     *                       'interface_cells' is an array containing the two real cells on both sides of the
     *                       interface (might be of different levels), and 'comput_cells' is an array containing
     *                       the set of cells/ghosts defined by @a comput_stencil (all of same level).
     */
    template <Run run_type = Run::Sequential, Get get_type = Get::Cells, bool include_periodic = true, class Mesh, std::size_t comput_stencil_size, class Func>
    void for_each_interior_interface(const Mesh& mesh,
                                     const DirectionVector<Mesh::dim>& direction,
                                     const StencilAnalyzer<comput_stencil_size, Mesh::dim>& comput_stencil,
                                     Func&& f)
    {
        for_each_level(mesh,
                       [&](auto level)
                       {
                           for_each_interior_interface<run_type, get_type, include_periodic>(mesh,
                                                                                             level,
                                                                                             direction,
                                                                                             comput_stencil,
                                                                                             std::forward<Func>(f));
                       });

        // for (std::size_t level = 0; level < mesh.max_level(); ++level)
        // {
        //     for_each_interior_interface<run_type, get_type>(mesh, level, direction, comput_stencil, std::forward<Func>(f));
        // }
    }

    /**
     * Iterates over the interior interfaces of the mesh in the chosen direction.
     *
     * @param mesh           the mesh.
     * @param direction      positive Cartesian direction: for each cell, the neighbour in this direction
     *                       defines the interface. In 2D, {1,0} gives the interfaces with the right
     *                       neighbour, {0,1} the interfaces with the top neighbour.
     * @param f              callback with the signature `void f(auto& interface_cells, auto& comput_cells)`, where
     *                       'interface_cells' is an array containing the two real cells on both sides of the
     *                       interface, and 'comput_cells' is an array containing the two cells that must be used
     *                       for the computation. If there is no level jump, then 'interface_cells' = 'comput_cells'.
     *                       In case of level jump l/l+1, the cells of 'interface_cells' are of different levels,
     *                       while both cells of 'comput_cells' are at level l+1 and one of them is a ghost.
     */
    template <Run run_type = Run::Sequential, Get get_type = Get::Cells, bool include_periodic = true, class Mesh, class Func>
    void for_each_interior_interface(const Mesh& mesh, const DirectionVector<Mesh::dim>& direction, Func&& f)
    {
        static constexpr std::size_t dim = Mesh::dim;

        Stencil<2, dim> comput_stencil = in_out_stencil<dim>(direction);
        auto stencil_analyzer          = make_stencil_analyzer(comput_stencil);
        for_each_interior_interface<run_type, get_type, include_periodic>(mesh, direction, stencil_analyzer, std::forward<Func>(f));
    }

    /**
     * Iterates over the interior interfaces of the mesh.
     *
     * @param mesh           the mesh.
     * @param f              callback with the signature `void f(auto& interface_cells, auto& comput_cells)`, where
     *                       'interface_cells' is an array containing the two real cells on both sides of the
     *                       interface, and 'comput_cells' is an array containing the two cells that must be used
     *                       for the computation. If there is no level jump, then 'interface_cells' = 'comput_cells'.
     *                       In case of level jump l/l+1, the cells of 'interface_cells' are of different levels,
     *                       while both cells of 'comput_cells' are at level l+1 and one of them is a ghost.
     */
    template <Run run_type = Run::Sequential, Get get_type = Get::Cells, bool include_periodic = true, class Mesh, class Func>
    void for_each_interior_interface(const Mesh& mesh, Func&& f)
    {
        static constexpr std::size_t dim = Mesh::dim;

        for (std::size_t d = 0; d < dim; ++d)
        {
            DirectionVector<Mesh::dim> direction;
            direction.fill(0);
            direction[d] = 1;
            for_each_interior_interface<run_type, get_type, include_periodic>(mesh, direction, std::forward<Func>(f));
        }
    }

    //----------------------------------------------------------------------------------------------------------------------------------

    template <Run run_type = Run::Sequential, Get get_type = Get::Cells, class Mesh, std::size_t comput_stencil_size, class Func>
    void for_each_boundary_interface__direction(const Mesh& mesh,
                                                std::size_t level,
                                                const DirectionVector<Mesh::dim>& direction,
                                                const StencilAnalyzer<comput_stencil_size, Mesh::dim>& comput_stencil,
                                                Func&& f)
    {
        using mesh_interval_t = typename Mesh::mesh_interval_t;

        detail::InterfaceIterators<Mesh, comput_stencil_size> iterators(mesh, direction, comput_stencil);

        auto bdry = domain_boundary(mesh, level, direction);
        for_each_meshinterval<mesh_interval_t, run_type>(bdry,
                                                         [&](auto mesh_interval)
                                                         {
                                                             auto& interface_it      = iterators.interface_it();
                                                             auto& comput_stencil_it = iterators.comput_stencil_it();
                                                             interface_it.init(mesh_interval);
                                                             comput_stencil_it.init(mesh_interval);
                                                             if constexpr (get_type == Get::Intervals)
                                                             {
                                                                 f(interface_it, comput_stencil_it);
                                                             }
                                                             else if constexpr (get_type == Get::Cells)
                                                             {
                                                                 for (std::size_t ii = 0; ii < mesh_interval.i.size(); ++ii)
                                                                 {
                                                                     f(interface_it.cells()[0], comput_stencil_it.cells());
                                                                     interface_it.move_next();
                                                                     comput_stencil_it.move_next();
                                                                 }
                                                             }
                                                         });
    }

    template <Run run_type = Run::Sequential, Get get_type = Get::Cells, class Mesh, std::size_t comput_stencil_size, class Func>
    void for_each_boundary_interface__opposite_direction(const Mesh& mesh,
                                                         std::size_t level,
                                                         const DirectionVector<Mesh::dim>& direction,
                                                         const StencilAnalyzer<comput_stencil_size, Mesh::dim>& comput_stencil_analyzer,
                                                         Func&& f)
    {
        DirectionVector<Mesh::dim> opposite_direction                   = -direction;
        Stencil<comput_stencil_size, Mesh::dim> opposite_comput_stencil = comput_stencil_analyzer.stencil - direction;
        auto opposite_comput_stencil_analyzer                           = make_stencil_analyzer(opposite_comput_stencil);
        for_each_boundary_interface__direction<run_type, get_type>(mesh,
                                                                   level,
                                                                   opposite_direction,
                                                                   opposite_comput_stencil_analyzer,
                                                                   std::forward<Func>(f));
    }

    template <Run run_type = Run::Sequential, Get get_type = Get::Cells, class Mesh, std::size_t comput_stencil_size, class Func>
    void for_each_boundary_interface__direction(const Mesh& mesh,
                                                const DirectionVector<Mesh::dim>& direction,
                                                const StencilAnalyzer<comput_stencil_size, Mesh::dim>& comput_stencil,
                                                Func&& f)
    {
        for_each_level(
            mesh,
            [&](auto level)
            {
                for_each_boundary_interface__direction<run_type, get_type>(mesh, level, direction, comput_stencil, std::forward<Func>(f));
            });
    }

    template <Run run_type = Run::Sequential, Get get_type = Get::Cells, class Mesh, std::size_t comput_stencil_size, class Func>
    void for_each_boundary_interface__direction(const Mesh& mesh,
                                                const DirectionVector<Mesh::dim>& direction,
                                                const Stencil<comput_stencil_size, Mesh::dim>& comput_stencil,
                                                Func&& f)
    {
        auto stencil_analyzer = make_stencil_analyzer(comput_stencil);
        for_each_boundary_interface__direction<run_type, get_type>(mesh, direction, stencil_analyzer, std::forward<Func>(f));
    }

    template <Run run_type = Run::Sequential, Get get_type = Get::Cells, class Mesh, class Func>
    void for_each_boundary_interface__direction(const Mesh& mesh, const DirectionVector<Mesh::dim>& direction, Func&& f)
    {
        static constexpr std::size_t dim = Mesh::dim;

        Stencil<2, dim> comput_stencil = in_out_stencil<dim>(direction);
        auto compute_stencil_analyzer  = make_stencil_analyzer(comput_stencil);
        for_each_boundary_interface__direction<run_type, get_type>(mesh, direction, compute_stencil_analyzer, std::forward<Func>(f));
    }

    template <Run run_type = Run::Sequential, Get get_type = Get::Cells, class Mesh, std::size_t comput_stencil_size, class Func>
    void for_each_boundary_interface__both_directions(const Mesh& mesh,
                                                      std::size_t level,
                                                      const DirectionVector<Mesh::dim>& direction,
                                                      const StencilAnalyzer<comput_stencil_size, Mesh::dim>& comput_stencil,
                                                      Func&& f)
    {
        for_each_boundary_interface__direction<run_type, get_type>(mesh, level, direction, comput_stencil, std::forward<Func>(f));
        for_each_boundary_interface__opposite_direction<run_type, get_type>(mesh, level, direction, comput_stencil, std::forward<Func>(f));
    }

    /**
     * Iterates over the boundary interfaces in a given direction and its opposite direction.
     *
     * @param mesh           the mesh.
     * @param direction      positive Cartesian direction: for each cell, the neighbour in this direction
     *                       defines the interface. In 2D, {1,0} gives the interfaces with the right
     *                       neighbour, {0,1} the interfaces with the top neighbour.
     * @param comput_stencil the computational stencil, defining the set of cells (all of the same level)
     *                       passed as second argument of @a f.
     * @param f              callback with the signature `void f(auto& cell, auto& comput_cells)`, where
     *                       'cell' is the inner cell at the boundary and 'comput_cells' is the set of
     *                       cells/ghosts defined by @a comput_stencil.
     */
    template <Run run_type = Run::Sequential, Get get_type = Get::Cells, class Mesh, std::size_t comput_stencil_size, class Func>
    void for_each_boundary_interface__both_directions(const Mesh& mesh,
                                                      const DirectionVector<Mesh::dim>& direction,
                                                      const StencilAnalyzer<comput_stencil_size, Mesh::dim>& comput_stencil,
                                                      Func&& f)
    {
        for_each_level(
            mesh,
            [&](auto level)
            {
                for_each_boundary_interface__both_directions<run_type, get_type>(mesh, level, direction, comput_stencil, std::forward<Func>(f));
            });
    }

    /**
     * Iterates over the boundary interfaces in a given direction and its opposite direction.
     *
     * @param mesh           the mesh.
     * @param direction      positive Cartesian direction: for each cell, the neighbour in this direction
     *                       defines the interface. In 2D, {1,0} gives the interfaces with the right
     *                       neighbour, {0,1} the interfaces with the top neighbour.
     * @param comput_stencil the computational stencil, defining the set of cells (all of the same level)
     *                       passed as second argument of @a f.
     * @param f              callback with the signature `void f(auto& cell, auto& comput_cells)`, where
     *                       'cell' is the inner cell at the boundary and 'comput_cells' is the set of
     *                       cells/ghosts defined by @a comput_stencil.
     */
    template <Run run_type = Run::Sequential, Get get_type = Get::Cells, class Mesh, std::size_t comput_stencil_size, class Func>
    void for_each_boundary_interface__both_directions(const Mesh& mesh,
                                                      const DirectionVector<Mesh::dim>& direction,
                                                      const Stencil<comput_stencil_size, Mesh::dim>& comput_stencil,
                                                      Func&& f)
    {
        auto compute_stencil_analyzer = make_stencil_analyzer(comput_stencil);
        for_each_boundary_interface__both_directions<run_type, get_type>(mesh, direction, compute_stencil_analyzer, std::forward<Func>(f));
    }

    /**
     * Iterates over the boundary interfaces in a given direction and its opposite direction.
     *
     * @param mesh           the mesh.
     * @param direction      positive Cartesian direction: for each cell, the neighbour in this direction
     *                       defines the interface. In 2D, {1,0} gives the interfaces with the right
     *                       neighbour, {0,1} the interfaces with the top neighbour.
     * @param f              callback with the signature `void f(auto& cell, auto& comput_cells)`, where
     *                       'cell' is the inner cell at the boundary and 'comput_cells' is the array containing
     *                       the inner cell and the outside ghost.
     */
    template <Run run_type = Run::Sequential, Get get_type = Get::Cells, class Mesh, class Func>
    void for_each_boundary_interface__both_directions(const Mesh& mesh, const DirectionVector<Mesh::dim>& direction, Func&& f)
    {
        static constexpr std::size_t dim = Mesh::dim;

        Stencil<2, dim> comput_stencil = in_out_stencil<dim>(direction);
        auto compute_stencil_analyzer  = make_stencil_analyzer(comput_stencil);
        for_each_boundary_interface__both_directions<run_type, get_type>(mesh, direction, compute_stencil_analyzer, std::forward<Func>(f));
    }

    /**
     * Iterates over the boundary interfaces.
     *
     * @param mesh           the mesh.
     * @param f              callback with the signature `void f(auto& cell, auto& comput_cells)`, where
     *                       'cell' is the inner cell at the boundary and 'comput_cells' is the array containing
     *                       the inner cell and the outside ghost.
     */
    template <Run run_type = Run::Sequential, Get get_type = Get::Cells, class Mesh, class Func>
    void for_each_boundary_interface(const Mesh& mesh, Func&& f)
    {
        static constexpr std::size_t dim = Mesh::dim;

        for (std::size_t d = 0; d < dim; ++d)
        {
            if (!mesh.periodicity()[d])
            {
                DirectionVector<Mesh::dim> direction;
                direction.fill(0);
                direction[d] = 1;
                for_each_boundary_interface__both_directions<run_type, get_type>(mesh, direction, std::forward<Func>(f));
            }
        }
    }

}
