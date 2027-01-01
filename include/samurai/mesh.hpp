// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <tuple>
#include <utility>

#include <fmt/format.h>

#include <stdexcept>

#include "cell_array.hpp"
#include "cell_list.hpp"
#include "domain.hpp"
#include "domain_builder.hpp"
#include "mesh_config.hpp"
#include "mpi/exchange_plan.hpp"
#include "mpi/level_bounding_boxes.hpp"
#include "mpi/neighbour_exchange.hpp"
#include "mpi/neighbourhood_scope.hpp"
#include "mpi/outer_ghost_owner.hpp"
#include "periodic_directions.hpp"
#include "petsc/cell_ownership.hpp"
#include "static_algorithm.hpp"
#include "stencil.hpp"
#include "subset/node.hpp"
#include "tables/entry_table.hpp"
#include "timers.hpp"

#ifdef SAMURAI_WITH_MPI
#include <boost/serialization/vector.hpp>

#include "mpi/subdomain_bbox.hpp"
#include <boost/mpi.hpp>
#include <boost/mpi/cartesian_communicator.hpp>
namespace mpi = boost::mpi;
#endif

namespace samurai
{
    template <class Config>
    struct get_mesh_id;

    template <class Config>
    using get_mesh_id_t = typename get_mesh_id<Config>::type;

    template <class CellArray, class MeshID>
    struct MeshIDArray : private std::array<CellArray, static_cast<std::size_t>(MeshID::count)>
    {
        static constexpr std::size_t size = static_cast<std::size_t>(MeshID::count);
        using base_type                   = std::array<CellArray, size>;
        using base_type::operator[];

        SAMURAI_INLINE const CellArray& operator[](MeshID mesh_id) const
        {
            return operator[](static_cast<std::size_t>(mesh_id));
        }

        SAMURAI_INLINE CellArray& operator[](MeshID mesh_id)
        {
            return operator[](static_cast<std::size_t>(mesh_id));
        }
    };

    /// What a rank holds of the meshes of its neighbours (see Mesh_base::neighbour_meshes_extent()).
    enum class NeighbourMeshExtent
    {
        full, ///< every cell of each mesh id
        halo  ///< the cells near this rank only, at the levels where it is near (see NeighbourhoodScope)
    };

    /// A neighbour of a rank: its rank, the copy of its mesh that this rank holds, and the box of its
    /// subdomain at each level. The copy holds its subdomain whole, and its cells whole or near this
    /// rank only, as Mesh_base::neighbour_meshes_extent() tells.
    template <class MeshType>
    struct MPI_Subdomain
    {
        int rank;
        MeshType mesh;
        LevelBoundingBoxes boxes; // of the subdomain of this neighbour, by level

        MPI_Subdomain(int rank_)
            : rank(rank_)
        {
        }
    };

    template <class D, class Config>
    class Mesh_base
    {
      public:

        using self_type = D;
        using config_t  = Config;

        static constexpr std::size_t dim                  = config_t::dim;
        static constexpr std::size_t max_refinement_level = config_t::max_refinement_level;

        using mesh_id_t  = get_mesh_id_t<D>;
        using interval_t = typename config_t::interval_t;
        using value_t    = typename interval_t::value_t;
        using index_t    = typename interval_t::index_t;

        using cl_type  = CellList<dim, interval_t, max_refinement_level>;
        using lcl_type = typename cl_type::lcl_type;

        using ca_type  = CellArray<dim, interval_t, max_refinement_level>;
        using lca_type = typename ca_type::lca_type;
        using cell_t   = typename ca_type::cell_t;

        using coords_t = typename lca_type::coords_t;

        using mesh_interval_t = typename ca_type::lca_type::mesh_interval_t;

        using mesh_t = samurai::MeshIDArray<ca_type, mesh_id_t>;

        using mpi_subdomain_t = MPI_Subdomain<D>;

        using domain_t = Domain<ca_type>;

        using CellOwnership = samurai::petsc::CellOwnership;

        std::size_t nb_cells(mesh_id_t mesh_id = mesh_id_t::reference) const;
        std::size_t nb_cells(std::size_t level, mesh_id_t mesh_id = mesh_id_t::reference) const;

        const ca_type& operator[](mesh_id_t mesh_id) const;
        ca_type& operator[](mesh_id_t mesh_id);

        std::size_t max_level() const;
        std::size_t& max_level();
        std::size_t min_level() const;
        std::size_t& min_level();

        std::size_t graduation_width() const;
        int ghost_width() const;
        int max_stencil_radius() const;
        long long ghost_reach() const;
        // The value of ghost_reach(). A mesh whose ghost construction reaches farther than this bound
        // defines its own: the search of the neighbours and neighbourhood_margin() follow it.
        long long ghost_reach_impl() const;
        double ghost_physical_reach() const;
        auto& cfg() const;
        auto& cfg();

        auto& origin_point() const;
        void set_origin_point(const coords_t& origin_point);
        double scaling_factor() const;
        void set_scaling_factor(double scaling_factor);
        void scale_domain(double domain_scaling_factor);
        double cell_length(std::size_t level) const;
        double min_cell_length() const;
        const lca_type& domain() const;
        const lca_type& domain(std::size_t level) const;
        const ca_type& domain_pyramid() const;
        /// The smallest index of a cell of domain() along each direction, at max_level(): the
        /// domain spans [domain_min_indices()[d], domain_max_indices()[d]) along d. The domain
        /// computes it once, so that reading it does not scan the domain, which is global under
        /// MPI. 0 for an empty domain. Returned by value: the mesh replaces its domain when it
        /// changes (box_like(), set_origin_point(), set_scaling_factor()).
        std::array<value_t, dim> domain_min_indices() const;
        /// One past the largest index of a cell of domain() along each direction, at
        /// max_level() (see domain_min_indices()). 0 for an empty domain.
        std::array<value_t, dim> domain_max_indices() const;
        /// The translation, in cells of `level`, that brings a cell across the domain along the
        /// direction d, from its lower face to its upper face: the extent of the domain along d
        /// at `level`, and 0 along the other directions. It is the period of d when d is
        /// periodic, and does not check that it is. Requires level <= max_level() and d < dim.
        xt::xtensor_fixed<value_t, xt::xshape<dim>> periodic_shift(std::size_t level, std::size_t d) const;
        const lca_type& subdomain() const;
        const lca_type& subdomain(std::size_t level) const;

        // The box of the subdomain of this rank at each level (see mpi/level_bounding_boxes.hpp).
        // Filled when there are several ranks. The neighbours keep theirs in their MPI_Subdomain.
        const LevelBoundingBoxes& subdomain_boxes() const;

        // The margin, in cells of any level, of the exchanges restricted to the neighbourhood: what a
        // rank holds of a mesh never exceeds its subdomain box by more. It covers the ghost reach
        // (2R + 4P + 4, see ghost_reach()) and the graduation (2 (w + 1)), with some room.
        long long neighbourhood_margin() const;

        // The neighbours this mesh exchanges with, and what it sends them (see NeighbourhoodScope):
        // restricted to what lies near them or near their periodic images, within
        // neighbourhood_margin(), except with PETSc (it reads the storage indices of the cells of the
        // neighbours), where it is full. The same on every rank.
        NeighbourhoodScope<dim> neighbourhood_scope() const;

        // The period of each periodic direction of the domain at each level, in cells of the level (see
        // LevelPeriods): empty when no direction is periodic.
        LevelPeriods level_periods() const;

        // What this rank holds of the meshes of its neighbours: halo after the construction of a mesh
        // whose scope is restricted, full after update_mesh_neighbour().
        NeighbourMeshExtent neighbour_meshes_extent() const;

        // Receives the full meshes of the neighbours when this rank holds only their halo, for a reader
        // that needs every cell of them (a load balancing strategy). Collective over the
        // neighbourhoods. The exchange plan does not change: it reads the cells of the halo only.
        void ensure_full_neighbour_meshes();

        // Cuts the full meshes of the neighbours back to the halo that the construction of the mesh
        // leaves, without communication, when the scope is restricted. Does nothing otherwise.
        void release_full_neighbour_meshes();

        // The plan of the exchanges of ghost values and tags with the neighbours, recorded when the
        // mesh is built and checked by every rank (see mpi/exchange_plan.hpp). Empty without MPI.
        const NeighbourExchangePlan& exchange_plan() const;

        void box_like();

        const ca_type& get_union() const;
        bool is_periodic() const;
        bool is_periodic(std::size_t d) const;
        const std::array<bool, dim>& periodicity() const;
        std::vector<mpi_subdomain_t>& mpi_neighbourhood();
        const std::vector<mpi_subdomain_t>& mpi_neighbourhood() const;
        const coords_t& gravity_center() const;
        cl_type
        construct_initial_mesh(const DomainBuilder<dim>& domain_builder, std::size_t start_level, double approx_box_tol, double scaling_factor);
        void compute_scaling_factor(const samurai::DomainBuilder<dim>& domain_builder, double& scaling_factor);

        void swap(Mesh_base& mesh) noexcept;

        // The entry tables recorded on this mesh (see tables/entry_table.hpp). A
        // mesh is built with new cells and no table; adaptation and load
        // balancing swap in a new mesh, whose tables follow it. An update of
        // the neighbour meshes keeps the tables of this mesh, and drops those of
        // the copies it receives.
        const detail::EntryTableStore& entry_tables() const;

        // Drops the entry tables of this mesh: call it after changing the mesh
        // in place through a non-const accessor, so that the next calls record
        // them again from the new cells.
        void clear_entry_tables() noexcept;

        template <typename... T, typename = std::enable_if_t<std::conjunction_v<std::is_convertible<T, value_t>...>, void>>
        const interval_t& get_interval(std::size_t level, const interval_t& interval, T... index) const;
        template <class E>
        const interval_t& get_interval(std::size_t level, const interval_t& interval, const xt::xexpression<E>& index) const;
        template <class E>
        const interval_t& get_interval(std::size_t level, const xt::xexpression<E>& coord) const;

        template <typename... T, typename = std::enable_if_t<std::conjunction_v<std::is_convertible<T, value_t>...>, void>>
        index_t get_index(std::size_t level, value_t i, T... index) const;
        template <class E>
        index_t get_index(std::size_t level, value_t i, const xt::xexpression<E>& others) const;
        template <class E>
        index_t get_index(std::size_t level, const xt::xexpression<E>& coord) const;

        template <typename... T, typename = std::enable_if_t<std::conjunction_v<std::is_convertible<T, value_t>...>, void>>
        cell_t get_cell(std::size_t level, value_t i, T... index) const;
        template <class E>
        cell_t get_cell(std::size_t level, value_t i, const xt::xexpression<E>& index) const;
        template <class E>
        cell_t get_cell(std::size_t level, const xt::xexpression<E>& coord) const;

        // Receive again the copies that this rank holds of the meshes of its neighbours: all of them,
        // full (update_mesh_neighbour), their subdomains, or one cell array, cut to the halo when the
        // scope is restricted (update_meshid_neighbour). Collective over the neighbourhoods.
        //
        // They refresh copies of the same geometry: the cells and the subdomains of every rank are those
        // the mesh was built with. The plan of the exchanges and the entry tables are therefore kept; a
        // debug build checks that the plan read from the copies received is unchanged. Other cells make another mesh: build it, and
        // its constructor finds the neighbourhood, receives the copies and records the plan again.
        void update_mesh_neighbour();
        void update_neighbour_subdomain();
        void update_meshid_neighbour(const mesh_id_t& mesh_id);

        void to_stream(std::ostream& os) const;

        const lca_type& corner(const DirectionVector<dim>& direction) const;
        const lca_type& domain_face(std::size_t level, const DirectionVector<dim>& direction) const;
        /// The ghosts of `level` outside the domain that lie within the ghost width of its faces in
        /// `direction` and in another direction, for the ghost width this mesh was built with (see
        /// Domain::direction_overlap). The reference is into the domain that this mesh shares: valid
        /// as long as the mesh is neither modified nor destroyed.
        /// @throws std::invalid_argument unless `direction` is cartesian
        const lca_type& direction_overlap(std::size_t level, const DirectionVector<dim>& direction) const;
        /// Whether direction_overlap is not empty for some level and direction: false on a box. The
        /// same on every rank.
        bool has_direction_overlaps() const;

        CellOwnership& cell_ownership();
        const CellOwnership& cell_ownership() const;

      protected:

        using derived_type = D;

        Mesh_base() = default; // cppcheck-suppress uninitMemberVar
        explicit Mesh_base(const config_t& config);
        Mesh_base(const ca_type& ca, const self_type& ref_mesh);
        Mesh_base(const cl_type& cl, const self_type& ref_mesh);
        Mesh_base(const cl_type& cl, const config_t& config);
        Mesh_base(const ca_type& ca, const config_t& config);

        Mesh_base(const samurai::Box<double, dim>& b, const config_t& config);
        Mesh_base(const samurai::DomainBuilder<dim>& domain_builder, const config_t& config);

        derived_type& derived_cast() & noexcept;
        const derived_type& derived_cast() const& noexcept;
        derived_type derived_cast() && noexcept;

        mesh_t& cells();

      private:

        void construct_subdomain();
        void construct_subdomain(const self_type& ref_mesh);
        void build_subdomain();
        template <class Index>
        void add_on_max_level(lcl_type& lcl, std::size_t level, const interval_t& i, const Index& index) const;
        bool covers_same_region(const self_type& ref_mesh) const;
        void construct_domain(const coords_t& origin_point, double scaling_factor);
        void publish_domain(ca_type cells, const coords_t& origin_point, double scaling_factor);
        template <class Func>
        void modify_domain(Func&& modify);
        static const std::shared_ptr<const domain_t>& empty_domain();
        void build_pyramid(ca_type& pyramid, const lca_type& reference);
        void construct_union();
        void complete_reference_from_neighbours();
        lca_type outer_ghost_sources(std::size_t fine_level) const;
        void update_sub_mesh();
        void renumbering();
        void find_neighbourhood();

        void compute_gravity_center();

        // Common tail shared by every non-default constructor.
        // exchange_neighbour_meshes() wraps the MPI neighbour exchange, and
        // finalize_mesh() performs the post-construction steps (sub-mesh update,
        // renumbering, origin/scaling propagation, ghost exchange and,
        // under MPI+PETSc, the gravity-center computation).
        void exchange_neighbour_meshes();
        void exchange_neighbour_meshes(const self_type& ref_mesh);
        void exchange_neighbour_cells(std::size_t included, bool with_config);
        void exchange_missing_neighbour_cells();
        void record_exchange_plan();
        void check_neighbour_geometry_kept() const;
        bool restricts_exchanges() const;
        void finalize_mesh(const coords_t& origin_point, double scaling_factor);

        void partition_mesh(std::size_t start_level);
        std::size_t max_nb_cells(std::size_t level) const;

#ifdef SAMURAI_WITH_MPI
        // Helper methods for optimized neighbor finding
        void add_periodic_candidates(const std::vector<mpi_neighbor::SubdomainBoundingBox<dim>>& all_bboxes,
                                     const mpi_neighbor::SubdomainBoundingBox<dim>& my_bbox,
                                     std::set<int>& candidates) const;
#endif

        // Shared with every mesh built on the same domain, never modified in
        // place: see Domain.
        std::shared_ptr<const domain_t> m_domain = empty_domain();
        ca_type m_subdomain;
        LevelBoundingBoxes m_subdomain_boxes;
        mesh_t m_cells;
        ca_type m_union;
        std::vector<mpi_subdomain_t> m_mpi_neighbourhood;
        // What the neighbourhood was found with, besides the subdomains: the configuration of the mesh
        // can change after (see cfg()), and a mesh built from this one keeps the neighbourhood only if
        // these did not change.
        std::array<bool, dim> m_neighbourhood_periodicity{};
        double m_neighbourhood_ghost_reach = 0.;
        coords_t m_gravity_center;

        // The cell arrays (as a bit mask of mesh ids) that the neighbours hold of this mesh while it is
        // finalized, so that the last exchange does not send them again. Zero outside of it.
        std::size_t m_neighbours_hold          = 0;
        NeighbourMeshExtent m_neighbour_meshes = NeighbourMeshExtent::full;
        NeighbourExchangePlan m_exchange_plan;

        config_t m_config;

        detail::EntryTableStore m_entry_tables;

#ifdef SAMURAI_WITH_MPI
        friend class boost::serialization::access;

        template <class Archive>
        void serialize(Archive& ar, const unsigned long)
        {
            for (std::size_t id = 0; id < mesh_t::size; ++id)
            {
                ar& m_cells[id];
            }

            // The domain is the same on every rank: it is not sent.
            ar & m_subdomain;
            ar & m_union;
            ar & m_config;
        }
#endif

#ifdef SAMURAI_WITH_PETSC
        CellOwnership m_cell_ownership;
#endif
    };

    template <class D, class Config>
    SAMURAI_INLINE auto Mesh_base<D, Config>::derived_cast() & noexcept -> derived_type&
    {
        return *static_cast<derived_type*>(this);
    }

    template <class D, class Config>
    SAMURAI_INLINE auto Mesh_base<D, Config>::derived_cast() const& noexcept -> const derived_type&
    {
        return *static_cast<const derived_type*>(this);
    }

    template <class D, class Config>
    SAMURAI_INLINE auto Mesh_base<D, Config>::derived_cast() && noexcept -> derived_type
    {
        return *static_cast<derived_type*>(this);
    }

    template <class D, class Config>
    SAMURAI_INLINE Mesh_base<D, Config>::Mesh_base(const config_t& config)
        : m_config(config)
    {
    }

    template <class D, class Config>
    SAMURAI_INLINE Mesh_base<D, Config>::Mesh_base(const samurai::Box<double, dim>& b, const config_t& config)
        : m_config(config)
    {
        m_config.check_levels();
        if (!b.is_valid())
        {
            std::ostringstream box;
            box << b;
            throw std::invalid_argument(
                fmt::format("The box {} is empty: its min corner must be below its max corner in every direction.", box.str()));
        }
        lca_type domain_ref(m_config.start_level(), b, m_config.approx_box_tol(), m_config.scaling_factor());
        ca_type domain_cells;
        build_pyramid(domain_cells, domain_ref);
        publish_domain(std::move(domain_cells), domain_ref.origin_point(), domain_ref.scaling_factor());

#ifdef SAMURAI_WITH_MPI
        partition_mesh(m_config.start_level());
#else
        this->m_cells[mesh_id_t::cells][m_config.start_level()] = domain_pyramid()[m_config.start_level()];
#endif

        construct_subdomain();
        exchange_neighbour_meshes();
        finalize_mesh(domain_ref.origin_point(), domain_ref.scaling_factor());
    }

    template <class D, class Config>
    Mesh_base<D, Config>::Mesh_base([[maybe_unused]] const samurai::DomainBuilder<dim>& domain_builder, const config_t& config)
        : m_config(config)
    {
        m_config.check_levels();
        if (std::any_of(config.periodic().begin(),
                        config.periodic().end(),
                        [](bool b)
                        {
                            return b;
                        }))
        {
            throw std::runtime_error("Periodicity is not implemented with DomainBuilder.");
        }

        double scaling_factor_ = m_config.scaling_factor();
        compute_scaling_factor(domain_builder, scaling_factor_);
        m_config.scaling_factor() = scaling_factor_;

        // Build the domain by adding and removing boxes: every rank builds the same one.
        cl_type domain_cl = construct_initial_mesh(domain_builder,
                                                   m_config.start_level(),
                                                   m_config.approx_box_tol(),
                                                   m_config.scaling_factor());
        ca_type domain_cells;
        build_pyramid(domain_cells, lca_type{domain_cl[m_config.start_level()]});
        publish_domain(std::move(domain_cells), domain_builder.origin_point(), m_config.scaling_factor());

#ifdef SAMURAI_WITH_MPI
        partition_mesh(m_config.start_level());
#else
        m_cells[mesh_id_t::cells][m_config.start_level()] = domain_pyramid()[m_config.start_level()];
#endif

        construct_subdomain();
        exchange_neighbour_meshes();
        finalize_mesh(domain_builder.origin_point(), m_config.scaling_factor());
    }

    template <class D, class Config>
    SAMURAI_INLINE Mesh_base<D, Config>::Mesh_base(const cl_type& cl, const config_t& config)
        : Mesh_base(ca_type{cl, false}, config)
    {
    }

    template <class D, class Config>
    SAMURAI_INLINE Mesh_base<D, Config>::Mesh_base(const ca_type& ca, const config_t& config)
        : m_config(config)
    {
        m_cells[mesh_id_t::cells] = ca;

        construct_subdomain();
        construct_domain(ca.origin_point(), ca.scaling_factor());
        exchange_neighbour_meshes();
        finalize_mesh(ca.origin_point(), ca.scaling_factor());
    }

    template <class D, class Config>
    SAMURAI_INLINE Mesh_base<D, Config>::Mesh_base(const ca_type& ca, const self_type& ref_mesh)
        : m_domain(ref_mesh.m_domain)
        , m_config(ref_mesh.m_config)
    {
        m_cells[mesh_id_t::cells] = ca;

        // The configuration of ref_mesh may have changed since its domain was built (see cfg()).
        // ref_mesh keeps its domain: this mesh takes a copy, with the overlaps of its ghost width.
        if (m_domain->ghost_width() != ghost_width())
        {
            modify_domain(
                [&](domain_t& copy)
                {
                    copy.set_ghost_width(ghost_width());
                });
        }
        construct_subdomain(ref_mesh);
        exchange_neighbour_meshes(ref_mesh);
        finalize_mesh(ref_mesh.origin_point(), ref_mesh.scaling_factor());
    }

    template <class D, class Config>
    SAMURAI_INLINE Mesh_base<D, Config>::Mesh_base(const cl_type& cl, const self_type& ref_mesh)
        : Mesh_base(ca_type{cl, false}, ref_mesh)
    {
    }

    template <class D, class Config>
    SAMURAI_INLINE void Mesh_base<D, Config>::exchange_neighbour_meshes()
    {
        ScopedTimer timer("exchange neighbour meshes");
#ifdef SAMURAI_WITH_MPI
        find_neighbourhood();
        update_neighbour_subdomain();
#endif
    }

    // The mesh of the cells `ca` adapted from ref_mesh: the neighbourhood is that of ref_mesh when
    // no subdomain changed, as it is without load balancing (the adaptation never moves a cell
    // from a rank to another), and found again otherwise. It is found again too when the periodicity
    // or the ghost reach differ from those it was found with: the configuration of ref_mesh, copied
    // here, may have changed since (mesh.cfg().periodic(true); mesh = {cells, mesh};).
    template <class D, class Config>
    SAMURAI_INLINE void Mesh_base<D, Config>::exchange_neighbour_meshes([[maybe_unused]] const self_type& ref_mesh)
    {
        // The timer covers the decision too: its reduction waits for the slowest rank.
        ScopedTimer timer("exchange neighbour meshes");
#ifdef SAMURAI_WITH_MPI
        mpi::communicator world;
        bool unchanged = true;
        if (world.size() > 1)
        {
            // The ghost reach is part of what decides who the neighbours are, and it can change with
            // the subdomain unchanged: the coarsening of cells that exposes a coarser level enlarges it.
            const bool same_here = m_subdomain[max_level()] == ref_mesh.m_subdomain[max_level()]
                                && periodicity() == ref_mesh.m_neighbourhood_periodicity
                                && ghost_physical_reach() == ref_mesh.m_neighbourhood_ghost_reach;
            unchanged = mpi::all_reduce(world, same_here, std::logical_and<bool>());
        }
        if (!unchanged)
        {
            find_neighbourhood();
            update_neighbour_subdomain();
            return;
        }
        // The cells of the neighbours are received again while the mesh is finalized: what is kept is
        // what tells who they are and where they are.
        m_neighbourhood_periodicity = ref_mesh.m_neighbourhood_periodicity;
        m_neighbourhood_ghost_reach = ref_mesh.m_neighbourhood_ghost_reach;
        m_mpi_neighbourhood.reserve(ref_mesh.m_mpi_neighbourhood.size());
        for (const auto& neighbour : ref_mesh.m_mpi_neighbourhood)
        {
            auto& kept            = m_mpi_neighbourhood.emplace_back(neighbour.rank);
            kept.boxes            = neighbour.boxes;
            kept.mesh.m_subdomain = neighbour.mesh.m_subdomain;
            kept.mesh.m_domain    = m_domain;
            kept.mesh.m_config    = neighbour.mesh.m_config;
        }
#endif
    }

    template <class D, class Config>
    SAMURAI_INLINE void Mesh_base<D, Config>::finalize_mesh(const coords_t& origin_point, double scaling_factor)
    {
        // The cells are built here: no table and no plan recorded before may stay.
        m_entry_tables.clear();
        m_exchange_plan   = {};
        m_neighbours_hold = 0;
        construct_union();
        update_meshid_neighbour(mesh_id_t::cells);
        update_sub_mesh();
        complete_reference_from_neighbours();
        renumbering();
        set_origin_point(origin_point);
        set_scaling_factor(scaling_factor);
        if (restricts_exchanges())
        {
            exchange_missing_neighbour_cells();
        }
        else
        {
            update_mesh_neighbour();
        }
        record_exchange_plan();
#if defined(SAMURAI_WITH_MPI) && defined(SAMURAI_WITH_PETSC)
        compute_gravity_center();
#endif
    }

    // The plan of the exchanges with the neighbours, from the cells of this mesh and of the copies of
    // the neighbours, which are final. Collective: the ranks check that they agree on what they
    // exchange, and abort with a message otherwise, since a rank would wait for a message that does
    // not come. It is recorded here only, from what every rank holds at the same point of the
    // construction of a mesh, never from a cache that a rank may have dropped.
    template <class D, class Config>
    void Mesh_base<D, Config>::record_exchange_plan()
    {
#ifdef SAMURAI_WITH_MPI
        ScopedTimer timer("record_exchange_plan");
        const auto scope  = neighbourhood_scope();
        m_exchange_plan   = make_exchange_plan(derived_cast(), scope);
        auto disagreement = detail::check_exchange_plan(m_exchange_plan, derived_cast(), scope);
#ifndef NDEBUG
        // the same cells, not only as many (see detail::check_exchange_plan_cells), once every rank knows
        // that the numbers agree: the messages of the check have the sizes of the plan
        if (!mpi::all_reduce(mpi::communicator(), !disagreement.empty(), std::logical_or<>()))
        {
            disagreement = detail::check_exchange_plan_cells(derived_cast());
        }
#endif
        if (!disagreement.empty())
        {
            mpi::communicator world;
            std::cerr << "samurai: rank " << world.rank() << " " << disagreement << "." << std::endl;
            world.abort(1);
        }
#endif
    }

    // Two kinds of cells that the neighbours hold are added to the reference,
    // so that every rank computes the ghosts outside the domain as a single
    // process would, whatever the partition:
    //
    // 1. The ghosts outside the domain that a neighbour holds and that this
    //    rank owns (see for_each_owned_outer_ghosts). A neighbour receives such
    //    a ghost from its owner only, and only when both hold it: the
    //    adaptation reads ghosts from level min_level - 1 on, and a rank whose
    //    own cells are much finer near the boundary reads none of the coarse
    //    ghosts it owns there, so without this nobody would fill them.
    // 2. The children of the ghosts outside the domain filled from their
    //    children (project_bc, project_corner_below), which average or copy the
    //    children found in the reference. Sequentially, these are the children
    //    of the global reference, which is the union of the references of all
    //    the ranks. The children held by a neighbour only are added.
    template <class D, class Config>
    void Mesh_base<D, Config>::complete_reference_from_neighbours()
    {
#ifdef SAMURAI_WITH_MPI
        if (m_mpi_neighbourhood.empty())
        {
            return;
        }
        ScopedTimer timer("complete_reference_from_neighbours");
        update_meshid_neighbour(mesh_id_t::reference);

        // 1. the ghosts outside the domain that a neighbour holds and this rank owns, added first: their
        // children are looked for below
        {
            const auto& ref = m_cells[mesh_id_t::reference];
            cl_type owned(ref.origin_point(), ref.scaling_factor());
            bool added_owned = false;
            for (std::size_t level = ref.min_level(); level <= max_level(); ++level)
            {
                const auto delegated = outer_layers_delegated(*this, level);
                for (const auto& neighbour : m_mpi_neighbourhood)
                {
                    for_each_owned_outer_ghosts(*this,
                                                level,
                                                delegated,
                                                subdomain(level),
                                                neighbour.mesh[mesh_id_t::reference][level],
                                                [&](auto&& owned_ghosts)
                                                {
                                                    difference(owned_ghosts, ref[level])(
                                                        [&](const auto& i, const auto& index)
                                                        {
                                                            owned[level][index].add_interval(i);
                                                            added_owned = true;
                                                        });
                                                });
                }
            }
            if (added_owned)
            {
                for_each_interval(ref,
                                  [&](std::size_t level, const auto& i, const auto& index)
                                  {
                                      owned[level][index].add_interval(i);
                                  });
                m_cells[mesh_id_t::reference] = {owned, false};
            }
        }

        // 2. the children of the ghosts outside the domain that only a neighbour holds
        const auto& ref = m_cells[mesh_id_t::reference];
        cl_type cell_list(ref.origin_point(), ref.scaling_factor());
        bool added = false;
        for (std::size_t level = ref.min_level() + 1; level <= max_level(); ++level)
        {
            const auto children = outer_ghost_sources(level);
            for (const auto& neighbour : m_mpi_neighbourhood)
            {
                auto missing = difference(intersection(children, neighbour.mesh[mesh_id_t::reference][level]), ref[level]);
                missing(
                    [&](const auto& i, const auto& index)
                    {
                        cell_list[level][index].add_interval(i);
                        added = true;
                    });
            }
        }
        if (added)
        {
            for_each_interval(ref,
                              [&](std::size_t level, const auto& i, const auto& index)
                              {
                                  cell_list[level][index].add_interval(i);
                              });
            m_cells[mesh_id_t::reference] = {cell_list, false};
        }
#endif
    }

    template <class D, class Config>
    void Mesh_base<D, Config>::compute_scaling_factor(const samurai::DomainBuilder<dim>& domain_builder, double& scaling_factor)
    {
        // We need to be able to apply the BC at all levels (between min_level and max_level, but not under min_level
        // since the BC are only apply near real cells).
        // If there is a hole that isn't large enough to have enough ghosts to apply the BC, we need to refine the mesh.
        // (Otherwise, some ghosts at the end of the stencil will infact be cells on the other side of the hole.)
        // Another constraint (that will be lifted in the future): as we simultaneously apply the BC on both positive and
        // negartive directions, we actually need 2 times the stencil width inside the hole.

        // min_level where the BC can be applied
        std::size_t min_level_bc = min_level();
        if (scaling_factor <= 0)
        {
            scaling_factor = domain_builder.largest_subdivision();

            auto largest_cell_length = samurai::cell_length(scaling_factor, min_level_bc);
            for (const auto& box : domain_builder.removed_boxes())
            {
                while (box.min_length() < 2 * largest_cell_length * max_stencil_radius())
                {
                    scaling_factor /= 2;
                    largest_cell_length /= 2;
                }
            }
        }
        else
        {
            auto largest_cell_length = samurai::cell_length(scaling_factor, min_level_bc);
            for (const auto& box : domain_builder.removed_boxes())
            {
                if (box.min_length() < 2 * largest_cell_length * max_stencil_radius())
                {
                    std::cerr << "The hole " << box << " is too small to apply the BC at level " << min_level_bc
                              << " with the given scaling factor. We need to be able to construct " << (2 * max_stencil_radius())
                              << " ghosts in each direction inside the hole." << std::endl;
                    std::cerr << "Please choose a smaller scaling factor or enlarge the hole." << std::endl;
                    std::exit(1);
                }
            }
        }
    }

    template <class D, class Config>
    auto Mesh_base<D, Config>::construct_initial_mesh(const samurai::DomainBuilder<dim>& domain_builder,
                                                      std::size_t start_level,
                                                      double approx_box_tol,
                                                      double scaling_factor) -> cl_type
    {
        // Build the domain by adding and removing boxes

        auto origin_point_ = domain_builder.origin_point();

        cl_type domain_cl(origin_point_, scaling_factor);

        for (const auto& box : domain_builder.added_boxes())
        {
            lca_type box_lca(start_level, box, origin_point_, approx_box_tol, scaling_factor);
            lca_type current_domain_lca(domain_cl[start_level]);
            auto new_domain_set = union_(current_domain_lca, box_lca);
            domain_cl           = cl_type(origin_point_, scaling_factor);
            new_domain_set(
                [&](const auto& i, const auto& index)
                {
                    domain_cl[start_level][index].add_interval({i});
                });
        }
        for (const auto& box : domain_builder.removed_boxes())
        {
            lca_type hole_lca(start_level, box, origin_point_, approx_box_tol, scaling_factor);
            lca_type current_domain_lca(domain_cl[start_level]);
            auto new_domain_set = difference(current_domain_lca, hole_lca);
            domain_cl           = cl_type(origin_point_, scaling_factor);
            new_domain_set(
                [&](const auto& i, const auto& index)
                {
                    domain_cl[start_level][index].add_interval({i});
                });
        }

        return domain_cl;
    }

    template <class D, class Config>
    SAMURAI_INLINE auto Mesh_base<D, Config>::cells() -> mesh_t&
    {
        return m_cells;
    }

    template <class D, class Config>
    SAMURAI_INLINE std::size_t Mesh_base<D, Config>::max_nb_cells(std::size_t level) const
    {
        if (m_cells[mesh_id_t::reference][level][0].empty())
        {
            return 0;
        }
        auto last_xinterval = m_cells[mesh_id_t::reference][level][0].back();
        return static_cast<std::size_t>(static_cast<index_t>(last_xinterval.start) + last_xinterval.index) + last_xinterval.size();
    }

    template <class D, class Config>
    SAMURAI_INLINE std::size_t Mesh_base<D, Config>::nb_cells(mesh_id_t mesh_id) const
    {
        return (mesh_id == mesh_id_t::reference) ? max_nb_cells(m_cells[mesh_id].max_level()) : m_cells[mesh_id].nb_cells();
    }

    template <class D, class Config>
    SAMURAI_INLINE std::size_t Mesh_base<D, Config>::nb_cells(std::size_t level, mesh_id_t mesh_id) const
    {
        return (mesh_id == mesh_id_t::reference) ? max_nb_cells(level) : m_cells[mesh_id][level].nb_cells();
    }

    template <class D, class Config>
    SAMURAI_INLINE auto Mesh_base<D, Config>::operator[](mesh_id_t mesh_id) const -> const ca_type&
    {
        return m_cells[mesh_id];
    }

    template <class D, class Config>
    SAMURAI_INLINE auto Mesh_base<D, Config>::operator[](mesh_id_t mesh_id) -> ca_type&
    {
        return m_cells[mesh_id];
    }

    template <class D, class Config>
    SAMURAI_INLINE std::size_t Mesh_base<D, Config>::max_level() const
    {
        return m_config.max_level();
    }

    template <class D, class Config>
    SAMURAI_INLINE std::size_t& Mesh_base<D, Config>::max_level()
    {
        return m_config.max_level();
    }

    template <class D, class Config>
    SAMURAI_INLINE std::size_t Mesh_base<D, Config>::min_level() const
    {
        return m_config.min_level();
    }

    template <class D, class Config>
    SAMURAI_INLINE std::size_t& Mesh_base<D, Config>::min_level()
    {
        return m_config.min_level();
    }

    template <class D, class Config>
    SAMURAI_INLINE std::size_t Mesh_base<D, Config>::graduation_width() const
    {
        return m_config.graduation_width();
    }

    template <class D, class Config>
    SAMURAI_INLINE int Mesh_base<D, Config>::ghost_width() const
    {
        return m_config.ghost_width();
    }

    template <class D, class Config>
    SAMURAI_INLINE int Mesh_base<D, Config>::max_stencil_radius() const
    {
        return m_config.max_stencil_radius();
    }

    /**
     * Reach of the ghost construction, in cells of the level of the cells that
     * give the ghosts: cells of a level l give no ghost to a subdomain that is
     * this number of cells of level l away from them, or farther.
     */
    template <class D, class Config>
    SAMURAI_INLINE long long Mesh_base<D, Config>::ghost_reach() const
    {
        return derived_cast().ghost_reach_impl();
    }

    /**
     * Bound of the reach for the ghost constructions of samurai, with
     * R = max_stencil_radius and P = prediction_stencil_radius.
     *
     * MRMesh:
     *  - scheme ghosts: the cells and the subdomain are both expanded by R
     *    cells at level l, hence an interaction range of up to 2R cells of
     *    level l between real cells;
     *  - prediction ghosts (only when min_level != max_level): expansion by P
     *    cells at levels l-1 and l-2 around the already R-expanded cells, plus
     *    the outward rounding of the .on(l-1)/.on(l-2) projections: R + 4P + 2
     *    cells of level l one level below (the ghosts outside the domain are
     *    kept up to P cells from the subdomain) and 4P + 3 two levels below.
     *
     * amr::Mesh: its ghosts are those of its own cells, within
     * W = max(R, P) cells at level l, and W + 2P + 1 cells of level l for the
     * parents of the ghosts that are predicted.
     *
     * All are bounded by 2R + 4P + 4.
     */
    template <class D, class Config>
    SAMURAI_INLINE long long Mesh_base<D, Config>::ghost_reach_impl() const
    {
        const int prediction_radius = (min_level() != max_level()) ? config_t::prediction_stencil_radius : 0;
        return (2LL * max_stencil_radius()) + (4LL * prediction_radius) + 4;
    }

    /**
     * Physical reach of the ghost construction around the local cells, used by
     * find_neighbourhood() to decide which ranks must be MPI neighbours: any
     * rank owning cells closer than this distance may contribute values to our
     * ghosts (and conversely), even when a thin third subdomain lies in
     * between.
     *
     * It is ghost_reach() evaluated at the coarsest level locally present
     * (largest cells, hence the largest physical footprint). Overestimation
     * only costs a few extra neighbours in the exchange lists.
     */
    template <class D, class Config>
    SAMURAI_INLINE double Mesh_base<D, Config>::ghost_physical_reach() const
    {
        const auto& my_cells = m_cells[mesh_id_t::cells];
        if (my_cells.nb_cells() == 0)
        {
            return 0.;
        }
        return static_cast<double>(ghost_reach()) * cell_length(my_cells.min_level());
    }

    template <class D, class Config>
    SAMURAI_INLINE auto& Mesh_base<D, Config>::cfg() const
    {
        return m_config;
    }

    template <class D, class Config>
    SAMURAI_INLINE auto& Mesh_base<D, Config>::cfg()
    {
        return m_config;
    }

    template <class D, class Config>
    SAMURAI_INLINE auto& Mesh_base<D, Config>::origin_point() const
    {
        return domain_pyramid().origin_point();
    }

    template <class D, class Config>
    SAMURAI_INLINE void Mesh_base<D, Config>::set_origin_point(const coords_t& origin_point)
    {
        if (origin_point != this->origin_point())
        {
            modify_domain(
                [&](domain_t& copy)
                {
                    copy.set_origin_point(origin_point);
                });
        }
        m_subdomain.set_origin_point(origin_point);
        m_union.set_origin_point(origin_point);
        for (std::size_t i = 0; i < static_cast<std::size_t>(mesh_id_t::count); ++i)
        {
            m_cells[i].set_origin_point(origin_point);
        }
    }

    template <class D, class Config>
    SAMURAI_INLINE double Mesh_base<D, Config>::scaling_factor() const
    {
        return domain_pyramid().scaling_factor();
    }

    template <class D, class Config>
    SAMURAI_INLINE void Mesh_base<D, Config>::set_scaling_factor(double scaling_factor)
    {
        if (scaling_factor != this->scaling_factor())
        {
            modify_domain(
                [&](domain_t& copy)
                {
                    copy.set_scaling_factor(scaling_factor);
                });
        }
        m_subdomain.set_scaling_factor(scaling_factor);
        m_union.set_scaling_factor(scaling_factor);
        for (std::size_t i = 0; i < static_cast<std::size_t>(mesh_id_t::count); ++i)
        {
            m_cells[i].set_scaling_factor(scaling_factor);
        }
    }

    template <class D, class Config>
    SAMURAI_INLINE void Mesh_base<D, Config>::scale_domain(double domain_scaling_factor)
    {
        set_scaling_factor(domain_scaling_factor * scaling_factor());
    }

    template <class D, class Config>
    SAMURAI_INLINE double Mesh_base<D, Config>::cell_length(std::size_t level) const
    {
        return samurai::cell_length(scaling_factor(), level);
    }

    template <class D, class Config>
    SAMURAI_INLINE double Mesh_base<D, Config>::min_cell_length() const
    {
        return cell_length(max_level());
    }

    template <class D, class Config>
    SAMURAI_INLINE auto Mesh_base<D, Config>::domain() const -> const lca_type&
    {
        return domain_pyramid()[max_level()];
    }

    template <class D, class Config>
    SAMURAI_INLINE auto Mesh_base<D, Config>::domain(std::size_t level) const -> const lca_type&
    {
        return domain_pyramid()[level];
    }

    // Whole-domain pyramid: the domain represented at every level (domain_pyramid()[level]
    // is precomputed for all levels). Exposed so that consumers needing the domain
    // at several levels - e.g. make_graduation - can index domain[level] directly
    // instead of projecting the finest-level domain with self(domain).on(level).
    template <class D, class Config>
    SAMURAI_INLINE auto Mesh_base<D, Config>::domain_pyramid() const -> const ca_type&
    {
        return m_domain->cells();
    }

    template <class D, class Config>
    SAMURAI_INLINE auto Mesh_base<D, Config>::domain_min_indices() const -> std::array<value_t, dim>
    {
        return m_domain->min_indices();
    }

    template <class D, class Config>
    SAMURAI_INLINE auto Mesh_base<D, Config>::domain_max_indices() const -> std::array<value_t, dim>
    {
        return m_domain->max_indices();
    }

    template <class D, class Config>
    SAMURAI_INLINE auto
    Mesh_base<D, Config>::periodic_shift(std::size_t level, std::size_t d) const -> xt::xtensor_fixed<value_t, xt::xshape<dim>>
    {
        const auto min_indices = domain_min_indices();
        const auto max_indices = domain_max_indices();
        xt::xtensor_fixed<value_t, xt::xshape<dim>> shift;
        shift.fill(0);
        shift[d] = (max_indices[d] - min_indices[d]) >> (max_level() - level);
        return shift;
    }

    template <class D, class Config>
    SAMURAI_INLINE auto Mesh_base<D, Config>::subdomain() const -> const lca_type&
    {
        return m_subdomain[max_level()];
    }

    template <class D, class Config>
    SAMURAI_INLINE auto Mesh_base<D, Config>::subdomain(std::size_t level) const -> const lca_type&
    {
        return m_subdomain[level];
    }

    template <class D, class Config>
    SAMURAI_INLINE auto Mesh_base<D, Config>::subdomain_boxes() const -> const LevelBoundingBoxes&
    {
        return m_subdomain_boxes;
    }

    template <class D, class Config>
    SAMURAI_INLINE long long Mesh_base<D, Config>::neighbourhood_margin() const
    {
        const long long reach   = (2LL * max_stencil_radius()) + (4LL * config_t::prediction_stencil_radius) + 8;
        const long long grading = 2LL * (static_cast<long long>(graduation_width()) + 1);
        // the first bound covers the default ghost_reach(), the last one that of a mesh that defines its own
        return std::max({reach, grading, ghost_reach() + 4});
    }

    template <class D, class Config>
    SAMURAI_INLINE bool Mesh_base<D, Config>::restricts_exchanges() const
    {
#if defined(SAMURAI_WITH_MPI) && !defined(SAMURAI_WITH_PETSC)
        return true;
#else
        return false;
#endif
    }

    // The period of each periodic direction at each level: the extent of the domain, a box, at the
    // level, by which the periodic ghosts translate their images (see detail::PeriodicBands).
    template <class D, class Config>
    SAMURAI_INLINE LevelPeriods Mesh_base<D, Config>::level_periods() const
    {
        LevelPeriods periods;
        if (!is_periodic())
        {
            return periods;
        }
        periods.resize(ca_type::max_size + 1, {0, 0, 0});
        for (std::size_t level = 0; level <= std::min<std::size_t>(max_level(), ca_type::max_size); ++level)
        {
            for (std::size_t d = 0; d < dim; ++d)
            {
                if (is_periodic(d))
                {
                    periods[level][d] = static_cast<long long>(periodic_shift(level, d)[d]);
                }
            }
        }
        return periods;
    }

    template <class D, class Config>
    SAMURAI_INLINE auto Mesh_base<D, Config>::neighbourhood_scope() const -> NeighbourhoodScope<dim>
    {
        return restricts_exchanges() ? NeighbourhoodScope<dim>::restricted(m_subdomain_boxes, neighbourhood_margin(), level_periods())
                                     : NeighbourhoodScope<dim>::full();
    }

    template <class D, class Config>
    SAMURAI_INLINE NeighbourMeshExtent Mesh_base<D, Config>::neighbour_meshes_extent() const
    {
        return m_neighbour_meshes;
    }

    template <class D, class Config>
    SAMURAI_INLINE void Mesh_base<D, Config>::ensure_full_neighbour_meshes()
    {
        if (m_neighbour_meshes != NeighbourMeshExtent::full)
        {
            update_mesh_neighbour();
        }
    }

    template <class D, class Config>
    SAMURAI_INLINE void Mesh_base<D, Config>::release_full_neighbour_meshes()
    {
        if (!restricts_exchanges() || m_mpi_neighbourhood.empty() || m_neighbour_meshes != NeighbourMeshExtent::full)
        {
            return;
        }
        // What each neighbour sends of its cells when the mesh is built (see exchange_neighbour_cells),
        // decided from its own scope, which this rank holds: its boxes, the same margin and periods.
        const auto scope = neighbourhood_scope();
        for (auto& neighbour : m_mpi_neighbourhood)
        {
            const auto theirs = scope.of_neighbour(neighbour.boxes);
            for (std::size_t id = 0; id < mesh_t::size; ++id)
            {
                auto& copy_of_id = neighbour.mesh.m_cells[id];
                for (std::size_t level = 0; level <= ca_type::max_size; ++level)
                {
                    auto& copy_of_level = copy_of_id[level];
                    copy_of_level       = theirs.shares_cells_with(m_subdomain_boxes, level)
                                            ? theirs.cut_for(copy_of_level, m_subdomain_boxes, level)
                                            : lca_type(level, copy_of_level.origin_point(), copy_of_level.scaling_factor());
                }
            }
            // the halo has no union cells (exchange_neighbour_cells does not send them)
            neighbour.mesh.m_union = ca_type{};
            neighbour.mesh.clear_entry_tables(); // the cells were changed in place
        }
        m_neighbour_meshes = NeighbourMeshExtent::halo;
    }

    template <class D, class Config>
    SAMURAI_INLINE auto Mesh_base<D, Config>::exchange_plan() const -> const NeighbourExchangePlan&
    {
        return m_exchange_plan;
    }

    // The contract of the updates of the neighbour copies: once the plan is recorded, the copies they
    // receive give the same plan. Debug builds only: it records the plan again.
    template <class D, class Config>
    void Mesh_base<D, Config>::check_neighbour_geometry_kept() const
    {
#if defined(SAMURAI_WITH_MPI) && !defined(NDEBUG)
        if (m_exchange_plan.recorded())
        {
            assert(make_exchange_plan(derived_cast(), neighbourhood_scope()) == m_exchange_plan
                   && "an update of the neighbour meshes received another geometry: build a new mesh instead");
        }
#endif
    }

    template <class D, class Config>
    SAMURAI_INLINE void Mesh_base<D, Config>::box_like()
    {
        modify_domain(
            [&](domain_t& copy)
            {
                copy.box_like(min_level(), max_level());
            });
    }

    template <class D, class Config>
    SAMURAI_INLINE auto Mesh_base<D, Config>::get_union() const -> const ca_type&
    {
        return m_union;
    }

    template <class D, class Config>
    template <typename... T, typename U>
    SAMURAI_INLINE auto
    Mesh_base<D, Config>::get_interval(std::size_t level, const interval_t& interval, T... index) const -> const interval_t&
    {
        return m_cells[mesh_id_t::reference].get_interval(level, interval, index...);
    }

    template <class D, class Config>
    template <class E>
    SAMURAI_INLINE auto Mesh_base<D, Config>::get_interval(std::size_t level,
                                                           const interval_t& interval,
                                                           const xt::xexpression<E>& index) const -> const interval_t&
    {
        return m_cells[mesh_id_t::reference].get_interval(level, interval, index);
    }

    template <class D, class Config>
    template <class E>
    SAMURAI_INLINE auto Mesh_base<D, Config>::get_interval(std::size_t level, const xt::xexpression<E>& coord) const -> const interval_t&
    {
        return m_cells[mesh_id_t::reference].get_interval(level, coord);
    }

    template <class D, class Config>
    template <typename... T, typename U>
    SAMURAI_INLINE auto Mesh_base<D, Config>::get_index(std::size_t level, value_t i, T... index) const -> index_t
    {
        return m_cells[mesh_id_t::reference].get_index(level, i, index...);
    }

    template <class D, class Config>
    template <class E>
    SAMURAI_INLINE auto Mesh_base<D, Config>::get_index(std::size_t level, value_t i, const xt::xexpression<E>& others) const -> index_t
    {
        return m_cells[mesh_id_t::reference].get_index(level, i, others);
    }

    template <class D, class Config>
    template <class E>
    SAMURAI_INLINE auto Mesh_base<D, Config>::get_index(std::size_t level, const xt::xexpression<E>& coord) const -> index_t
    {
        return m_cells[mesh_id_t::reference].get_index(level, coord);
    }

    template <class D, class Config>
    template <typename... T, typename U>
    SAMURAI_INLINE auto Mesh_base<D, Config>::get_cell(std::size_t level, value_t i, T... index) const -> cell_t
    {
        return m_cells[mesh_id_t::reference].get_cell(level, i, index...);
    }

    template <class D, class Config>
    template <class E>
    SAMURAI_INLINE auto Mesh_base<D, Config>::get_cell(std::size_t level, value_t i, const xt::xexpression<E>& index) const -> cell_t
    {
        return m_cells[mesh_id_t::reference].get_cell(level, i, index);
    }

    template <class D, class Config>
    template <class E>
    SAMURAI_INLINE auto Mesh_base<D, Config>::get_cell(std::size_t level, const xt::xexpression<E>& coord) const -> cell_t
    {
        return m_cells[mesh_id_t::reference].get_cell(level, coord);
    }

    template <class D, class Config>
    SAMURAI_INLINE bool Mesh_base<D, Config>::is_periodic() const
    {
        return std::any_of(m_config.periodic().cbegin(),
                           m_config.periodic().cend(),
                           [](bool v)
                           {
                               return v;
                           });
    }

    template <class D, class Config>
    SAMURAI_INLINE bool Mesh_base<D, Config>::is_periodic(std::size_t d) const
    {
        return m_config.periodic(d);
    }

    template <class D, class Config>
    SAMURAI_INLINE auto Mesh_base<D, Config>::periodicity() const -> const std::array<bool, dim>&
    {
        return m_config.periodic();
    }

    template <class D, class Config>
    SAMURAI_INLINE auto Mesh_base<D, Config>::mpi_neighbourhood() -> std::vector<mpi_subdomain_t>&
    {
        return m_mpi_neighbourhood;
    }

    template <class D, class Config>
    SAMURAI_INLINE auto Mesh_base<D, Config>::mpi_neighbourhood() const -> const std::vector<mpi_subdomain_t>&
    {
        return m_mpi_neighbourhood;
    }

    template <class D, class Config>
    const typename Mesh_base<D, Config>::coords_t& Mesh_base<D, Config>::gravity_center() const
    {
        return m_gravity_center;
    }

    template <class D, class Config>
    void Mesh_base<D, Config>::compute_gravity_center()
    {
        m_gravity_center.fill(0);
        double total_volume = 0;
        for_each_interval(m_cells[mesh_id_t::cells],
                          [&](std::size_t level, auto& i, auto& index)
                          {
                              auto length            = cell_length(level);
                              double interval_volume = static_cast<double>(i.size()) * std::pow(length, dim);
                              coords_t interval_center;
                              interval_center[0] = origin_point()[0] + length * 0.5 * static_cast<double>(i.start + i.end);
                              for (std::size_t d = 1; d < dim; ++d)
                              {
                                  interval_center[d] = origin_point()[d] + length * (static_cast<double>(index[d - 1]) + 0.5);
                              }
                              m_gravity_center += interval_volume * interval_center;
                              total_volume += interval_volume;
                          });
        m_gravity_center /= total_volume;
    }

    template <class D, class Config>
    SAMURAI_INLINE void Mesh_base<D, Config>::swap(Mesh_base<D, Config>& mesh) noexcept
    {
        using std::swap;
        swap(m_cells, mesh.m_cells);
        swap(m_domain, mesh.m_domain);
        swap(m_subdomain, mesh.m_subdomain);
        swap(m_subdomain_boxes, mesh.m_subdomain_boxes);
        swap(m_neighbour_meshes, mesh.m_neighbour_meshes);
        swap(m_exchange_plan, mesh.m_exchange_plan);
        swap(m_mpi_neighbourhood, mesh.m_mpi_neighbourhood);
        swap(m_neighbourhood_periodicity, mesh.m_neighbourhood_periodicity);
        swap(m_neighbourhood_ghost_reach, mesh.m_neighbourhood_ghost_reach);
        swap(m_union, mesh.m_union);
        swap(m_gravity_center, mesh.m_gravity_center);
        swap(m_config, mesh.m_config);
        m_entry_tables.swap(mesh.m_entry_tables);
    }

    template <class D, class Config>
    SAMURAI_INLINE const detail::EntryTableStore& Mesh_base<D, Config>::entry_tables() const
    {
        return m_entry_tables;
    }

    template <class D, class Config>
    SAMURAI_INLINE void Mesh_base<D, Config>::clear_entry_tables() noexcept
    {
        m_entry_tables.clear();
    }

    template <class D, class Config>
    SAMURAI_INLINE void Mesh_base<D, Config>::update_sub_mesh()
    {
        this->derived_cast().update_sub_mesh_impl();
    }

    template <class D, class Config>
    SAMURAI_INLINE void Mesh_base<D, Config>::renumbering()
    {
        ScopedTimer timer("renumbering");
        m_cells[mesh_id_t::reference].update_index();

        for (std::size_t id = 0; id < static_cast<std::size_t>(mesh_id_t::count); ++id)
        {
            auto mt = static_cast<mesh_id_t>(id);

            if (mt != mesh_id_t::reference)
            {
                for_each_interval(m_cells[mt],
                                  [&](std::size_t level, auto& i, auto& index)
                                  {
                                      i.index = m_cells[mesh_id_t::reference][level].get_interval(i, index).index;
                                  });
            }
        }
    }

    // Ghosts at `fine_level` that the ghosts outside the domain at a coarser
    // level read: the children of the face ghosts that project_bc fills (at
    // every level of the reference, facing the union: down to min_level - 2,
    // where the prediction of the cells of min_level puts ghosts) and those of
    // the corner ghosts that project_corner_below fills (from a source level in
    // [min_level, max_level]).
    template <class D, class Config>
    auto Mesh_base<D, Config>::outer_ghost_sources(std::size_t fine_level) const -> lca_type
    {
        const std::size_t min_lvl = min_level();
        lcl_type lcl(fine_level);
        if (fine_level == 0 || fine_level > max_level())
        {
            return lca_type(lcl);
        }
        auto add = [&](auto&& set)
        {
            set(
                [&](const auto& i, const auto& index)
                {
                    lcl[index].add_interval(i);
                });
        };
        const std::size_t level = fine_level - 1;
        const auto& ref         = m_cells[mesh_id_t::reference];
        for_each_cartesian_direction<dim>(
            [&](auto d, const auto& direction)
            {
                if (!is_periodic(d))
                {
                    for (int layer = 1; layer <= ghost_width(); ++layer)
                    {
                        add(difference(intersection(ref[level], translate(m_union[level], layer * direction)), domain(level)).on(fine_level));
                    }
                }
            });
        if (fine_level >= min_lvl)
        {
            for_each_diagonal_direction<dim>(
                [&](const auto& direction)
                {
                    for (std::size_t d = 0; d < dim; ++d)
                    {
                        if (direction[d] != 0 && is_periodic(d))
                        {
                            return;
                        }
                    }
                    for (std::size_t delta = 1; delta <= std::min<std::size_t>(2, fine_level); ++delta)
                    {
                        const std::size_t coarse = fine_level - delta;
                        add(intersection(ref[coarse], translate(self(corner(direction)).on(coarse), direction)).on(fine_level));
                    }
                });
        }
        return lca_type(lcl);
    }

    // See Domain::corner: throws std::invalid_argument unless `direction` has
    // components in {-1, 0, 1}, at least two of them non-zero.
    template <class D, class Config>
    auto Mesh_base<D, Config>::corner(const DirectionVector<dim>& direction) const -> const lca_type&
    {
        return m_domain->corner(direction);
    }

    // The cells of the domain at `level` next to its face in the cartesian
    // `direction`: those whose neighbour in that direction is outside the
    // domain. Throws std::invalid_argument for a non-cartesian `direction`.
    template <class D, class Config>
    SAMURAI_INLINE auto Mesh_base<D, Config>::domain_face(std::size_t level, const DirectionVector<dim>& direction) const -> const lca_type&
    {
        return m_domain->face(level, direction);
    }

    template <class D, class Config>
    SAMURAI_INLINE auto
    Mesh_base<D, Config>::direction_overlap(std::size_t level, const DirectionVector<dim>& direction) const -> const lca_type&
    {
        return m_domain->direction_overlap(level, direction);
    }

    template <class D, class Config>
    SAMURAI_INLINE bool Mesh_base<D, Config>::has_direction_overlaps() const
    {
        return m_domain->has_direction_overlaps();
    }

#ifdef SAMURAI_WITH_PETSC
    template <class D, class Config>
    SAMURAI_INLINE samurai::petsc::CellOwnership& Mesh_base<D, Config>::cell_ownership()
    {
        return m_cell_ownership;
    }

    template <class D, class Config>
    SAMURAI_INLINE const samurai::petsc::CellOwnership& Mesh_base<D, Config>::cell_ownership() const
    {
        return m_cell_ownership;
    }
#endif

    template <class D, class Config>
    SAMURAI_INLINE void Mesh_base<D, Config>::update_mesh_neighbour()
    {
        ScopedTimer timer("update_mesh_neighbour");
#ifdef SAMURAI_WITH_MPI
        // No neighbouring subdomain (e.g. single rank): nothing to exchange.
        // Return before serializing the whole mesh, which is otherwise pure waste.
        if (m_mpi_neighbourhood.empty())
        {
            return;
        }
        // send/recv the meshes of the neighbouring subdomains
        detail::exchange_same_with_neighbours(
            detail::world_neighbour_exchange_context(),
            m_mpi_neighbourhood,
            detail::NeighbourMessageTag::receiver_rank(),
            [&](auto& oa)
            {
                oa << derived_cast();
            },
            [&](auto& ia, std::size_t k)
            {
                auto& neighbour = m_mpi_neighbourhood[k];
                ia >> neighbour.mesh;
                neighbour.mesh.m_domain = m_domain;  // the same on every rank, so not sent
                neighbour.mesh.clear_entry_tables(); // the cells were received in place
            });
        m_neighbour_meshes = NeighbourMeshExtent::full;

#ifdef SAMURAI_WITH_PETSC
        for (auto& neighbour : m_mpi_neighbourhood)
        {
            neighbour.mesh.compute_gravity_center();
        }
#endif
#endif
        check_neighbour_geometry_kept();
    }

    // TODO : find a clever way to factorize the two next functions. For new, I have to duplicate the code 2 times.

    // This function is to only send m_subdomain instead of the whole mesh data
    template <class D, class Config>
    SAMURAI_INLINE void Mesh_base<D, Config>::update_neighbour_subdomain()
    {
#ifdef SAMURAI_WITH_MPI
        // No neighbouring subdomain (e.g. single rank): nothing to exchange.
        if (m_mpi_neighbourhood.empty())
        {
            return;
        }
        // send/recv the subdomains of the neighbours
        detail::exchange_same_with_neighbours(
            detail::world_neighbour_exchange_context(),
            m_mpi_neighbourhood,
            detail::NeighbourMessageTag::receiver_rank(),
            [&](auto& oa)
            {
                oa << derived_cast().m_subdomain;
            },
            [&](auto& ia, std::size_t k)
            {
                auto& neighbour = m_mpi_neighbourhood[k];
                ia >> neighbour.mesh.m_subdomain;
                neighbour.boxes         = level_bounding_boxes(neighbour.mesh.m_subdomain);
                neighbour.mesh.m_domain = m_domain;
                neighbour.mesh.clear_entry_tables(); // the subdomain was received in place
#ifdef SAMURAI_WITH_PETSC
                neighbour.mesh.compute_gravity_center();
#endif
            });
#endif
        check_neighbour_geometry_kept();
    }

    namespace detail
    {
        // The levels of a cell array that hold cells, with the level of each: what a rank sends of a cell
        // array to a neighbour that is far at the other levels.
        template <class Archive, class CellArray>
        void write_levels(Archive& ar, const std::vector<std::size_t>& levels, const std::vector<typename CellArray::lca_type>& parts)
        {
            const std::size_t count = levels.size();
            ar << count;
            for (std::size_t k = 0; k < count; ++k)
            {
                ar << levels[k];
                ar << parts[k];
            }
        }

        // The cell array a neighbour sent: the levels that came, and no cell at the others.
        template <class Archive, class CellArray>
        void read_levels(Archive& ar, CellArray& cells)
        {
            using lca_type = typename CellArray::lca_type;
            for (std::size_t level = 0; level <= CellArray::max_size; ++level)
            {
                cells[level] = lca_type{level};
            }
            std::size_t count = 0;
            ar >> count;
            std::size_t first = CellArray::max_size + 1;
            for (std::size_t k = 0; k < count; ++k)
            {
                std::size_t level = 0;
                ar >> level;
                ar >> cells[level];
                first = std::min(first, level);
            }
            if (first <= CellArray::max_size)
            {
                const auto origin  = cells[first].origin_point();
                const auto scaling = cells[first].scaling_factor();
                cells.set_origin_point(origin);
                cells.set_scaling_factor(scaling);
            }
        }
    }

    // Sends each neighbour, of the cell arrays whose mesh id is in the bit mask `included`, the cells
    // that lie near its subdomain, and receives the same from each neighbour: the halo of the scope of
    // the mesh (see NeighbourhoodScope::shares_cells_with and cut_for). The message is the mask, then
    // for each array the levels sent with their cells, and the configuration if asked. The domain and
    // the subdomain are not sent, nor the union cells that no reader of a neighbour mesh needs.
    template <class D, class Config>
    SAMURAI_INLINE void
    Mesh_base<D, Config>::exchange_neighbour_cells([[maybe_unused]] std::size_t included, [[maybe_unused]] bool with_config)
    {
#ifdef SAMURAI_WITH_MPI
        if (m_mpi_neighbourhood.empty())
        {
            return;
        }
        const auto scope = neighbourhood_scope();

        auto write = [&](auto& oa, std::size_t k)
        {
            const auto& neighbour = m_mpi_neighbourhood[k];
            oa << included;
            for (std::size_t id = 0; id < mesh_t::size; ++id)
            {
                if (((included >> id) & 1U) == 0)
                {
                    continue;
                }
                std::vector<std::size_t> levels;
                std::vector<lca_type> parts;
                for (std::size_t level = 0; level <= ca_type::max_size; ++level)
                {
                    const auto& level_cells = m_cells[id][level];
                    if (!level_cells.empty() && scope.shares_cells_with(neighbour.boxes, level))
                    {
                        auto part = scope.cut_for(level_cells, neighbour.boxes, level);
                        if (!part.empty())
                        {
                            levels.push_back(level);
                            parts.push_back(std::move(part));
                        }
                    }
                }
                detail::write_levels<boost::mpi::packed_oarchive, ca_type>(oa, levels, parts);
            }
            if (with_config)
            {
                oa << m_config;
            }
        };

        auto read = [&](auto& ia, std::size_t k)
        {
            auto& neighbour  = m_mpi_neighbourhood[k];
            std::size_t sent = 0;
            ia >> sent;
            for (std::size_t id = 0; id < mesh_t::size; ++id)
            {
                if (((sent >> id) & 1U) != 0)
                {
                    detail::read_levels(ia, neighbour.mesh.m_cells[id]);
                }
            }
            if (with_config)
            {
                ia >> neighbour.mesh.m_config;
            }
            neighbour.mesh.clear_entry_tables(); // the cells were received in place
        };

        detail::exchange_with_neighbours(detail::world_neighbour_exchange_context(),
                                         m_mpi_neighbourhood,
                                         detail::NeighbourMessageTag::receiver_rank(),
                                         write,
                                         read);
        m_neighbour_meshes = NeighbourMeshExtent::halo;
#endif
    }

    // The last exchange of the construction of a mesh: what the neighbours miss of it, that is
    // the cell arrays that they were not sent while it was finalized.
    template <class D, class Config>
    SAMURAI_INLINE void Mesh_base<D, Config>::exchange_missing_neighbour_cells()
    {
        ScopedTimer timer("update_mesh_neighbour");
        constexpr std::size_t all = (std::size_t{1} << mesh_t::size) - 1;
        exchange_neighbour_cells(all & ~m_neighbours_hold, true);
        m_neighbours_hold = 0;
    }

    // Modified function definition
    template <class D, class Config>
    SAMURAI_INLINE void Mesh_base<D, Config>::update_meshid_neighbour([[maybe_unused]] const mesh_id_t& mesh_id)
    {
        ScopedTimer timer("update_meshid_neighbour");
#ifdef SAMURAI_WITH_MPI
        // No neighbouring subdomain (e.g. single rank): nothing to exchange.
        // Return before serializing the mesh id, which is otherwise pure waste.
        if (m_mpi_neighbourhood.empty())
        {
            return;
        }
        if (restricts_exchanges())
        {
            exchange_neighbour_cells(std::size_t{1} << static_cast<std::size_t>(mesh_id), false);
            // The reference is completed after it is sent (see complete_reference_from_neighbours):
            // it has to be sent again.
            if (mesh_id != mesh_id_t::reference)
            {
                m_neighbours_hold |= std::size_t{1} << static_cast<std::size_t>(mesh_id);
            }
            check_neighbour_geometry_kept();
            return;
        }
        detail::exchange_same_with_neighbours(
            detail::world_neighbour_exchange_context(),
            m_mpi_neighbourhood,
            detail::NeighbourMessageTag::receiver_rank(),
            [&](auto& oa)
            {
                oa << derived_cast()[mesh_id];
            },
            [&](auto& ia, std::size_t k)
            {
                auto& neighbour = m_mpi_neighbourhood[k];
                ia >> neighbour.mesh[mesh_id];
                neighbour.mesh.clear_entry_tables(); // the cells were received in place
            });
#endif // SAMURAI_WITH_MPI
        check_neighbour_geometry_kept();
    }

    template <class D, class Config>
    SAMURAI_INLINE void Mesh_base<D, Config>::construct_domain(const coords_t& origin_point, double scaling_factor)
    {
#ifdef SAMURAI_WITH_MPI
        mpi::communicator world;
        if (world.size() > 1)
        {
            lcl_type lcl = {max_level()};
            std::vector<lca_type> all_subdomains(static_cast<std::size_t>(world.size()));
            mpi::all_gather(world, m_subdomain[max_level()], all_subdomains);

            for (std::size_t k = 0; k < all_subdomains.size(); ++k)
            {
                for_each_interval(all_subdomains[k],
                                  [&](auto, const auto& i, const auto& index)
                                  {
                                      lcl[index].add_interval(i);
                                  });
            }

            ca_type domain_cells;
            build_pyramid(domain_cells, lca_type{lcl});
            publish_domain(std::move(domain_cells), origin_point, scaling_factor);
            return;
        }
#endif
        publish_domain(m_subdomain, origin_point, scaling_factor);
    }

    // Shares `cells`, the final domain at every level, with the meshes built
    // from this one: call it once the domain is complete (on every rank under
    // MPI). The origin point and the scaling factor are those the constructor
    // ends with, so that finalize_mesh() leaves the domain as it is.
    template <class D, class Config>
    void Mesh_base<D, Config>::publish_domain(ca_type cells, const coords_t& origin_point, double scaling_factor)
    {
        cells.set_origin_point(origin_point);
        cells.set_scaling_factor(scaling_factor);
        m_domain = std::make_shared<const domain_t>(std::move(cells), max_level(), ghost_width());
    }

    // The domain may be shared with other meshes: it is copied, the copy is
    // modified, and this mesh alone holds the copy.
    template <class D, class Config>
    template <class Func>
    void Mesh_base<D, Config>::modify_domain(Func&& modify)
    {
        auto modified = std::make_shared<domain_t>(*m_domain);
        modify(*modified);
        m_domain = std::move(modified);
    }

    // The domain of a mesh built without one (default constructor, neighbour
    // meshes before the first exchange): empty, and shared by all of them.
    template <class D, class Config>
    auto Mesh_base<D, Config>::empty_domain() -> const std::shared_ptr<const domain_t>&
    {
        static const std::shared_ptr<const domain_t> empty = std::make_shared<const domain_t>();
        return empty;
    }

    template <class D, class Config>
    SAMURAI_INLINE void Mesh_base<D, Config>::construct_subdomain()
    {
        ScopedTimer timer("construct_subdomain");
        build_subdomain();
    }

    // The subdomain of the cells adapted from ref_mesh: that of ref_mesh when the cells cover the same
    // region, as they do after an adaptation that moves no cell from a rank to another, and built
    // again from the cells otherwise.
    template <class D, class Config>
    SAMURAI_INLINE void Mesh_base<D, Config>::construct_subdomain([[maybe_unused]] const self_type& ref_mesh)
    {
        ScopedTimer timer("construct_subdomain");
#ifdef SAMURAI_WITH_MPI
        mpi::communicator world;
        if (world.size() > 1 && covers_same_region(ref_mesh))
        {
            m_subdomain       = ref_mesh.m_subdomain;
            m_subdomain_boxes = ref_mesh.m_subdomain_boxes;
            return;
        }
#endif
        build_subdomain();
    }

    // Builds the subdomain from the cells. Not timed: the construct_subdomain overloads time it, and
    // nested timers of the same name would count it twice.
    template <class D, class Config>
    SAMURAI_INLINE void Mesh_base<D, Config>::build_subdomain()
    {
#ifdef SAMURAI_WITH_MPI
        mpi::communicator world;
        if (world.size() > 1 || domain_pyramid().empty())
        {
#else
        if (domain_pyramid().empty())
        {
#endif
            // TODO: Don't build subdomain when we are in serial or in parallel with only one rank. This is a waste of memory and time.
            // Just use the domain as subdomain in this case.
            lcl_type lcl = {max_level(), origin_point(), scaling_factor()};

            for_each_interval(m_cells[mesh_id_t::cells],
                              [&](std::size_t level, const auto& i, const auto& index)
                              {
                                  add_on_max_level(lcl, level, i, index);
                              });
            build_pyramid(m_subdomain, lca_type{lcl});
        }
        else
        {
            m_subdomain = domain_pyramid();
        }
#ifdef SAMURAI_WITH_MPI
        m_subdomain_boxes = world.size() > 1 ? level_bounding_boxes(m_subdomain) : LevelBoundingBoxes{};
#endif
    }

    template <class D, class Config>
    template <class Index>
    SAMURAI_INLINE void Mesh_base<D, Config>::add_on_max_level(lcl_type& lcl, std::size_t level, const interval_t& i, const Index& index) const
    {
        const std::size_t shift = max_level() - level;
        const interval_t to_add = i << shift;
        auto shift_index        = index << shift;
        static_nested_loop<dim - 1>(0,
                                    1 << shift,
                                    1,
                                    [&](auto stencil)
                                    {
                                        auto new_index = shift_index + stencil;
                                        lcl[new_index].add_interval(to_add);
                                    });
    }

    // The cells A of this mesh do not overlap, so they cover the subdomain S of ref_mesh iff they lie in S
    // and have its volume. The cells of A that ref_mesh also holds lie in S, so only the others are tested
    // against S: after an adaptation, they are the refined and coarsened cells. The volume, counted in
    // cells of max_level(), comes first: it is cheap and rejects most of the meshes whose region changed.
    template <class D, class Config>
    bool Mesh_base<D, Config>::covers_same_region(const self_type& ref_mesh) const
    {
        const auto& here_cells  = m_cells[mesh_id_t::cells];
        const auto& there_cells = ref_mesh.m_cells[mesh_id_t::cells];
        const auto& region      = ref_mesh.m_subdomain[max_level()];
        if (here_cells.max_level() > max_level() || there_cells.max_level() > max_level())
        {
            return false;
        }

        // Volume of S not yet covered by A; checked before each subtraction so that it cannot wrap
        std::size_t uncovered = region.nb_cells();
        for (std::size_t level = 0; level <= max_level(); ++level)
        {
            const std::size_t shift    = dim * (max_level() - level);
            const std::size_t n_cells  = here_cells[level].nb_cells();
            const std::size_t capacity = shift < std::numeric_limits<std::size_t>::digits ? uncovered >> shift : 0;
            if (n_cells > capacity)
            {
                return false;
            }
            uncovered -= n_cells << shift;
        }
        if (uncovered != 0)
        {
            return false;
        }

        for (std::size_t level = 0; level <= max_level(); ++level)
        {
            const auto only_here = difference(here_cells[level], there_cells[level]).to_lca();
            if (!difference(only_here, region).empty())
            {
                return false;
            }
        }
        return true;
    }

    // Materialises `reference` (a full-resolution LCA defined at its own
    // level) into every level of `pyramid` from 0 to max_level(), coarsening
    // or refining as needed via the usual `.on(level)` set projection. Doing
    // this once, here, instead of recomputing `self(mesh.domain()).on(level)` /
    // `self(mesh.subdomain()).on(level)` on every ghost update is the whole
    // point: domain(level) and subdomain(level) become plain array look-ups. The range must cover 0,
    // not just [min_level(), max_level()]: update_ghost_mr_aggregated walks
    // levels down to 0 regardless of mesh.min_level().
    namespace detail
    {
        /// Throw std::overflow_error if the interval ends of `reference`, refined to
        /// `level`, do not fit in the type of the cell indices.
        template <class LevelCellArray>
        void check_fits_at_level(const LevelCellArray& reference, std::size_t level)
        {
            using value_t = typename LevelCellArray::value_t;
            if (reference.empty() || level <= reference.level())
            {
                return;
            }
            const double factor = std::exp2(static_cast<double>(level - reference.level()));
            const auto minmax   = reference.minmax_indices();
            for (std::size_t d = 0; d < LevelCellArray::dim; ++d)
            {
                check_cell_index<value_t>(static_cast<double>(minmax[d].first) * factor, level, reference.scaling_factor(), d);
                check_cell_index<value_t>(static_cast<double>(minmax[d].second) * factor, level, reference.scaling_factor(), d);
            }
        }
    }

    template <class D, class Config>
    SAMURAI_INLINE void Mesh_base<D, Config>::build_pyramid(ca_type& pyramid, const lca_type& reference)
    {
        const std::size_t hi = std::max(max_level(), reference.level());
        detail::check_fits_at_level(reference, hi);
        pyramid.clear();
        pyramid.set_origin_point(reference.origin_point());
        pyramid.set_scaling_factor(reference.scaling_factor());

        for (std::size_t level = 0; level <= hi; ++level)
        {
            if (level == reference.level())
            {
                pyramid[level] = reference;
                continue;
            }

            self(reference).on(level)(
                [&](const auto& i, const auto& index)
                {
                    pyramid[level].add_interval_back(i, index);
                });
        }
    }

    template <class D, class Config>
    SAMURAI_INLINE void Mesh_base<D, Config>::construct_union()
    {
        ScopedTimer timer("construct_union");
        std::size_t max_lvl = max_level();

        // Construction of union cells
        // ===========================
        //
        // level 2                 |-|-|-|-|                   |-| cells
        //                                                     |.| union_cells
        // level 1         |---|---|       |---|---|
        //                         |...|...|
        // level 0 |-------|                       |-------|
        //                 |.......|.......|.......|
        //

        // FIX: cppcheck false positive ?
        // cppcheck-suppress redundantAssignment
        m_union[max_lvl] = {max_lvl};
        for (std::size_t level = max_lvl; level >= 1; --level)
        {
            lcl_type lcl{level - 1};
            auto expr = union_(this->m_cells[mesh_id_t::cells][level], m_union[level]).on(level - 1);

            expr(
                [&](const auto& interval, const auto& index_yz)
                {
                    lcl[index_yz].add_interval(interval);
                });

            m_union[level - 1] = {lcl};
        }
    }

    template <class D, class Config>
    void Mesh_base<D, Config>::find_neighbourhood()
    {
#ifdef SAMURAI_WITH_MPI
        ScopedTimer timer("find_neighbourhood");
        mpi::communicator world;
        const int rank = world.rank();
        const int size = world.size();

        // Phase 1: Exchange bounding boxes (64 bytes each vs KB of mesh data)
        auto my_bbox        = mpi_neighbor::compute_subdomain_bbox(m_subdomain[max_level()]);
        my_bbox.rank        = rank;
        my_bbox.ghost_reach = ghost_physical_reach();

        m_neighbourhood_periodicity = periodicity();
        m_neighbourhood_ghost_reach = my_bbox.ghost_reach;

        std::vector<mpi_neighbor::SubdomainBoundingBox<dim>> all_bboxes(static_cast<std::size_t>(size));
        mpi::all_gather(world, my_bbox, all_bboxes);

        // The coarsest level of the cells of each rank. That of a rank without cells is not used: it is
        // nobody's candidate.
        const std::size_t my_coarsest_level = m_cells[mesh_id_t::cells].min_level();
        std::vector<std::size_t> coarsest_levels(static_cast<std::size_t>(size));
        mpi::all_gather(world, my_coarsest_level, coarsest_levels);

        // Phase 2: Fast screening with bounding boxes
        std::set<int> candidates;

        for (int i = 0; i < size; ++i)
        {
            if (i != rank)
            {
                if (my_bbox.could_be_neighbor(all_bboxes[static_cast<std::size_t>(i)]))
                {
                    candidates.insert(i);
                }
            }
        }

        // Add periodic boundary candidates
        if (is_periodic())
        {
            add_periodic_candidates(all_bboxes, my_bbox, candidates);
        }

        // Phase 3: Precise verification with interval algebra (only for candidates)
        //
        // Two ranks are neighbours when their subdomains are closer than the largest of their ghost
        // reaches (symmetric decision: both ranks compute the same max, from the same boxes). A
        // width of one cell would miss ranks lying behind a subdomain strip thinner than the ghost
        // reach (see tests/mpi/test_lb_ghosts.cpp).
        //
        // The subdomains are compared at the coarsest level of the two ranks, the one their reach is a
        // number of cells of: at the max level, it would be thousands of cells when the levels are far
        // apart, and both the subdomain a rank sends and its expansion would grow with it. A subdomain
        // seen at a coarser level covers the subdomain (set projection rounds outwards), so that no
        // neighbour is missed. Rounding brings two subdomains closer by less than one cell each: a pair
        // less than two cells beyond the reach may be kept in excess, which only costs exchanges.
        struct Candidate
        {
            int rank;
            int reach; // in cells of the level
            std::size_t level;
            lca_type subdomain;
        };

        const auto directions = detail::get_periodic_directions(m_config.periodic());
        const auto domain_min = domain_min_indices();
        const auto domain_max = domain_max_indices();

        std::vector<Candidate> compared;
        compared.reserve(candidates.size());
        for (const int candidate_rank : candidates)
        {
            const auto other        = static_cast<std::size_t>(candidate_rank);
            const std::size_t level = std::min(my_coarsest_level, coarsest_levels[other]);
            const double reach      = std::max(my_bbox.ghost_reach, all_bboxes[other].ghost_reach);
            compared.push_back(Candidate{.rank      = candidate_rank,
                                         .reach     = static_cast<int>(std::lround(reach / m_subdomain[level].cell_length())),
                                         .level     = level,
                                         .subdomain = {}});
        }

        std::vector<mpi::request> requests;
        requests.reserve(2 * compared.size());
        for (auto& candidate : compared)
        {
            requests.push_back(world.irecv(candidate.rank, 0, candidate.subdomain));
        }
        for (const auto& candidate : compared)
        {
            requests.push_back(world.isend(candidate.rank, 0, m_subdomain[candidate.level]));
        }
        mpi::wait_all(requests.begin(), requests.end());

        // Whether the subdomain of a candidate, or one of its periodic images, is within the reach. When
        // the period is not a whole number of cells of the level, it must be rounded down: an image is
        // then never seen farther than it is, whereas rounding up would miss neighbours.
        const auto is_neighbour = [&](const Candidate& candidate)
        {
            const auto expanded = nestedExpand(m_subdomain[candidate.level], candidate.reach);
            if (!intersection(expanded, candidate.subdomain).empty())
            {
                return true;
            }
            return std::any_of(directions.cbegin(),
                               directions.cend(),
                               [&](const auto& direction)
                               {
                                   xt::xtensor_fixed<value_t, xt::xshape<dim>> shift;
                                   for (std::size_t d = 0; d < dim; ++d)
                                   {
                                       shift[d] = direction[d] * ((domain_max[d] - domain_min[d]) >> (max_level() - candidate.level));
                                   }
                                   return !intersection(expanded, translate(candidate.subdomain, shift)).empty();
                               });
        };

        m_mpi_neighbourhood.clear();
        for (const auto& candidate : compared)
        {
            if (is_neighbour(candidate))
            {
                m_mpi_neighbourhood.emplace_back(candidate.rank);
            }
        }

#endif
    }

#ifdef SAMURAI_WITH_MPI
    template <class D, class Config>
    void Mesh_base<D, Config>::add_periodic_candidates(const std::vector<mpi_neighbor::SubdomainBoundingBox<dim>>& all_bboxes,
                                                       const mpi_neighbor::SubdomainBoundingBox<dim>& my_bbox,
                                                       std::set<int>& candidates) const
    {
        // For periodic boundaries, we need to check if subdomains could be neighbors
        // when wrapped around the periodic boundaries
        auto directions = detail::get_periodic_directions(m_config.periodic());

        auto domain_size = xt::eval(domain().max_corner() - domain().min_corner());

        for (const auto& other_bbox : all_bboxes)
        {
            if (other_bbox.rank == my_bbox.rank || candidates.contains(other_bbox.rank))
            {
                continue;
            }
            for (const auto& direction : directions)
            {
                // Check if bboxes could be neighbors through periodic boundary
                // by virtually shifting the other bbox by +/- domain_size
                mpi_neighbor::SubdomainBoundingBox<dim> shifted_bbox = other_bbox;
                shifted_bbox.bbox.min_corner() += direction * domain_size;
                shifted_bbox.bbox.max_corner() += direction * domain_size;

                if (my_bbox.could_be_neighbor(shifted_bbox))
                {
                    candidates.insert(other_bbox.rank);
                    break;
                }
            }
        }
    }
#endif

    template <class D, class Config>
    void Mesh_base<D, Config>::partition_mesh([[maybe_unused]] std::size_t start_level)
    {
#ifdef SAMURAI_WITH_MPI
        mpi::communicator world;
        auto rank = world.rank();
        auto size = world.size();

        const auto& domain_at_start_level = domain(start_level);

        // Each rank receives a contiguous block of cells in traversal order, rank r the cells
        // [r * n / size, (r + 1) * n / size): the blocks differ by one cell at most, whatever the
        // number and the lengths of the intervals. An interval that straddles two blocks is split.
        const auto n_cells = domain_at_start_level.nb_cells();
        const auto block   = [&](int r)
        {
            return n_cells * static_cast<std::size_t>(r) / static_cast<std::size_t>(size);
        };
        const std::size_t subdomain_start = block(rank);
        const std::size_t subdomain_end   = block(rank + 1);

        lcl_type subdomain_cells(start_level, origin_point(), scaling_factor());
        std::size_t first_cell = 0; // the number of cells before the current interval
        for_each_meshinterval(domain_at_start_level,
                              [&](auto mi)
                              {
                                  const std::size_t length = static_cast<std::size_t>(mi.i.size());
                                  const std::size_t lo     = std::max(first_cell, subdomain_start);
                                  const std::size_t hi     = std::min(first_cell + length, subdomain_end);
                                  if (lo < hi)
                                  {
                                      const auto start = mi.i.start + static_cast<value_t>(lo - first_cell);
                                      const auto end   = mi.i.start + static_cast<value_t>(hi - first_cell);
                                      subdomain_cells[mi.index].add_interval({start, end});
                                  }
                                  first_cell += length;
                              });

        this->m_cells[mesh_id_t::cells][start_level] = subdomain_cells;
#endif
    }

    template <class D, class Config>
    SAMURAI_INLINE void Mesh_base<D, Config>::to_stream(std::ostream& os) const
    {
        for (std::size_t id = 0; id < static_cast<std::size_t>(mesh_id_t::count); ++id)
        {
            auto mt = static_cast<mesh_id_t>(id);

            os << fmt::format(disable_color ? fmt::text_style() : fmt::emphasis::bold, "{}\n{:─^50}", mt, "") << std::endl;
            os << m_cells[id];
        }
    }

    template <class D, class Config>
    SAMURAI_INLINE bool operator==(const Mesh_base<D, Config>& mesh1, const Mesh_base<D, Config>& mesh2)
    {
        using mesh_id_t = typename Mesh_base<D, Config>::mesh_id_t;

        if (mesh1.max_level() != mesh2.max_level() || mesh1.min_level() != mesh2.min_level())
        {
            return false;
        }

        for (std::size_t level = mesh1.min_level(); level <= mesh1.max_level(); ++level)
        {
            if (!(mesh1[mesh_id_t::cells][level] == mesh2[mesh_id_t::cells][level]))
            {
                return false;
            }
        }
        return true;
    }

    template <class D, class Config>
    SAMURAI_INLINE bool operator!=(const Mesh_base<D, Config>& mesh1, const Mesh_base<D, Config>& mesh2)
    {
        return !(mesh1 == mesh2);
    }

    template <class D, class Config>
    SAMURAI_INLINE std::ostream& operator<<(std::ostream& out, const Mesh_base<D, Config>& mesh)
    {
        mesh.to_stream(out);
        return out;
    }
} // namespace samurai
