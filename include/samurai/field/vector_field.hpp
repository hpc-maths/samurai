// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <string>
#include <type_traits>

#include <fmt/format.h>

#include "../algorithm.hpp"
#include "../field_expression.hpp"
#include "../mesh_holder.hpp"
#include "../numeric/gauss_legendre.hpp"
#include "../tables/cell_ref.hpp"
#include "access_base.hpp"
#include "concepts.hpp"
#include "field_base.hpp"

namespace samurai
{
    template <class mesh_t, class value_t, std::size_t n_comp>
    class VectorField;

    namespace detail
    {
        // VectorField specialization ---------------------------------------------

        template <class mesh_t_, class value_t, std::size_t n_comp>
        struct inner_field_types<VectorField<mesh_t_, value_t, n_comp>>
        {
            using mesh_t                     = mesh_t_;
            static constexpr std::size_t dim = mesh_t::dim;
            using value_type                 = value_t;
            using interval_t                 = typename mesh_t::interval_t;
            using index_t                    = typename interval_t::index_t;
            using interval_value_t           = typename interval_t::value_t;
            using cell_t                     = typename mesh_t::cell_t;
            using data_type                  = field_data_storage_t<value_t, n_comp, false>;
            using local_data_type            = local_field_data_t<value_t, n_comp, false>;
            using size_type                  = typename data_type::size_type;
        };

        template <class mesh_t, class value_t, std::size_t n_comp>
        struct field_data_access<VectorField<mesh_t, value_t, n_comp>> : public field_data_access_base<VectorField<mesh_t, value_t, n_comp>>
        {
            using base_type = field_data_access_base<VectorField<mesh_t, value_t, n_comp>>;

            using data_type  = typename base_type::data_type;
            using size_type  = typename data_type::size_type;
            using cell_t     = typename base_type::cell_t;
            using interval_t = typename base_type::interval_t;

            using base_type::operator();

            SAMURAI_INLINE auto operator[](size_type i) const
            {
                return view(this->storage(), i);
            }

            SAMURAI_INLINE auto operator[](size_type i)
            {
                return view(this->storage(), i);
            }

            SAMURAI_INLINE auto operator[](const cell_t& cell) const
            {
                return view(this->storage(), static_cast<size_type>(cell.index));
            }

            SAMURAI_INLINE auto operator[](const cell_t& cell)
            {
                return view(this->storage(), static_cast<size_type>(cell.index));
            }

            // A cell of an entry table (see tables/cell_ref.hpp): its n_comp values,
            // next to each other in the storage.
            SAMURAI_INLINE auto operator[](CellRef cell) const
            {
                return CellProxy<const value_t, n_comp>(this->storage().data().data() + cell.index * n_comp);
            }

            SAMURAI_INLINE auto operator[](CellRef cell)
            {
                return CellProxy<value_t, n_comp>(this->storage().data().data() + cell.index * n_comp);
            }

            template <class... T>
            SAMURAI_INLINE auto operator()(std::size_t item, std::size_t level, const interval_t& interval, T... index)
            {
                auto interval_tmp = this->derived_cast().get_interval(level, interval, index...);
                return view(this->storage(), item, {interval_tmp.index + interval.start, interval_tmp.index + interval.end, interval.step});
            }

            template <class... T>
            SAMURAI_INLINE auto operator()(std::size_t item, std::size_t level, const interval_t& interval, T... index) const
            {
                auto interval_tmp = this->derived_cast().get_interval(level, interval, index...);
                return view(this->storage(), item, {interval_tmp.index + interval.start, interval_tmp.index + interval.end, interval.step});
            }

            template <class... T>
            SAMURAI_INLINE auto operator()(std::size_t item_s, std::size_t item_e, std::size_t level, const interval_t& interval, T... index)
            {
                auto interval_tmp = this->derived_cast().get_interval(level, interval, index...);
                return view(this->storage(),
                            {item_s, item_e},
                            {interval_tmp.index + interval.start, interval_tmp.index + interval.end, interval.step});
            }

            template <class... T>
            SAMURAI_INLINE auto
            operator()(std::size_t item_s, std::size_t item_e, std::size_t level, const interval_t& interval, T... index) const
            {
                auto interval_tmp = this->derived_cast().get_interval(level, interval, index...);
                return view(this->storage(),
                            {item_s, item_e},
                            {interval_tmp.index + interval.start, interval_tmp.index + interval.end, interval.step});
            }

            template <class E>
            SAMURAI_INLINE auto
            operator()(std::size_t item_s, std::size_t item_e, std::size_t level, const interval_t& interval, const xt::xexpression<E>& index)
            {
                auto interval_tmp = this->derived_cast().get_interval(level, interval, index);
                return view(this->storage(),
                            {item_s, item_e},
                            {interval_tmp.index + interval.start, interval_tmp.index + interval.end, interval.step});
            }

            template <class E>
            SAMURAI_INLINE auto
            operator()(std::size_t item_s, std::size_t item_e, std::size_t level, const interval_t& interval, const xt::xexpression<E>& index) const
            {
                auto interval_tmp = this->derived_cast().get_interval(level, interval, index);
                return view(this->storage(),
                            {item_s, item_e},
                            {interval_tmp.index + interval.start, interval_tmp.index + interval.end, interval.step});
            }
        };
    } // namespace detail

    // ------------------------------------------------------------------------
    // class VectorField
    // ------------------------------------------------------------------------

    template <class mesh_t_, class value_t, std::size_t n_comp_>
    class VectorField : public field_expression<VectorField<mesh_t_, value_t, n_comp_>>,
                        public inner_mesh_type<mesh_t_>,
                        public detail::field_data_access<VectorField<mesh_t_, value_t, n_comp_>>,
                        public detail::FieldBase<VectorField<mesh_t_, value_t, n_comp_>>
    {
      public:

        using self_type  = VectorField<mesh_t_, value_t, n_comp_>;
        using mesh_t     = mesh_t_;
        using value_type = value_t;

        using inner_mesh_t     = inner_mesh_type<mesh_t_>;
        using data_access_type = detail::field_data_access<self_type>;
        using size_type        = typename data_access_type::size_type;

        static constexpr size_type n_comp = n_comp_;
        static constexpr bool is_scalar   = false;

        VectorField() = default;

        explicit VectorField(std::string name, mesh_t& mesh);

        template <class E>
        VectorField(const field_expression<E>& e);
        template <class E>
        VectorField& operator=(const field_expression<E>& e);

        VectorField(const VectorField&);
        VectorField& operator=(const VectorField&);

        VectorField(VectorField&&) noexcept            = default;
        VectorField& operator=(VectorField&&) noexcept = default;

        ~VectorField() = default;
    };

    // VectorField constructors -----------------------------------------------

    template <class mesh_t, class value_t, std::size_t n_comp_>
    SAMURAI_INLINE VectorField<mesh_t, value_t, n_comp_>::VectorField(std::string name, mesh_t& mesh)
        : inner_mesh_t(mesh)
    {
        this->m_name = std::move(name);
        this->resize();
    }

    template <class mesh_t, class value_t, std::size_t n_comp_>
    template <class E>
    SAMURAI_INLINE VectorField<mesh_t, value_t, n_comp_>::VectorField(const field_expression<E>& e)
        : inner_mesh_t(detail::extract_mesh(e.derived_cast()))
    {
        this->resize();
        *this = e;
    }

    template <class mesh_t, class value_t, std::size_t n_comp_>
    SAMURAI_INLINE VectorField<mesh_t, value_t, n_comp_>::VectorField(const VectorField& field)
        : inner_mesh_t() // the mesh is set by assign_from
    {
        this->assign_from(field);
    }

    // VectorField operators --------------------------------------------------

    template <class mesh_t, class value_t, std::size_t n_comp_>
    SAMURAI_INLINE auto VectorField<mesh_t, value_t, n_comp_>::operator=(const VectorField& field) -> VectorField&
    {
        this->assign_from(field);
        return *this;
    }

    template <class mesh_t, class value_t, std::size_t n_comp_>
    template <class E>
    SAMURAI_INLINE auto VectorField<mesh_t, value_t, n_comp_>::operator=(const field_expression<E>& e) -> VectorField&
    {
        this->assign_expression(e);
        return *this;
    }

    // VectorField helper functions -------------------------------------------

    namespace detail
    {
        template <class value_t, std::size_t n_comp, class mesh_t>
        auto make_vector_field_with_nan_init(const std::string& name, mesh_t& mesh)
        {
            VectorField<mesh_t, value_t, n_comp> field(name, mesh);
#ifdef SAMURAI_CHECK_NAN
            if constexpr (std::is_floating_point_v<value_t>)
            {
                field.fill(static_cast<value_t>(std::nan("")));
            }
#endif
            return field;
        }
    }

    // Overloads with explicit value_t, n_comp
    template <class value_t, std::size_t n_comp, class mesh_t>
        requires mesh_like<mesh_t>
    auto make_vector_field(const std::string& name, mesh_t& mesh)
    {
        return detail::make_vector_field_with_nan_init<value_t, n_comp>(name, mesh);
    }

    template <class value_t, std::size_t n_comp, class mesh_t>
        requires mesh_like<mesh_t>
    auto make_vector_field(const std::string& name, mesh_t& mesh, value_t init_value)
    {
        auto field = detail::make_vector_field_with_nan_init<value_t, n_comp>(name, mesh);
        field.fill(init_value);
        return field;
    }

    template <class value_t, std::size_t n_comp, class mesh_t, class Func, std::size_t polynomial_degree>
        requires mesh_like<mesh_t>
    auto make_vector_field(const std::string& name, mesh_t& mesh, Func&& f, const GaussLegendre<polynomial_degree>& gl)
    {
        auto field = detail::make_vector_field_with_nan_init<value_t, n_comp>(name, mesh);
        field.fill(0);

        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          field[cell] = xt::eval(gl.template quadrature<n_comp>(cell, f) / pow(cell.length, mesh_t::dim));
                      });
        return field;
    }

    template <class value_t, std::size_t n_comp, class mesh_t, class Func>
        requires mesh_like<mesh_t> && std::is_invocable_v<Func, typename Cell<mesh_t::dim, typename mesh_t::interval_t>::coords_t>
    auto make_vector_field(const std::string& name, mesh_t& mesh, Func&& f)
    {
        auto field = detail::make_vector_field_with_nan_init<value_t, n_comp>(name, mesh);
        field.fill(0);

        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          field[cell] = f(cell.center());
                      });
        return field;
    }

    // Overloads with default value_t = double (allows make_vector_field<2>)
    template <std::size_t n_comp, class mesh_t>
        requires mesh_like<mesh_t>
    auto make_vector_field(const std::string& name, mesh_t& mesh)
    {
        return make_vector_field<double, n_comp>(name, mesh);
    }

    template <std::size_t n_comp, class mesh_t>
        requires mesh_like<mesh_t>
    auto make_vector_field(const std::string& name, mesh_t& mesh, double init_value)
    {
        return make_vector_field<double, n_comp>(name, mesh, init_value);
    }

    template <std::size_t n_comp, class mesh_t, class Func, std::size_t polynomial_degree>
        requires mesh_like<mesh_t>
    auto make_vector_field(const std::string& name, mesh_t& mesh, Func&& f, const GaussLegendre<polynomial_degree>& gl)
    {
        return make_vector_field<double, n_comp>(name, mesh, std::forward<Func>(f), gl);
    }

    template <std::size_t n_comp, class mesh_t, class Func>
        requires mesh_like<mesh_t> && std::is_invocable_v<Func, typename Cell<mesh_t::dim, typename mesh_t::interval_t>::coords_t>
    auto make_vector_field(const std::string& name, mesh_t& mesh, Func&& f)
    {
        return make_vector_field<double, n_comp>(name, mesh, std::forward<Func>(f));
    }
} // namespace samurai
