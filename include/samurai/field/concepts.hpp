// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <concepts>
#include <type_traits>

#include <xtensor/containers/xtensor.hpp>

namespace samurai
{
    template <class mesh_t, class value_t>
    class ScalarField;
    template <class mesh_t, class value_t, std::size_t n_comp>
    class VectorField;

    template <class T>
    constexpr bool field_like_helper = false;

    template <class mesh_t, class value_t>
    constexpr bool field_like_helper<ScalarField<mesh_t, value_t>> = true;

    template <class mesh_t, class value_t, std::size_t n_comp>
    constexpr bool field_like_helper<VectorField<mesh_t, value_t, n_comp>> = true;

    template <class T>
    concept field_like = field_like_helper<std::remove_cvref_t<T>>;

    // scalar_field and vector_field classify a type by its layout, read from a static constexpr bool
    // is_scalar member. They deliberately duck-type: besides ScalarField and VectorField, they accept
    // field-like quantities (a CellQuantity to save, a detail range, ...) that declare this member.
    // References and cv-qualifiers are ignored. A type without a valid is_scalar is neither.
    namespace detail
    {
        // std::is_same_v and not std::same_as: clang 22 reuses the satisfaction of a nested
        // std::same_as<decltype(...)> across types, and accepts or rejects them all alike.
        template <class T>
        concept has_field_layout = requires {
            requires std::is_same_v<std::remove_cv_t<decltype(std::remove_cvref_t<T>::is_scalar)>, bool>;
            typename std::bool_constant<std::remove_cvref_t<T>::is_scalar>;
        };
    }

    // One value per cell and no component axis: a ScalarField.
    template <class T>
    concept scalar_field = detail::has_field_layout<T> && std::remove_cvref_t<T>::is_scalar;

    // A component axis, whatever the number of components, one included: a VectorField,
    // VectorField<..., 1> among them.
    template <class T>
    concept vector_field = detail::has_field_layout<T> && !std::remove_cvref_t<T>::is_scalar;

    namespace detail
    {
        template <class Field>
        struct inner_field_types;
    }

    // Base concept for valid mesh and value type parameters (shared by scalar and vector fields)
    // Checks that D is a field_like type with valid mesh and value types
    template <class D>
    concept valid_field_mesh_and_value = field_like<D> && requires {
        typename detail::inner_field_types<std::remove_cvref_t<D>>::mesh_t;
        typename detail::inner_field_types<std::remove_cvref_t<D>>::value_type;
    };

    template <class T>
    constexpr bool xtensor_like_helper = false;

    template <class EC, std::size_t N, xt::layout_type L, class Tag>
    constexpr bool xtensor_like_helper<xt::xtensor_container<EC, N, L, Tag>> = true;

    template <class T>
    concept is_xtensor_container = xtensor_like_helper<std::remove_cvref_t<T>>;
} // namespace samurai
