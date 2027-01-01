// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once
#include "../../../field/concepts.hpp"
#include "../flux_based/flux_based_scheme__lin_hom.hpp"

namespace samurai
{
    template <class Field>
    auto make_divergence_order2()
    {
        static constexpr std::size_t n_comp = Field::n_comp;
        static constexpr std::size_t dim    = Field::dim;

        static constexpr std::size_t stencil_size = 2;
        using input_field_t                       = Field;
        using output_field_t                      = ScalarField<typename Field::mesh_t, typename Field::value_type>;

        static_assert(n_comp == dim, "The field type for the divergence operator must have a size equal to the space dimension.");

        using cfg = FluxConfig<SchemeType::LinearHomogeneous, stencil_size, output_field_t, input_field_t>;

        FluxDefinition<cfg> average_coeffs;

        static_for<0, dim>::apply( // for (int d=0; d<dim; d++)
            [&](auto _d)
            {
                static constexpr std::size_t d = _d();

                average_coeffs[d].cons_flux_function = [](FluxStencilCoeffs<cfg>& coeffs, double)
                {
                    static constexpr std::size_t left  = 0;
                    static constexpr std::size_t right = 1;

                    // Return value: 2 matrices (left, right) of size output_n_comp x n_comp.
                    // In this case, of size 1 x dim, i.e. a row vector of size dim.
                    if constexpr (scalar_field<Field>)
                    {
                        coeffs[left]  = 0.5;
                        coeffs[right] = 0.5;
                    }
                    else
                    {
                        coeffs[left].fill(0);
                        coeffs[right].fill(0);
                        coeffs[left](0, d)  = 0.5;
                        coeffs[right](0, d) = 0.5;
                        // xt::col(coeffs[left], d)  = 0.5;
                        // xt::col(coeffs[right], d) = 0.5;
                    }
                    return coeffs;
                };
            });

        auto div = make_flux_based_scheme(average_coeffs);
        div.set_name("Divergence");
        return div;
    }

    template <class Field>
    [[deprecated("Use make_divergence_order2() instead.")]] auto make_divergence()
    {
        return make_divergence_order2<Field>();
    }

} // end namespace samurai
