// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once
#include "../explicit_scheme.hpp"
#include "FV_scheme.hpp"

#include <fmt/format.h>
#include <stdexcept>

namespace samurai
{
    /**
     * Base class of the specializations of `Explicit` that apply a @ref CellBasedScheme,
     * a @ref FluxBasedScheme or an @ref OperatorSum explicitly.
     */
    template <class Scheme>
    class ExplicitFVScheme
    {
      public:

        using scheme_t       = Scheme;
        using input_field_t  = typename scheme_t::input_field_t;
        using output_field_t = typename scheme_t::output_field_t;
        using size_type      = typename scheme_t::size_type;

        static constexpr std::size_t dim = input_field_t::mesh_t::dim;

      private:

        // Non-owning: the scheme outlives its explicit application. This pointer is the only data
        // member, so the defaulted copy and move operations below cannot throw.
        scheme_t* m_scheme = nullptr;

      public:

        explicit ExplicitFVScheme(scheme_t& scheme)
            : m_scheme(&scheme)
        {
        }

        virtual ~ExplicitFVScheme() = default;

        ExplicitFVScheme(const ExplicitFVScheme&)                = default;
        ExplicitFVScheme& operator=(const ExplicitFVScheme&)     = default;
        ExplicitFVScheme(ExplicitFVScheme&&) noexcept            = default;
        ExplicitFVScheme& operator=(ExplicitFVScheme&&) noexcept = default;

        auto& scheme()
        {
            return *m_scheme;
        }

        const auto& scheme() const
        {
            return *m_scheme;
        }

      protected:

        output_field_t create_output_field(input_field_t& input_field) const
        {
            output_field_t output_field(scheme().name() + "(" + input_field.name() + ")", input_field.mesh());
            output_field.fill(0);
            return output_field;
        }

      public:

        auto apply_to(input_field_t& input_field)
        {
            output_field_t output_field = create_output_field(input_field);

            apply(output_field, input_field);

            return output_field;
        }

        auto apply_to(std::size_t d, input_field_t& input_field)
        {
            output_field_t output_field = create_output_field(input_field);

            apply(d, output_field, input_field);

            return output_field;
        }

        virtual void apply(output_field_t& output_field, input_field_t& input_field)
        {
            static constexpr int scheme_stencil_size = static_cast<int>(scheme_t::cfg_t::stencil_size);
            int mesh_stencil_size                    = input_field.mesh().cfg().max_stencil_size();

            if (scheme_stencil_size > mesh_stencil_size)
            {
                throw std::invalid_argument(
                    fmt::format("The stencil size required by the scheme '{}' ({}) is larger than the max_stencil_size parameter of the "
                                "mesh ({}).\nYou can set it with mesh_config.max_stencil_radius({}) or mesh_config.max_stencil_size({}).",
                                scheme().name(),
                                scheme_stencil_size,
                                mesh_stencil_size,
                                scheme_stencil_size / 2,
                                scheme_stencil_size));
            }

            for (std::size_t d = 0; d < dim; ++d)
            {
                apply(d, output_field, input_field);
            }
        }

        virtual void apply(std::size_t /* d */, output_field_t& /* output_field */, input_field_t& /* input_field */)
        {
            throw std::runtime_error(fmt::format("The scheme '{}' cannot be applied by direction.", scheme().name()));
        }
    };
}
