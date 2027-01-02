// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once
#include "../flux_based/flux_based_scheme__nonlin.hpp"

namespace samurai
{

    template <class cfg>
    auto make_divergence(const FluxDefinition<cfg>& flux_definition)
    {
        return make_flux_based_scheme(flux_definition);
    }

} // end namespace samurai
