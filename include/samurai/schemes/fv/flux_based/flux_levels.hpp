// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <cstddef>

namespace samurai::detail
{
    // The levels the interfaces of a subdomain lie on. The neighbour subdomain may have a finer or a
    // coarser level than the current one, so the interfaces reach one level below and one above.
    struct FluxLevels
    {
        std::size_t min_level;
        std::size_t max_level;      // last level of the interfaces between cells of the same level
        std::size_t jump_max_level; // the level jumps l | l+1 are those with l < jump_max_level
    };

    template <class Mesh>
    FluxLevels flux_levels(const Mesh& mesh)
    {
        using mesh_id_t   = typename Mesh::mesh_id_t;
        const auto& cells = mesh[mesh_id_t::cells];

        FluxLevels levels{};
        levels.min_level = std::max(mesh.min_level(), cells.min_level() > 0 ? cells.min_level() - 1 : 0);
        levels.max_level = std::min(mesh.max_level(), cells.max_level() + 1);
#ifdef SAMURAI_WITH_MPI
        // A jump may occur with a neighbour subdomain: check that max_level + 1 is reached.
        // There is no jump above the max_level of the mesh.
        levels.jump_max_level = std::min(levels.max_level + 1, mesh.max_level());
#else
        levels.jump_max_level = levels.max_level;
#endif
        return levels;
    }
}
