// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

/**
 * Load balancing: the driver `LoadBalancer`, its strategies, the weight
 * policies and the imbalance metrics.
 */
namespace samurai::load_balancing
{
    /**
     * Configuration of the load balancing *driver* (`LoadBalancer`).
     *
     * Only the parameters the driver itself reads live here. Each strategy
     * carries its own options struct, such as `DiffusionOptions`,
     * `MetisOptions` or `ScotchOptions`, so the two never overlap.
     */
    struct LoadBalanceConfig
    {
        /// `LoadBalancer::required()` returns true when the global imbalance
        /// `max(load)/avg(load) - 1` exceeds this threshold.
        double imbalance_threshold = 0.05;

        /// Not read by any code of the module: setting it has no effect.
        bool verbose = false;
    };

    /**
     * MPI tags reserved for the load balancing module.
     *
     * The migration exchanges a single message type per rank pair, hence a
     * single tag. The value is chosen high enough to avoid collisions with the
     * small literal tags used elsewhere in samurai (e.g. ghost updates).
     */
    inline constexpr int tag_migration = 4200;

    /**
     * MPI tag reserved for the neighbour-only scalar exchanges of the diffusion
     * strategy (degrees and loads). Distinct from @ref tag_migration so the two
     * cannot be confused if a future strategy interleaves them.
     */
    inline constexpr int tag_diffusion = 4201;

    namespace detail
    {
        /**
         * Whether a strategy partitions with only the cells of the meshes of the
         * MPI neighbours that lie near each rank (their halo, see
         * `Mesh_base::neighbour_meshes_extent()`). A strategy says so by
         * declaring `static constexpr bool supports_neighbour_halos = true;`.
         * Without it, `LoadBalancer` makes each rank hold the full meshes of its
         * neighbours before it partitions, as every rank did before the halos:
         * a strategy that reads them keeps working unchanged.
         */
        template <class Strategy>
        constexpr bool supports_neighbour_halos()
        {
            if constexpr (requires { Strategy::supports_neighbour_halos; })
            {
                return Strategy::supports_neighbour_halos;
            }
            else
            {
                return false;
            }
        }
    }
}
