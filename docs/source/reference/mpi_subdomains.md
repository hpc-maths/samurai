# MPI subdomains and exchanges

With MPI, each process, or **rank**, owns a subset of the mesh cells. This subset defines its **subdomain**.
A rank computes on its own cells and stores the neighbouring cells required by its stencils as ghosts.
The MPI layer discovers these neighbours, exchanges the required geometry, and updates ghost values and adaptation tags.

This reference describes the invariants, data layout, communication sequence, and costs of that layer.
It targets contributors modifying the MPI implementation and users diagnosing parallel runs.
For build and execution instructions, see the {doc}`MPI how-to guide <../howto/mpi>`.
For cell migration, see the {doc}`load balancing reference <load_balancing>`.

The MPI layer is enabled by `SAMURAI_WITH_MPI`.
It supports multiresolution meshes (`MRMesh`) and meshes constructed from a `Box` or from a `DomainBuilder`, whose domain may have holes.
Unless stated otherwise, names are in `samurai`; names explicitly prefixed by `detail::` are in `samurai::detail`.

(reference-mpi-rules)=

## Communication invariants

Two invariants govern every exchange between a pair of ranks.

1. **Send and receive decisions are symmetric.**
   Both ranks must independently reach the same decision.
   A receive without a matching send would block indefinitely.
   Once the neighbourhood is established, level-dependent exchange decisions therefore depend only on `LevelBoundingBoxes`, which both ranks hold identically, never on the possibly incomplete copy of a neighbour's cells.
2. **The available geometry covers every read.**
   At each level, a rank stores every neighbour cell within `Mesh_base::neighbourhood_margin()` of its subdomain.
   This margin bounds the cells required by ghost construction, prediction, and graduation.

`NeighbourhoodScope` enforces the first invariant; `neighbourhood_margin()` enforces the second.
When a mesh is constructed, `detail::check_exchange_plan` verifies that matching sends and receives have identical sizes, and, in debug builds, `detail::check_exchange_plan_cells` that they hold the same cells in the same order.
A mismatch aborts the run with a diagnostic instead of causing silent data corruption or a deadlock ({ref}`reference-mpi-plan`).

(reference-mpi-example)=

## Running example

The examples below use a two-dimensional multiresolution mesh on four ranks.
The domain is the unit square, levels range from 2 to 6, and the mesh is adapted three times to the indicator of a disk of radius 0.2 centred at $(0.35, 0.4)$:

```c++
auto config = samurai::mesh_config<2>().min_level(2).max_level(6);
auto mesh   = samurai::mra::make_mesh(samurai::Box<double, 2>({0., 0.}, {1., 1.}), config);
auto u      = samurai::make_scalar_field<double>("u", mesh);

samurai::make_bc<samurai::Dirichlet<1>>(u, 0.);
auto adapt = samurai::make_MRAdapt(u);
auto mra   = samurai::mra_config().epsilon(1e-2);

// Repeat three times: set u to the disk indicator on the current mesh,
// then call adapt(mra).
```

```bash
mpiexec -n 4 ./example
```

The constructor initially assigns 16 rows at level 6 to each rank.
Adaptation refines or coarsens cells locally but does not change their owner.

```{diagram}
:svg: figures/mpi_subdomains_partition.svg

Initial partition and adapted mesh. Left: owned cells by rank. Right: for each pair of ranks, the levels involved in cell, tag, and ghost exchanges (`NeighbourhoodScope::exchanges_with`), and each rank's level-6 box (`Mesh_base::subdomain_boxes()`).
```

| Rank | Owned cells | Cells at levels 3, 4, 5, 6 | Coarsest owned level | Ghost reach |
| --- | --- | --- | --- | --- |
| 0 | 265 | 0, 34, 83, 148 | 4 | 0.75 |
| 1 | 514 | 0, 16, 90, 408 | 4 | 0.75 |
| 2 | 361 | 0, 26, 91, 244 | 4 | 0.75 |
| 3 | 49 | 5, 44, 0, 0 | 3 | 1.5 |

Here, `max_stencil_radius() = 2`, `prediction_stencil_radius = 1`, and `graduation_width() = 1`.
The multiresolution configuration sets the stencil radius to at least 2 unless minimal ghost width is explicitly disabled.
The ghost reach is given by `ghost_physical_reach()`.

(reference-mpi-partition)=

## Partition and geometric representation

### Initial partition

For a mesh constructed from a `Box` or a `DomainBuilder`, the domain is created at `mesh_config::start_level()`, which defaults to the maximum level.
`Mesh_base::partition_mesh` assigns a contiguous block of cells to each rank, in traversal order: with $n$ cells at the start level, rank `r` receives the cells $\lfloor r n / \mathrm{size} \rfloor$ through $\lfloor (r + 1) n / \mathrm{size} \rfloor - 1$.
The ranks therefore differ by one cell at most, whatever the number and the lengths of the intervals.
An interval that straddles two blocks is split between them.
For a box whose number of rows is a multiple of the number of ranks, each block consists of whole rows in 2D and of whole rows of planes in 3D.

In the running example, the 64 rows at level 6 are divided into four blocks of 16 rows: rank `r` owns rows $16r$ through $16r + 15$.

Constructors from a cell array or cell list, `Mesh_base(ca, config)`, preserve the caller's distribution: the supplied cells are owned by the rank that supplies them.
The global domain is the union of all subdomains, assembled with one `all_gather`.

### Partition changes

Adaptation never transfers ownership: refinement and coarsening occur on the rank that owns the cell.
Only load balancing changes the partition.
It assigns a destination rank to each cell, migrates cells and field values, and constructs a new mesh ({doc}`load balancing reference <load_balancing>`).
With `--load-balancing-at N`, `make_MRAdapt` rebalances every `N` adaptation calls using `load_balancing::SFC<load_balancing::Hilbert>`.

### Subdomain and level boxes

The **subdomain** is the region covered by the cells owned by a rank.
`construct_subdomain()` projects all owned cells onto the maximum level, then builds a level pyramid by outward set projection (`.on(level)`).
The result is available through `Mesh_base::subdomain(level)` for every level from 0 to `max_level()`.

`construct_subdomain(ref_mesh)`, used when `Mesh_base(ca, ref_mesh)` constructs an adapted or load-balanced mesh, first checks whether the new cells cover the same region as those of `ref_mesh`.
The cells of a mesh do not overlap, so the new cells cover the subdomain of `ref_mesh` exactly when they have its volume and lie inside it.
The volume is compared first, as a number of cells of the maximum level; it is cheap and rejects most meshes whose region changed.
The new cells that `ref_mesh` also holds lie in its subdomain, so only the others are tested against it; after an adaptation they are just the refined and coarsened cells.
When both tests pass, the subdomain pyramid and its level boxes are copied from `ref_mesh`. This is the usual case, since adaptation moves no cell between ranks.
Otherwise, for example after load balancing has migrated cells, the subdomain is built again from all owned cells as above.

At the maximum level, subdomains are disjoint.
At coarser levels, outward projection can make them overlap.
In the running example, all four subdomains contain the same single level-0 cell.

At each level, the tight cell-aligned bounding box of a subdomain is represented by `LevelBoundingBox` and computed by `level_bounding_boxes`.
Bounds are half-open, $[lo, hi)$, in every direction.
`Mesh_base::subdomain_boxes()` stores the local boxes when several ranks are used; `MPI_Subdomain::boxes` stores those of each neighbour.

| Rank | Level 4 | Level 5 | Level 6 |
| --- | --- | --- | --- |
| 0 | `[0, 16) x [0, 4)` | `[0, 32) x [0, 8)` | `[0, 64) x [0, 16)` |
| 1 | `[0, 16) x [4, 8)` | `[0, 32) x [8, 16)` | `[0, 64) x [16, 32)` |
| 2 | `[0, 16) x [8, 12)` | `[0, 32) x [16, 24)` | `[0, 64) x [32, 48)` |
| 3 | `[0, 16) x [12, 16)` | `[0, 32) x [24, 32)` | `[0, 64) x [48, 64)` |

In a periodic direction, a box also represents its periodic images, its translates by one period in either direction.
The period at a level is the extent of the domain, which is a box when periodic, in cells of that level; `Mesh_base::level_periods()` returns these periods as `LevelPeriods`, zero in a nonperiodic direction.
After Hilbert-curve rebalancing, subdomains follow curve segments rather than stripes, and their boxes can overlap substantially.

(reference-mpi-holdings)=

## Data stored by each rank

### Local mesh and global domain

Each rank owns a complete mesh object for its local cells.
It contains:

- the cell arrays for the mesh ids `cells`, `cells_and_ghosts`, `proj_cells`, `union_cells`, and, for an `MRMesh`, `reference`;
- the union of its owned cells, `Mesh_base::get_union()`;
- its subdomain pyramid and level boxes;
- the global domain, identical on all ranks;
- its neighbourhood, `Mesh_base::mpi_neighbourhood()`;
- its ghost and tag exchange plan, `Mesh_base::exchange_plan()`.

`update_sub_mesh` constructs scheme ghosts from neighbour cells within `max_stencil_radius()` of the local subdomain and derives prediction ghosts by projection.
A prediction ghost lies within the prediction radius of the subdomain, whichever rank holds the cells that need it.
Outside the domain, it lies in no subdomain: a rank keeps those that the cells of its neighbours need within the prediction radius of its own subdomain, as one process keeps them within that radius of the domain.
`complete_reference_from_neighbours` adds remotely owned children needed by out-of-domain ghosts, at every level of the reference, down to `min_level() - 2`.
This ensures that boundary operators read the same children as in a sequential run.
Before these children, it adds the out-of-domain ghosts held by a neighbour whose computing rank is the local rank (`for_each_owned_outer_ghosts`).
Adaptation reads these ghosts from level `min_level() - 1` upward; without this step, a rank whose cells near the boundary are much finer would hold none of them, and no rank would fill them.

The global domain at every level, including its corners, its faces and the overlaps of their outer layers (`Domain::direction_overlap`), is stored in an immutable `Domain` (`include/samurai/domain.hpp`) through a `std::shared_ptr<const Domain>`.
Adapted meshes, rebalanced meshes, and neighbour copies share this object.
The overlaps depend on the ghost width, which the `Domain` holds (`Domain::ghost_width`): a mesh built from another one with a different ghost width takes a copy of its domain and computes the overlaps again (`Domain::set_ghost_width`), and the other mesh keeps its own.
The domain is not serialized: a received neighbour mesh reuses the receiver's pointer.
Operations such as `set_origin_point`, `set_scaling_factor`, and `box_like` use copy-on-write and modify only the calling mesh's copy.

### Neighbour copies

Each neighbour is represented by `MPI_Subdomain<Mesh>`, containing its rank, a mesh copy, and its subdomain boxes.
The subdomain is always complete; the cell arrays can be complete or restricted to a halo.
`Mesh_base::neighbour_meshes_extent()` distinguishes these states:

| State | Contents of each neighbour copy | When it occurs |
| --- | --- | --- |
| `NeighbourMeshExtent::halo` | Cells clipped to the local halo at shared levels; no union cells | After construction with a restricted scope, or after `release_full_neighbour_meshes()` |
| `NeighbourMeshExtent::full` | Every cell of every mesh id, union cells, and configuration | With a full scope, or after `update_mesh_neighbour()` |

```{diagram}
:svg: figures/mpi_subdomains_rank_view.svg

Neighbour data stored by rank 3 after construction. The margin is 16 cells at each level. At level 6 it reaches rank 2 only; at level 5 it also reaches rank 1; at level 4 it covers the whole domain. Rank 3 therefore stores all cells of rank 2, the nearby level-4 and level-5 cells of rank 1, and the level-4 cells of rank 0.
```

For the running example, the numbers of stored `cells` are:

| Holder | Copy of rank 0 | Copy of rank 1 | Copy of rank 2 | Copy of rank 3 |
| --- | --- | --- | --- | --- |
| rank 0 | local | 514 / 514 | 117 / 361 | 49 / 49 |
| rank 1 | 265 / 265 | local | 361 / 361 | 49 / 49 |
| rank 2 | 117 / 265 | 514 / 514 | local | 49 / 49 |
| rank 3 | 34 / 265 | 106 / 514 | 361 / 361 | local |

Each entry gives `stored cells / total cells`.
A halo can therefore be complete even under a restricted scope.

`ensure_full_neighbour_meshes()` collectively obtains complete copies when an algorithm needs them.
`release_full_neighbour_meshes()` restores the construction-time halo without communication, provided the scope is restricted.
Both operations preserve the exchange plan, which only reads halo cells.
The load balancer uses them around strategies that do not declare `supports_neighbour_halos`.

`update_mesh_neighbour()`, `update_neighbour_subdomain()`, and `update_meshid_neighbour(id)` refresh copies of the **same geometry**.
They preserve the recorded plan and invalidate the received entry tables; a Debug build also checks that the plan remains valid.
Changing the owned cells requires constructing a new mesh, which rediscovers or reuses a neighbourhood as appropriate and records a new plan.

(reference-mpi-neighbourhood)=

## Neighbour discovery

Two ranks are neighbours if ghost construction on either rank can read cells owned by the other, including through a third, thinner subdomain.
The physical ghost reach of a rank is

$$
\operatorname{reach} = (2R + 4P + 4)\,h_{l_{\min}},
$$

where $R$ is `max_stencil_radius()`, $P$ is `prediction_stencil_radius` when `min_level() != max_level()` and zero otherwise, and $h_{l_{\min}}$ is the cell length at the coarsest level locally occupied by owned cells.
An empty rank has zero reach.
The terms $2R$ and $4P + 4$ bound, respectively, scheme-ghost construction and prediction-ghost construction, including outward projection.

In the running example, $R = 2$ and $P = 1$, giving 12 coarse-cell widths: 0.75 for ranks 0 to 2 and 1.5 for rank 3.
Every pair of ranks is therefore a neighbour, although restricted exchanges later remove unnecessary messages and cells at individual levels.

`find_neighbourhood` proceeds in three stages:

1. **Global compact exchange.** One `all_gather` collects a `mpi_neighbor::SubdomainBoundingBox` per rank: the maximum-level subdomain box in physical coordinates, its cell length, and its ghost reach.
   A second one collects the coarsest level that each rank owns.
2. **Bounding-box screening.** Two ranks are candidates if their boxes overlap after expansion by the larger ghost reach, with a minimum of one maximum-level cell.
   `SubdomainBoundingBox::could_be_neighbor` evaluates integer cell gaps so that both ranks obtain exactly the same result.
   Periodic shifts by the domain extent are also tested.
3. **Cell-based confirmation.** Each rank sends its subdomain to its candidates.
   A candidate remains a neighbour only if this subdomain intersects the locally expanded subdomain, or one of its periodic images.
   The two subdomains are taken at the coarsest level that either rank owns.
   The larger reach is a number of cells of this coarsest level, which is thousands of maximum-level cells when the levels are far apart: at the maximum level, the subdomain sent and its expansion would grow with it.
   Outward projection makes a subdomain at a coarser level cover the subdomain, so no neighbour is missed, and a pair is kept in excess only when it lies beyond the reach by less than two cells of the comparison level.
   An extra neighbour costs exchanges and does not change the result.

Finally, `update_neighbour_subdomain()` exchanges complete subdomain pyramids, from which each rank computes its neighbours' level boxes.

### Reusing a neighbourhood

When `Mesh_base(ca, ref_mesh)` constructs an adapted mesh, it can reuse `ref_mesh`'s neighbourhood.
One global `all_reduce` checks, on every rank, that the maximum-level subdomain is unchanged and that the current periodicity and ghost reach match the values recorded when `ref_mesh`'s neighbourhood was discovered.
If so, neighbour ranks, boxes, and subdomains are copied; their cell arrays are received during finalization.
Otherwise, discovery runs again.
In a ten-adaptation run of the {ref}`running example <reference-mpi-example>`, with the disk moving by $1/128$ per adaptation after the third, 9 meshes were constructed and 5 reused their neighbourhood.

The reach must be checked because coarsening can expose a coarser local level and increase the physical reach even when the maximum-level subdomain is unchanged.

The periodicity and the reach are compared with the values recorded at discovery, not with those of `ref_mesh`'s current configuration.
That configuration can change after discovery through `cfg()`, and in the self-aliased form `mesh = {cells, mesh}` it is also the configuration of the new mesh:

```cpp
mesh.cfg().periodic(true);
mesh = {mesh[mesh_id_t::cells], mesh};
```

Comparing current values would then always find them equal, and the periodic mesh would keep a neighbourhood found without the wrap.
The same snapshot covers a stencil radius changed through `cfg().max_stencil_radius()`.

(reference-mpi-scope)=

## Exchange scope

Neighbour discovery determines the ranks that may interact.
`NeighbourhoodScope<dim>` (`mpi/neighbourhood_scope.hpp`) then determines, independently at each level, whether a pair exchanges data and which cells are sent.
This separation avoids treating a geographically distant level as active merely because two ranks are neighbours at another level.

| Operation | `NeighbourhoodScope::full()` | `NeighbourhoodScope::restricted(own_boxes, margin, periods)` |
| --- | --- | --- |
| `exchanges_with(boxes, level)` | Always true | `are_near(own_boxes, boxes, level, margin, periods)` |
| `shares_cells_with(boxes, level)` | Always true | `are_near(own_boxes, boxes, level, 2 * margin, periods)` |
| `cut_for(lca, boxes, level)` | Returns `lca` unchanged | Returns `clip(lca, boxes[level], margin, periods[level])` |

`are_near(a, b, level, margin, periods)` is symmetric and returns false if either subdomain is empty at that level.
Otherwise, it requires the box separation to be strictly less than `margin` cells in every direction, directly or through a periodic direction.
The images of a box are its translates by every combination of -1, 0, and 1 period along the periodic directions, so the test is made direction by direction.
A pair can be near both directly and through the wrap, as two ranks that split a periodic direction are.
`clip` retains rows and intervals within `margin` cells of the target box or of one of its periodic images and preserves the original storage index of each clipped interval.
Along each direction, the ranges near the box and near its two images are merged where they overlap, so a cell is sent once even when the margin exceeds the period at coarse levels.
`NeighbourhoodScope::of_neighbour(boxes)` returns the scope a neighbour decides from, with its boxes and the same margin and periods, for the readers that redo its clipping (`release_full_neighbour_meshes`).

`shares_cells_with` deliberately uses a wider, cell-independent test than `cut_for`.
The former keeps send decisions symmetric; the latter transmits only the geometry required by the receiver.

### Scope selection and margin

`Mesh_base::neighbourhood_scope()` returns:

- `full()` without MPI or when `SAMURAI_WITH_PETSC` is enabled;
- `restricted(subdomain_boxes(), neighbourhood_margin(), level_periods())` otherwise, with or without periodic directions.

The selection depends only on the build and mesh configuration, so all ranks choose the same scope.
In the restricted case, the margin is

$$
\operatorname{margin} = \max\bigl(2R + 4P + 8,\;2(w + 1)\bigr),
$$

expressed in cells of the level being processed.
Here $w$ is `graduation_width()`, while $P$ is the configured prediction radius.
The first term bounds ghost construction with four cells of slack; the second bounds graduation.
`make_graduation` rejects a restricted scope whose margin is smaller than $2(w + 1)$ by throwing `std::invalid_argument`.
The running example uses $\max(16, 4) = 16$ cells.

```{diagram}
:svg: figures/mpi_subdomains_scope.svg

Cells in mesh id `cells` exchanged by the six rank pairs during mesh construction. The full scope sends whole meshes; the restricted scope clips them. Ranks 0 and 2 do not exchange at level 6, ranks 1 and 3 do not exchange at level 6, and ranks 0 and 3 exchange at neither level 5 nor level 6.
```

At level 6, the boxes of ranks 0 and 2 are 16 rows apart.
Because the proximity test is strict, this equals the margin and no exchange occurs at that level.
At level 5, their separation is 8 rows, so they exchange.
Rank 0 sends 117 of its 265 cells to rank 2 and only its 34 level-4 cells to rank 3.

(reference-mpi-time-step)=

## Communication during a time step

```{diagram}
:svg: figures/mpi_subdomains_time_step.svg

Communication during mesh adaptation, periodic load balancing, and scheme evaluation. Labels distinguish global collectives, exchanges with every neighbour, and level-dependent exchanges under a restricted scope.
```

The routines below are collective either globally or over neighbourhoods.
All ranks must invoke them in the same order.

### Mesh construction

Constructors, cell-changing adaptation iterations, and load balancing create meshes.
`Mesh_base` performs the following sequence:

1. `construct_subdomain` builds the local subdomain pyramid and boxes without communication. For a mesh adapted from a reference mesh, it copies them from the reference when the owned cells cover the same region, and builds them again otherwise ({ref}`partition and subdomain <reference-mpi-partition>`).
2. `exchange_neighbour_meshes` either reuses a reference neighbourhood after one `all_reduce`, or runs `find_neighbourhood` and `update_neighbour_subdomain`.
3. `finalize_mesh` invalidates obsolete entry tables and exchange plans, then exchanges:
   1. `cells`, before ghost construction;
   2. `cells_and_ghosts`, while prediction ghosts are built when `min_level() != max_level()`;
   3. `reference`, so `complete_reference_from_neighbours` can add sources required by out-of-domain ghosts;
   4. the remaining mesh ids, the completed `reference`, and the configuration.

   Under a restricted scope, `exchange_neighbour_cells` sends a mesh-id bitmask followed by the nonempty levels selected by `shares_cells_with` and clipped by `cut_for`.
   The domain, subdomain, and union are not included.
   Under a full scope, the final step is `update_mesh_neighbour()`, which serializes the complete mesh.
4. `record_exchange_plan` builds and verifies the plan used by subsequent ghost and tag updates.

### Ghost update

`update_ghost_mr(fields...)` updates all supplied fields together.
Each subdomain message contains values for every field and is sent only to ranks present in the plan at the current level.

1. **Descending pass, from `max_level()` to 0:** exchange interface and out-of-domain ghost values, update periodic ghosts, compute out-of-domain ghosts with `update_outer_ghosts`, exchange again to redistribute the out-of-domain ghosts from their computing rank, copy outer corners to the two lower levels, update periodic ghosts again, and project fields to the next lower level.
2. **Ascending pass, from level 1 to `max_level()`:** predict field values, exchange subdomains, and update periodic ghosts.

Subdomain exchanges use `detail::exchange_subdomains_merged` and the recorded plan.
Periodic exchanges use `update_ghost_periodic` and the same plan, one periodic direction after the other, because a direction reads at the corners the ghosts that the previous directions filled.
Interface cells lie inside the global domain and belong to a neighbouring rank. Out-of-domain ghosts lie outside the global domain and are filled by boundary conditions. All these cells may lie outside the local subdomain; out of domain always refers to the global domain, never to the subdomain. A real cell has a cell owner, the rank that holds it; an out-of-domain ghost has none, but it has a computing rank, the one that evaluates its boundary condition: the rank whose subdomain holds the boundary cell the condition fills it from, layer by layer (`out_of_domain_ghosts_sent_to`, `out_of_domain_ghosts_received_from`).
The computing rank computes the value and sends it to the ranks that store the ghost.

On a domain that is not a box, a ghost at a re-entrant corner (the corner of a hole) lies within the ghost width of the faces of several directions.
In one process, `update_outer_ghosts` handles the directions in the order +x, -x, +y, -y (+z, -z), and a direction writes the ghost only when its write tables select it.
At the iteration of the ghost's level, the boundary condition and the extrapolation beyond its layers write it when it faces a boundary cell of that level, the projection of the boundary condition when it faces a finer boundary cell, and the extrapolation from an inner ghost that covers finer boundary cells only when the whole extrapolation stencil is in the reference.
At the iteration of the level below, the prediction writes it when its parent faces a boundary cell one level coarser.
The direction that writes the ghost last gives its value, and its computing rank is the rank of the boundary cell of that direction; a ghost no direction writes goes to the last direction whose outer layer holds it.
`detail::outer_layers_delegated_to_other_directions` (`bc/outer_ghost_selection.hpp`) computes, for each direction, the ghosts whose value it delegates to another one, with the selections of the write tables (`detail::outer_layer_written_in_direction`), from the cells and the reference of the rank and those its neighbours sent, so that the rule depends on the mesh only, not on the boundary conditions of the field.
Only the overlaps of the outer layers need it: `Domain` computes them once for the ghost width of the mesh, they are empty on a box, and elsewhere a ghost belongs to the only direction whose outer layer holds it.

#### Why the ranks agree on the direction of a ghost

Two ranks that hold an out-of-domain ghost $g$ of level $L$ must find the same direction for it: each one decides from its own cells and from the copies of its neighbours, and a disagreement makes them expect different ghosts.
The argument below uses $R$ = `max_stencil_radius()`, which is also the ghost width, $h = \lceil R / 2 \rceil$, the prediction radius $P$, and the margin $M$ of the restricted scope.

**The rule is pointwise.** Whether direction $k$ gives $g$ depends on the domain, which every rank holds whole, and on whether each direction writes $g$.
Whether a direction $d$ writes $g$ reads, along the axis of $d$ through $g$:

| Write | Reads |
| --- | --- |
| projection of the B.C. ($L$ < max level) | the reference at $g$; the union of the finer cells at $g - t d$, $1 \le t \le h$ |
| B.C. and extrapolation from a boundary cell | the reference at $g$; the cells of $L$ at $g - \ell d$, $1 \le \ell \le R$ |
| extrapolation from an inner ghost | the reference at $g - m d$, $0 \le m \le 2R - 1$, where the stencil lies; the union and the cells of $L$ at $g - \ell d$, $2 \le \ell \le R$ |
| prediction ($L$ > min level) | the reference at $g$; the cells of $L - 1$ at $p - t d$, $1 \le t \le h$, where $p$ is the parent of $g$ |

**Cells are seen within the margin.** Let $c$ be a cell of level $l \le L$ of a rank $N$, less than $M$ cells of level $l$ from the box of a rank $A$ at that level, and less than $2R + 2P + 2$ cells of level $L$ from it.
$N$ is a neighbour of $A$: its ghost reach is at least $(2R + 4P + 4) h_L$, since it owns a cell of level $l \le L$, and `find_neighbourhood` keeps the pairs closer than the larger of their reaches.
$c$ lies in the box of $N$ at level $l$, so the two boxes are less than $M$ apart: the pair exchanges at level $l$ (`are_near`), and `cut_for` keeps $c$ in the copy $A$ receives.

**The cells read are within the margin.** A ghost that $A$ holds lies within the reach of its ghost construction, $e = R + 2P + 2$ cells of level $L$ of its box (half of `ghost_physical_reach`).
The cells of level $L$ read for $g$ lie within $e + R = 2R + 2P + 2 < M$ cells of that box, those of level $L - 1$ within $\lceil e / 2 \rceil + h + 1 < M$ cells of level $L - 1$, and the cells of coarser levels closer still.
Both ranks therefore see every cell of level $L$ and below that the rule reads: those of the global mesh.

**The union is computed from the coarser cells.** The union of the finer cells at $x$ cannot be read from the finer cells: a cell of level $L + j$ inside $x$ lies up to $2^j (e + R)$ cells of its level from the box of $A$, beyond $M$ as soon as $j \ge 1$ and $R \ge 2$, and $A$ does not receive it.
`detail::GatheredCellSets` takes the union as the cells of the domain at level $L$ that no cell of level $L$ or below covers, which the previous paragraph shows both ranks know.
`a_face_refined_beyond_the_margin_gives_its_ghosts_on_every_rank` (`tests/mpi/test_outer_ghosts.cpp`) splits a face of a hole from level 3 to level 7 on one rank, out of the reach of the other: with the projection of the finer cells, the two ranks expected different ghosts and the run aborted.

**What remains assumed.** The extrapolation from an inner ghost requires its whole stencil in the reference, up to $e + 2R - 1 = 3R + 2P + 1$ cells of the box of $A$, within the margin whenever $R < 2P + 7$.
A reference cell, however, is not a cell of the subdomain of the rank that holds it: a rank whose box lies $M$ cells or more away and whose ghosts reach the stencil is not a neighbour, and the argument above does not cover it.
This case is not proven. `detail::check_exchange_plan_cells` detects any resulting disagreement in debug builds, and the MPI tests of the outer ghosts run it in every build.

**Agreement is not the sequential result.** The ranks can agree on the direction and on the cells they exchange while a ghost of the sequential reference is held by no rank, or while the rank that projects a ghost holds only some of its children: every rank then receives the same wrong value, and neither check fails.
The MPI tests of the outer ghosts therefore compare the values of every rank with a run that has all the cells on one rank, on a partition in columns and on partitions that scatter the cells in blocks over 2, 3 and 4 ranks.

For an AMR mesh, `update_ghost` performs no subdomain exchange.

### Adaptation

One multiresolution adaptation iteration, `Adapt::harten`, performs these steps:

1. Update ghosts of the adapted fields with `update_ghost_mr`.
2. Compute details and tags locally.
   During detail tagging and final tag propagation, `update_tag_subdomains` exchanges interface tags from the plan: first with overwrite semantics (`erase = true`), then with a bitwise OR to merge contributions.
3. Build the new local cells and grade them with `make_graduation(new_cells, mesh)`, which uses `mesh.neighbourhood_scope()`.
   Graduation performs one `all_reduce` for the level range.
   From the maximum level downward, `exchange_level_mpi` sends each required region `F[l]` to active neighbours at level `l`, clipped by `cut_for`.
   For stencil radii of at least 2, boundary-contiguity exchanges and an `all_reduce` repeat until no rank changes `F[l]`.
4. Use one `all_reduce` to detect a fixed point.
   If no cells changed anywhere, stop without constructing a mesh.
5. Otherwise, construct the new mesh, update ghosts of the other fields, and transfer field values.
   The transfer reads already updated ghosts and requires no additional communication.

Graduation bases its exchange decisions on the old mesh boxes and sends cells of the new mesh.
This is valid because adaptation does not migrate cells: the old subdomain boxes bound the newly created local cells.

### Load balancing

Explicit `LoadBalancer` calls, or every `N` adaptations with `--load-balancing-at N`, can migrate cells.
The strategy computes destinations, one `all_to_all` distributes migration counts, and point-to-point messages transfer cells and field values to arbitrary ranks.
If any cell moved, a new mesh is built and discovers its new neighbourhood.
If no cell moved globally, the mesh and fields remain unchanged.
See the {doc}`load balancing reference <load_balancing>` for the full algorithm.

### Scheme evaluation

A scheme calls `update_ghost_if_needed` before evaluating local cells.
The evaluation of the cells and of the fluxes is local.
On a domain that is not a box, the directional boundary conditions applied before the fluxes of a direction need an MPI exchange at the re-entrant corners, described below: every rank must take part in it.
Both ranks evaluate an interface between an owned cell and a ghost, each for its own cell.

On a domain that is not a box, a scheme applies the boundary conditions of a direction again before its fluxes in that direction (`FVScheme::apply_directional_bc`): at a re-entrant corner, the ghost update has left the value of the last direction.
Each rank applies them from its own boundary cells, then `update_directional_bc_ghosts` sends the ghosts of that axis that lie within the outer layer of another axis from the rank of their boundary cell to the ranks that hold them.
The plan records these ghosts per axis (`received_directional_bc_ghosts`, `sent_directional_bc_ghosts`, `directional_bc_ghosts_sent_to`); on a box they are empty and nothing is sent.

With MPI, a level jump can border a neighbour whose cells are finer than every local cell.
`flux_levels` and the legacy traversal therefore inspect jumps up to `max_level + 1` of the local cells, bounded by the mesh's maximum level.
A fine interface clipped by a subdomain boundary can begin at the second child of its coarse cell.
This is the only case that uses the flux-table receiving mode `coarse_odd` ({ref}`level jumps of flux-based schemes <reference-flux-based-level-jumps>`).
The four-stripe example has no such row; after Hilbert-curve rebalancing on three ranks, it has two.

### Output and global quantities

`samurai::save` is collective and writes all ranks to one file.
Global quantities such as cell sums require an explicit user-defined reduction ({doc}`MPI how-to guide <../howto/mpi>`).

(reference-mpi-plan)=

## Exchange plan

`NeighbourExchangePlan` (`mpi/exchange_plan.hpp`) records ghost and tag exchanges once per mesh.
For each level and each neighbour with data to send or receive, an `Exchange` stores four ranges of `StorageRun` objects, two more per periodic direction, and two more per axis for the B.C. ghosts of a domain that is not a box.
A run is a half-open range of consecutive field-storage indices.

| Range | Selected cells |
| --- | --- |
| `received_interface` | Local reference cells that also belong to the neighbour's subdomain and reference |
| `received_out_of_domain_ghosts` | Local out-of-domain ghosts computed by the neighbour (`out_of_domain_ghosts_received_from`) |
| `sent_interface` | Neighbour reference cells that also belong to the local subdomain and reference |
| `sent_out_of_domain_ghosts` | Neighbour out-of-domain ghosts computed locally (`out_of_domain_ghosts_sent_to`) |
| `received_periodic_ghosts[d]` | Local periodic ghosts along `d` whose image, their translate by one period, is a cell of the neighbour's reference |
| `sent_periodic_images[d]` | Local reference cells that are the image of a periodic ghost of the neighbour along `d` |
| `received_directional_bc_ghosts[axis]` | Local out-of-domain ghosts that the B.C. of the faces of `axis` fills from a boundary cell of the neighbour, within the outer layer of another axis (`directional_bc_ghosts_received_from`) |
| `sent_directional_bc_ghosts[axis]` | Neighbour out-of-domain ghosts that the B.C. of the faces of `axis` fills from a local boundary cell, within the outer layer of another axis (`directional_bc_ghosts_sent_to`) |

The runs of the four first ranges follow each other in the order of the table, so that the cells received, with or without the out-of-domain ghosts, form one range, and so do the cells sent.
The periodic ranges come next, direction by direction, then, on a domain that is not a box, the directional ranges, axis by axis, the received range before the sent one.
The directional ranges are empty on a box, along an axis whose outer layers overlap no other, and in the axes a mesh does not have.
Both ranks traverse equivalent set expressions, so sent cells are ordered exactly as the receiver expects.
Ghost updates use `ExchangedCells::interface_and_out_of_domain_ghosts`; tag updates use `ExchangedCells::interface`.
Before the fluxes of an axis on a domain that is not a box, `update_directional_bc_ghosts(field, axis)` exchanges `ExchangedCells::directional_bc_ghosts_<axis>` (`directional_bc_ghosts(axis)`), after `FVScheme::apply_directional_bc` has applied the B.C. of that axis again; it throws `std::invalid_argument` for an axis the field does not have.
`update_ghost_periodic` and `update_tag_periodic` exchange the periodic ranges of one direction at a time with `detail::exchange_ranges_on_plan`, and exchange tags in both directions.
`make_exchange_plan` omits pairs rejected by `exchanges_with` at a level.
Because it reads only cells inside the halo, full and restricted neighbour copies produce the same plan.

For rank 1 in the running example, interface and out-of-domain ghost counts are:

| Level | From rank 0 | To rank 0 | From rank 2 | To rank 2 |
| --- | --- | --- | --- | --- |
| 1 | 2 | 2 | 0 | 0 |
| 2 | 4 + 1 | 4 + 1 | 2 + 1 | 4 + 1 |
| 3 | 8 + 2 | 8 + 2 | 15 + 7 | 8 + 2 |
| 4 | 31 + 8 | 24 + 5 | 28 + 8 | 22 + 5 |
| 5 | 49 + 4 | 52 + 4 | 52 + 4 | 52 + 4 |
| 6 | 64 | 72 | 80 | 80 |

Entries of the form `a + b` denote `a` interface cells and `b` out-of-domain ghost cells; a single value denotes interface cells only.
Rank 1 also sends two level-1 cells to rank 3.
The pair is near at levels 0 to 5, but their references share no other cells.

### Verification

At the end of `finalize_mesh`, `record_exchange_plan` builds the plan from finalized neighbour copies.
`detail::check_exchange_plan` then exchanges expected cell counts and compares every send with the matching receive for interfaces, out-of-domain ghosts, the periodic images of each direction and the B.C. ghosts of each axis.
On mismatch, the rank reports the two ranks, level, category, and expected counts, then calls `abort`.
Under a restricted scope, the diagnostic also states that the margin does not cover the mesh.

Equal counts do not mean equal cells: two different selections of out-of-domain ghosts of the same size would pass, and the values would then be written into the wrong ghosts.
In debug builds, once the counts agree on every rank, `detail::check_exchange_plan_cells` sends the coordinates of the cells of the interface with the out-of-domain ghosts and of the B.C. ghosts of each axis through the plan itself, and each receiver compares them, one by one in the order of the message, with the cells it stores the values in.
It costs a ghost update of $\mathrm{dim} + 1$ integers per cell; the MPI tests of the outer ghosts call it in every build.

The plan is copied and swapped with the mesh and survives refreshes of identical neighbour geometry.
It does not depend on entry tables: setting `SAMURAI_ENTRY_TABLES=0` leaves it unchanged.

### Message execution

At each level, `detail::exchange_on_plan` posts one `MPI_Irecv` per neighbour with cells to receive, one `MPI_Isend` per neighbour with cells to send, and waits for all requests.
Message sizes come from the plan and are not transmitted.
Boost.MPI-native datatypes, such as `double` mapped to `MPI_DOUBLE`, are sent directly; other trivially copyable types are sent as bytes.
Buffers are reused across levels during a ghost update.
Tags are reserved above other samurai conventions and computed by `detail::plan_tag` as `base + 4 * level + message kind`.

(reference-mpi-determinism)=

## Partition independence and reproducibility

The intended invariant is that every partition produces the same global mesh and the same field values as a sequential run, up to floating-point reduction order.
The implementation enforces this through five mechanisms:

- **Global graduation semantics.** Each level combines the local required region with those of its neighbours; boundary contiguity likewise uses local and remote cells.
- **One computing rank per out-of-domain ghost.** The owner of the facing boundary cell computes each ghost layer, then distributes its value.
- **Complete boundary references.** `complete_reference_from_neighbours` supplies the same children that a sequential boundary operator would read.
- **Local adaptation.** Adaptation never migrates cells; load balancing transfers both cells and values explicitly.
- **Deterministic message ordering.** Exchanges follow the neighbourhood order, sorted by rank.

`python/compare.py` compares parallel runs with sequential runs.
CI exercises the demos on 1, 2, 3, 4, and 9 ranks; `tests/test_load_balancing.py` applies the same comparison to every load-balancing strategy.

Two qualifications remain:

- user-defined global reductions can differ in their last digits because addition order depends on the partition;
- local mesh contents and performance depend on rank count and load balancing even when global results are equivalent.

(reference-mpi-costs)=

## Costs and trade-offs

- **Neighbour discovery is global.** `find_neighbourhood` gathers one bounding box per rank on every rank, so this stage has global memory and communication costs.
  Reusing a neighbourhood replaces discovery with one `all_reduce`.
- **Coarse cells enlarge the neighbourhood.** Ghost reach is measured at the coarsest locally occupied level.
  A single coarse region can make many ranks neighbours.
  The restricted scope limits the resulting geometry and exchanges to nearby levels and cells.
- **Restricted scope reduces mesh-exchange time.** For eight ranks, [#841](https://github.com/hpc-maths/samurai/pull/841) reports 15.5 s instead of 30.0 s for the samurai-euler double Mach reflection at levels 3 to 8, and 0.94 s instead of 1.94 s for `finite-volume-advection-2d` at maximum level 10.
  These are specific measurements, not general performance bounds.
- **Plan construction has a fixed per-mesh cost.** `record_exchange_plan` traverses interfaces with each active neighbour at every level and exchanges verification counts, even if no ghost update follows.
- **A migration can pay part of the subdomain check before rebuilding.** `construct_subdomain(ref_mesh)` usually finds that the region changed from the volume alone.
  When a migration keeps the volume of a subdomain, the cells that changed are also tested against the subdomain of `ref_mesh` before all owned cells are projected.
- **Load balancing is not neighbourhood-local.** Migration counts use `all_to_all`, and strategies can assign cells to any rank.
- **Full neighbour copies consume memory.** Strategies such as `Metis`, `Scotch`, and `Diffusion` request complete neighbour meshes.
  The load balancer releases them back to halos when no cell moves.

(reference-mpi-headers)=

## Appendix: implementation map

| Header | Role | Main entities |
| --- | --- | --- |
| `mesh.hpp` | Partition, subdomain, neighbour geometry, mesh exchanges, and plan recording | `Mesh_base::partition_mesh`, `construct_subdomain`, `subdomain_boxes`, `neighbourhood_margin`, `neighbourhood_scope`, `level_periods`, `find_neighbourhood`, `exchange_neighbour_meshes`, `finalize_mesh`, `exchange_neighbour_cells`, `update_mesh_neighbour`, `update_neighbour_subdomain`, `update_meshid_neighbour`, `ensure_full_neighbour_meshes`, `release_full_neighbour_meshes`, `exchange_plan`, `MPI_Subdomain`, `NeighbourMeshExtent` |
| `domain.hpp` | Immutable domain shared by related meshes | `Domain` |
| `mpi/subdomain_bbox.hpp` | Physical bounding boxes used for neighbour screening | `mpi_neighbor::SubdomainBoundingBox`, `mpi_neighbor::compute_subdomain_bbox` |
| `mpi/level_bounding_boxes.hpp` | Per-level cell boxes, domain periods, proximity tests, and clipping | `LevelBoundingBox`, `LevelBoundingBoxes`, `LevelPeriods`, `level_bounding_boxes`, `are_near`, `clip` |
| `mpi/neighbourhood_scope.hpp` | Level-dependent exchange selection and clipping policy | `NeighbourhoodScope` |
| `mpi/outer_ghost_owner.hpp` | Computing rank of out-of-domain ghosts, used by the exchange plan and by reference completion | `for_each_owned_outer_ghosts`, `outer_layers_delegated`, `OuterGhostsDelegatedByDirection` |
| `bc/outer_ghost_selection.hpp` | The ghosts outside the domain that each direction of the ghost update writes, shared by the write tables and by the computing rank (implementation details) | `detail::outer_layers_delegated_to_other_directions`, `detail::outer_layer_written_in_direction`, `detail::GatheredCellSets` |
| `mpi/exchange_plan.hpp` | Ghost and tag plans, out-of-domain ghosts, and message execution | `NeighbourExchangePlan`, `StorageRun`, `RunRange`, `ExchangedCells`, `out_of_domain_ghosts_sent_to`, `out_of_domain_ghosts_received_from`, `make_exchange_plan`, `detail::exchange_on_plan`, `detail::exchange_ranges_on_plan`, `detail::exchange_field_values_on_plan`, `detail::pack_runs`, `detail::unpack_runs`, `detail::check_exchange_plan`, `detail::check_exchange_plan_cells`, `directional_bc_ghosts`, `directional_bc_ghosts_sent_to`, `directional_bc_ghosts_received_from`, `detail::plan_tag` |
| `mpi/serialization_traits.hpp` | Plain-value serialization of cell containers | Serialization traits for `Interval`, `LevelCellArray`, and `CellArray` |
| `ghost_construction.hpp` | Parts of the ghost construction that do not depend on the kind of mesh | `detail::add_intervals_to`, `detail::add_expanded_cells`, `detail::GhostReachFilter`, `detail::add_neighbour_scheme_ghosts`, `detail::add_periodic_scheme_ghosts` |
| `mr/mesh.hpp` | Multiresolution ghost geometry | `MRMesh::update_sub_mesh_impl` |
| `algorithm/update_ghost_mr.hpp` | Multiresolution ghost update | `update_ghost_mr`, `detail::update_ghost_mr_aggregated`, `detail::exchange_subdomains_merged` |
| `algorithm/update_subdomain.hpp` | Interface tag exchange | `update_tag_subdomains` |
| `algorithm/update_periodic.hpp` | Periodic ghost and tag exchange from the plan | `update_ghost_periodic`, `update_tag_periodic` |
| `periodic_bands.hpp` | Periodic ghosts of a level and their images, for the plan and local copies | `detail::PeriodicBands` |
| `algorithm/graduation.hpp` | Graduation and level-region exchange | `make_graduation`, `exchange_level_mpi` |
| `mr/adapt.hpp` | Adaptation and optional load balancing | `Adapt`, `make_MRAdapt` |
| `load_balancing/` | Partitioning strategies and migration | See the {doc}`load balancing reference <load_balancing>` |

`mpi/serialization_traits.hpp` affects the wire format.
All ranks of an executable must therefore be built from compatible headers.

(reference-mpi-settings)=

## Appendix: settings

| Setting | Effect |
| --- | --- |
| `SAMURAI_WITH_MPI` (CMake `WITH_MPI`, `SAMURAI_WITH_MPI`) | Enables the MPI layer |
| `SAMURAI_WITH_PETSC` | Forces full scope and complete neighbour meshes |
| `mesh_config::periodic(...)` | Adds the periodic images of the boxes to the restricted scope |
| `mesh_config::max_stencil_radius(r)`, `--max-stencil-radius` | Contributes to ghost reach and margin |
| `mesh_config::graduation_width(w)`, `--graduation-width` | Contributes to the margin |
| `mesh_config::start_level(l)`, `--start-level` | Sets the level of the initial partition |
| `--load-balancing-at N` | Rebalances every `N` `make_MRAdapt` calls with the Hilbert curve |
| `--dont-redirect-output` | Preserves standard output from nonzero ranks |
| `--timers` | Reports `exchange neighbour meshes`, `update_mesh_neighbour`, `update_meshid_neighbour`, `complete_reference_from_neighbours`, `record_exchange_plan`, `make_graduation`, and `ghost update` |

(reference-mpi-tests)=

## Appendix: tests

| File | Coverage |
| --- | --- |
| `tests/test_level_bounding_boxes.cpp` | Level boxes, `are_near`, and `clip`, with and without periodic images |
| `tests/mpi/test_neighbourhood_exchanges.cpp` | Neighbour boxes; scope and margin; neighbourhood reuse; halos; restricted and full graduation; plan invariance and validation; ghost and tag exchanges for several value types with and without entry tables; load-balanced adaptation; full copies for strategies that require them; restricted scope and periodic plan ranges of periodic meshes |
| `tests/mpi/test_ghost_update_parallel.cpp` | Ghost values in 2D and 3D for stencil radii 1 to 3, periodic and nonperiodic cases, and neighbourhoods crossing intermediate subdomains |
| `tests/mpi/test_outer_ghosts.cpp` | Out-of-domain ghosts exchanged across a slit or a diagonal gap of the domain contain no domain cell; the out-of-domain ghosts of a hole cut between ranks, of a face of a hole refined from level 3 to level 7 beyond the margin of another rank or scattered over the ranks, and of a cubic hole scattered over the ranks are those of a sequential run, none left unfilled, and the ranks exchange the same cells; the directional B.C. ghosts of an axis the field does not have and the ghosts delegated by a direction that is not cartesian are refused; a box built from its cells has the plan of a box; a ghost that no rank holds has a single owner |
| `tests/mpi/test_initial_partition.cpp` | Initial partition of a box with fewer rows than ranks and of `DomainBuilder` domains with holes in 1D and 2D: every cell on one rank, at most one cell of difference between ranks |
| `tests/mpi/test_petsc_domain_shapes.cpp` | The PETSc assembly refuses a domain with a hole on several ranks, and gives the solution of an implicit diffusion step on a box built from cells, whatever the partition |
| `tests/mpi/test_flux_hole.cpp` | WENO5 fluxes around a hole against a run with every cell on rank 0, with the boundary cells of the hole on another rank than the cells that read their ghosts, and on a mesh built from a `DomainBuilder` with the partition of its constructor |
| `tests/mpi/test_mr_outer_ghosts.cpp` | Adaptation details read no unfilled out-of-domain ghost from level `min_level() - 1` upward, also on meshes periodic in one direction, where a neighbour can be reached only through the wrap |
| `tests/mpi/test_lb_ghosts.cpp` | Affine-field ghosts after load balancing on subdomains touching at corners |
| `tests/mpi/test_entry_tables_neighbours.cpp` | Entry-table invalidation when neighbour copies are refreshed |
| `tests/test_load_balancing.py` | Every strategy against sequential execution using `python/compare.py` |

(reference-mpi-limits)=

## Appendix: known limitations

- **Multiresolution ghost updates only.** `update_ghost` for AMR meshes performs no subdomain exchange.
- **No periodic `DomainBuilder`.** A mesh built from a `DomainBuilder` cannot be periodic, with or without MPI.
- **No PETSc on several ranks for a domain that is not a box.** The PETSc assembly gives each out-of-domain ghost the rank of a boundary cell beside it; at a re-entrant corner, the ghost lies beside the boundary cells of two faces, which can be on two ranks, and the ranks disagreed on its owner. `petsc::compute_cell_ownership` throws `std::runtime_error` on several ranks when the domain does not fill its bounding box, computed from its cells since `is_box()` only tells a domain built from a `Box`.
- **PETSc requires full scope.** PETSc assembly reads complete neighbour meshes.
- **Neighbour discovery is global.** Every rank gathers one bounding box per rank.
- **Builds must be compatible.** Serialization traits and message formats depend on the headers.
- **Neighbour updates require unchanged geometry.** Refresh routines cannot incorporate different owned cells; construct a new mesh instead.
