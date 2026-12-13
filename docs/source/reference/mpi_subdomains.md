# MPI subdomains and exchanges

With MPI, each process (rank) holds part of the mesh, its subdomain, and computes on it alone.
To give the result one process would give, a rank must know enough of the meshes of the other ranks to build its ghosts, and receive their values before each evaluation.
This page follows one small mesh on four ranks through the partition, what each rank holds, and the messages of one time step, then lists the headers that implement them.
It is written for contributors who change the MPI layer and for users who want to know what an MPI run does; to build and run a program with MPI, see the {doc}`MPI how-to guide <../howto/mpi>`, and for the redistribution of the cells, the {doc}`load balancing reference <load_balancing>`.

The first sections explain the mechanism: {ref}`reference-mpi-rules`, {ref}`reference-mpi-example`, {ref}`reference-mpi-partition`, {ref}`reference-mpi-holdings`, {ref}`reference-mpi-neighbourhood`, {ref}`reference-mpi-scope`, {ref}`reference-mpi-time-step`, {ref}`reference-mpi-plan`, {ref}`reference-mpi-determinism` and {ref}`reference-mpi-costs`.
The appendices, from {ref}`reference-mpi-headers` on, list the headers, the settings, the tests and the known limits.

All the names below are in the namespace `samurai`, or `samurai::detail` where the text says `detail::`.
The MPI layer is compiled only with `SAMURAI_WITH_MPI` (see the {doc}`MPI how-to guide <../howto/mpi>`); it supports the multiresolution meshes (`MRMesh`), and a mesh built from a `Box`.

(reference-mpi-rules)=

## Two rules

Every exchange between two ranks follows two rules.

1. **Both ranks of a pair take the same decision.**
   A rank that posts a receive for a message its neighbour never sends waits indefinitely.
   So every decision to exchange something at a level is taken from data both ranks hold identically: the bounding boxes of the two subdomains at that level (`LevelBoundingBoxes`), never from the cells one rank happens to hold of the other.
2. **What a rank holds of a neighbour covers what it reads.**
   The ghosts of a rank, the graduation and the prediction read cells of the neighbours within a known distance of the subdomain.
   A rank holds every cell of a neighbour within a margin of its own subdomain (`Mesh_base::neighbourhood_margin()`), at each level, and the margin is larger than that distance.

When the second rule fails, the ranks disagree on the cells they exchange.
The mesh detects it when it is built and aborts with a message, in place of exchanging wrong values or waiting for a message that does not come ({ref}`reference-mpi-plan`).

(reference-mpi-example)=

## Running example

A multiresolution mesh of the unit square with levels 2 to 6, adapted three times to the indicator of a disk of radius 0.2 centred at (0.35, 0.4), on four ranks:

```c++
auto config = samurai::mesh_config<2>().min_level(2).max_level(6);
auto mesh   = samurai::mra::make_mesh(samurai::Box<double, 2>({0., 0.}, {1., 1.}), config);
auto u      = samurai::make_scalar_field<double>("u", mesh);
// u = 1 inside the disk, 0 outside, then adapted:
samurai::make_bc<samurai::Dirichlet<1>>(u, 0.);
auto adapt = samurai::make_MRAdapt(u);
auto mra   = samurai::mra_config().epsilon(1e-2);
adapt(mra); // three times, u set again on the new mesh after each call
```

```bash
mpiexec -n 4 ./example
```

The numbers on this page are those this program printed for its mesh; they come from the functions named in each section.

```{diagram}
:svg: figures/mpi_subdomains_partition.svg

The running example. Left: the cells of each rank; the constructor gives each rank 16 rows of level 6, and the adaptation keeps every cell on its rank. Right: for each pair of ranks, the levels at which they exchange cells, tags and ghost values (`NeighbourhoodScope::exchanges_with`), and the box of each rank at level 6 (`Mesh_base::subdomain_boxes()`).
```

| Rank | Cells | At levels 3, 4, 5, 6 | Coarsest level | Ghost reach (`ghost_physical_reach()`) |
| --- | --- | --- | --- | --- |
| 0 | 265 | 0, 34, 83, 148 | 4 | 0.75 |
| 1 | 514 | 0, 16, 90, 408 | 4 | 0.75 |
| 2 | 361 | 0, 26, 91, 244 | 4 | 0.75 |
| 3 | 49 | 5, 44, 0, 0 | 3 | 1.5 |

The mesh has `max_stencil_radius() = 2` (a multiresolution mesh raises the radius to 2 unless the configuration disables the minimal ghost width), `prediction_stencil_radius = 1` and `graduation_width() = 1`.

(reference-mpi-partition)=

## The partition

### The first split

The constructor from a `Box` builds the domain at the start level (`mesh_config::start_level()`, the max level when it is not set), and `Mesh_base::partition_mesh` gives each rank a contiguous block of it:

- in 1D, `n / size` cells, `n` being the number of cells of the domain at the start level;
- in 2D and 3D, `n / size` intervals of the domain at the start level, in the order of the traversal; for a box, an interval is a whole row along x, so a rank gets a block of rows (2D) or of rows of planes (3D).

The last rank also takes the remainder of the division.
In the running example, the domain has 64 rows at level 6 and each rank gets 16 of them: rank `r` holds the rows `16 r` to `16 r + 15`.

The constructors from a cell array or a cell list (`Mesh_base(ca, config)`) take the cells each rank gives as its own: the partition is that of the caller.
The domain is then the union of the subdomains of all the ranks, gathered with one `all_gather`.
A mesh built from a `DomainBuilder` throws `std::runtime_error` in an MPI build.

### Afterwards

The adaptation never moves a cell from one rank to another: a cell is refined or coarsened on the rank that holds it.
The partition changes only through load balancing, which computes a destination rank for each cell and migrates the cells and the fields (see the {doc}`load balancing reference <load_balancing>`).
With `--load-balancing-at N`, the adaptation built by `make_MRAdapt` rebalances every `N` calls with the Hilbert curve (`load_balancing::SFC<load_balancing::Hilbert>`).

### Subdomain and boxes

The **subdomain** of a rank is the region its cells cover, held as a cell array at every level from 0 to the max level (`Mesh_base::subdomain(level)`).
`construct_subdomain` projects every cell of the rank onto the max level, then builds the other levels by set projection (`.on(level)`), which rounds outwards.
So the subdomains of two ranks do not overlap at the max level, but can overlap at a coarser level: in the running example, the four subdomains share the single cell of level 0.

The **box** of a subdomain at a level is the smallest box of cells of that level that contains it, `[lo, hi)` in each direction (`LevelBoundingBox`, computed by `level_bounding_boxes`).
A rank holds the boxes of its subdomain (`Mesh_base::subdomain_boxes()`, filled when there are several ranks) and the boxes of each neighbour (`MPI_Subdomain::boxes`), recomputed each time it receives the subdomain of that neighbour.
In the running example:

| Rank | Level 4 | Level 5 | Level 6 |
| --- | --- | --- | --- |
| 0 | `[0, 16) x [0, 4)` | `[0, 32) x [0, 8)` | `[0, 64) x [0, 16)` |
| 1 | `[0, 16) x [4, 8)` | `[0, 32) x [8, 16)` | `[0, 64) x [16, 32)` |
| 2 | `[0, 16) x [8, 12)` | `[0, 32) x [16, 24)` | `[0, 64) x [32, 48)` |
| 3 | `[0, 16) x [12, 16)` | `[0, 32) x [24, 32)` | `[0, 64) x [48, 64)` |

The boxes ignore periodicity: a periodic direction turns the restricted exchanges off ({ref}`reference-mpi-scope`).

After a rebalance with the Hilbert curve, the subdomains are pieces of the curve, not stripes, and their boxes overlap.
On the running example rebalanced on four ranks, every pair of ranks is near at every level, and the cut to the margin still removes part of the cells: rank 0 holds 249 of the 297 cells of rank 2.

(reference-mpi-holdings)=

## What a rank holds

### Its own mesh

A rank holds a whole mesh object built on its own cells:

- the cell collections of each mesh id (`cells`, `cells_and_ghosts`, `proj_cells`, `union_cells`, `reference` for a multiresolution mesh), where the ghosts include the cells of the neighbours its stencils and its prediction read;
- the union (`Mesh_base::get_union()`), built from its own cells only;
- its subdomain and its boxes;
- the domain, the same on every rank;
- its neighbourhood, `Mesh_base::mpi_neighbourhood()`;
- the plan of the exchanges of ghost values and tags, `Mesh_base::exchange_plan()` ({ref}`reference-mpi-plan`).

The ghosts of a rank are built by `update_sub_mesh` from its own cells and from the cells of its neighbours: the cells of a neighbour within `max_stencil_radius()` of the subdomain become scheme ghosts, and their projections become prediction ghosts.
`complete_reference_from_neighbours` then adds to the reference mesh the cells that only a neighbour holds and that the ghosts outside the domain read (`outer_ghost_sources`), so that the boundary ghosts are computed from the same children as on one process.
It first adds the out-of-domain ghosts that a neighbour holds and whose computing rank is this one (`for_each_owned_outer_ghosts`): the adaptation reads them from level `min_level() - 1` on, and a rank whose cells near the boundary are much finer would otherwise hold none of them, so nobody would fill them.

### The domain

The domain at every level, its corners and its faces form one immutable `Domain` (`include/samurai/domain.hpp`), held by `Mesh_base` through a `std::shared_ptr<const Domain>`.
It is built once, when the domain is final (after the `all_gather` of the constructor from a cell array), and every mesh built from that mesh shares it: the adapted meshes, the mesh built by load balancing, and the copies of the neighbour meshes.
It is never sent: a received neighbour mesh gets the pointer of the receiving mesh.
To change the domain (`set_origin_point`, `set_scaling_factor`, `box_like`), a mesh copies it, changes the copy, and holds the copy alone.

### Its neighbours

Each neighbour is an `MPI_Subdomain<Mesh>`: its rank, a copy of its mesh (`mesh`), and the boxes of its subdomain (`boxes`).
The copy holds the subdomain of the neighbour whole, and its cells whole or near this rank only, as `Mesh_base::neighbour_meshes_extent()` tells:

| `NeighbourMeshExtent` | What the copy holds | When |
| --- | --- | --- |
| `halo` | for each mesh id and each level, the cells of the neighbour within the margin of this rank's box at that level, at the levels where the pair shares cells; no union | after the construction of a mesh whose scope is restricted |
| `full` | every cell of every mesh id, the union and the configuration | after `update_mesh_neighbour()`, and always when the scope is full |

```{diagram}
:svg: figures/mpi_subdomains_rank_view.svg

What rank 3 holds in the running example, after the construction of the mesh. The margin is 16 cells of each level: at level 6 it reaches the rows of rank 2 only, at level 5 those of rank 1 too, and at level 4 it covers the whole square. So rank 3 holds every cell of rank 2, the cells of levels 4 and 5 of rank 1 near it, and the cells of level 4 of rank 0.
```

In the running example, the halo is the whole mesh for adjacent stripes and a part of it for the others:

| Holder | Of rank 0 | Of rank 1 | Of rank 2 | Of rank 3 |
| --- | --- | --- | --- | --- |
| rank 0 | | 514 of 514 | 117 of 361 | 49 of 49 |
| rank 1 | 265 of 265 | | 361 of 361 | 49 of 49 |
| rank 2 | 117 of 265 | 514 of 514 | | 49 of 49 |
| rank 3 | 34 of 265 | 106 of 514 | 361 of 361 | |

The numbers count the cells of the mesh id `cells`.
A reader that needs every cell of the neighbours calls `ensure_full_neighbour_meshes()`, which runs `update_mesh_neighbour()` when the copies are halos; it is collective over the neighbourhoods.
`release_full_neighbour_meshes()` cuts full copies back to the halo the construction leaves, union included, without communication; it does nothing when the scope is full or the copies are already halos.
The load balancer calls both around the strategies that do not declare `supports_neighbour_halos` (see the {doc}`load balancing reference <load_balancing>`).

`update_mesh_neighbour()`, `update_neighbour_subdomain()` and `update_meshid_neighbour(id)` receive copies of the same geometry again: the cells and the subdomains of every rank are those the mesh was built with.
They keep the exchange plan and the entry tables of the mesh that read the copies; a Debug build asserts that the plan the received copies give is the recorded one.
A mesh with other cells is a new mesh: its constructor finds the neighbourhood, receives the copies and records the plan.

(reference-mpi-neighbourhood)=

## Finding the neighbours

Two ranks are neighbours when the ghosts of one can read the cells of the other, even through a third subdomain thinner than the ghost layer.
The reach of the ghosts of a rank is `Mesh_base::ghost_physical_reach()`:

$$
\text{reach} = (2R + 4P + 4)\, h_{l_\text{min}},
$$

$R$ being `max_stencil_radius()`, $P$ the `prediction_stencil_radius` of the configuration (0 when `min_level() == max_level()`), and $h_{l_\text{min}}$ the cell length of the coarsest level of the rank's own cells.
In the running example, $R = 2$ and $P = 1$, so the reach is 12 cells of the coarsest level: 0.75 for ranks 0 to 2, whose coarsest cells are at level 4, and 1.5 for rank 3.
Each reach is larger than the distance between any two stripes, so every rank is a neighbour of every other one.

`find_neighbourhood` runs in three phases:

1. one `all_gather` of a `mpi_neighbor::SubdomainBoundingBox` per rank: the box of its subdomain at the max level, in physical coordinates, its cell length and its reach;
2. a screening on the boxes: rank `j` is a candidate when the boxes, expanded by the larger of the two reaches (one cell at least), overlap; the test counts in cells of the max level, so that both ranks of a pair compute the same integers (`SubdomainBoundingBox::could_be_neighbor`); with a periodic direction, the boxes shifted by the size of the domain are tested too;
3. a check on the cells: each rank sends its subdomain at the max level to its candidates, and keeps the candidates whose subdomain intersects its own, expanded by the same width (or its periodic images).

`update_neighbour_subdomain()` then sends the whole subdomain pyramid to each neighbour, which computes its boxes from it.

### Keeping the neighbourhood

A mesh built from another one, as the adaptation does (`Mesh_base(ca, ref_mesh)`), keeps the neighbourhood of the reference mesh when no rank changed its subdomain at the max level nor its ghost reach: one `all_reduce` of a boolean decides it for every rank.
The neighbours, their boxes and their subdomains are then copied from the reference mesh; their cells are received again while the mesh is finalized.
Otherwise, the neighbourhood is found again.
The reach is part of the test because coarsening can expose a coarser level and enlarge it without moving the subdomain.

In a run of the running example with ten adaptations and a disk moving by 1/128 at each one after the third, 9 meshes were built, and 5 of them kept the neighbourhood (the timer `exchange neighbour meshes` counts the others).

(reference-mpi-scope)=

## The scope of the exchanges

`NeighbourhoodScope<dim>` (`mpi/neighbourhood_scope.hpp`) is the one place that decides which neighbours take part in an exchange at a level and what they are sent.
It has two forms:

| | `NeighbourhoodScope::full()` | `NeighbourhoodScope::restricted(own_boxes, margin)` |
| --- | --- | --- |
| `exchanges_with(boxes, level)`: the pair takes part at `level` | always | `are_near(own_boxes, boxes, level, margin)` |
| `shares_cells_with(boxes, level)`: the pair sends cells of `level` when a mesh is sent | always | `are_near(..., 2 * margin)` |
| `cut_for(lca, boxes, level)`: what a neighbour is sent of the cells `lca` | all of them | `clip(lca, boxes[level], margin)` |

`are_near(a, b, level, margin)` is true when, in every direction, the boxes of the two subdomains at `level` are less than `margin` cells of that level apart; it is false when either subdomain has no cell at the level, and symmetric in `a` and `b`.
`clip(lca, box, margin)` keeps the rows within `margin` of the box and cuts each interval to `[lo - margin, hi + margin)`; it keeps the storage index of each interval it cuts.
The test of `shares_cells_with` is wider than the cut: what is kept is what the receiver needs, the wider test only keeps the decision independent of the cells.

### Which scope a mesh uses

`Mesh_base::neighbourhood_scope()` returns:

- the full scope without MPI, or with PETSc (`SAMURAI_WITH_PETSC`);
- the full scope when a direction is periodic, because the boxes do not see the periodic images;
- the restricted scope otherwise, with the margin `neighbourhood_margin()`.

Every rank computes the same answer, since it depends on the build and on the configuration of the mesh only.

### The margin

$$
\text{margin} = \max\big(2R + 4P + 8,\; 2(w + 1)\big)
$$

cells of the level considered, $w$ being `graduation_width()`.
The first term covers the ghost reach ($2R + 4P + 4$) with four cells of room, the second the reach of the graduation of a cell.
In the running example, the margin is $\max(16, 4) = 16$ cells.
`make_graduation` throws `std::invalid_argument` when it receives a restricted scope with a margin below $2(w + 1)$.

### On the running example

```{diagram}
:svg: figures/mpi_subdomains_scope.svg

The six pairs of the running example and the cells of the mesh id `cells` each rank sends the other when a mesh is built. Above, the full scope; below, the restricted scope. The pairs 0 and 2, 1 and 3 do not exchange at level 6, and the pair 0 and 3 neither at level 5 nor at level 6.
```

At level 6, the boxes of ranks 0 and 2 are 16 rows apart (`[0, 16)` and `[32, 48)`), which is not less than the margin: they exchange nothing at level 6.
At level 5, the same boxes are 8 rows apart, and they exchange.
Rank 0 sends rank 2 117 of its 265 cells and rank 3 the 34 cells of level 4 only.

(reference-mpi-time-step)=

## One time step

```{diagram}
:svg: figures/mpi_subdomains_time_step.svg

The exchanges along one time step of a program that adapts the mesh, rebalances it every `N` adaptations and evaluates a scheme. Each box is tagged with the ranks it talks to: all of them (collective), every neighbour, or the neighbours near it at the level being exchanged (restricted scope).
```

Every function below is collective, over the world or over the neighbourhoods: every rank must call it, in the same order.

### Mesh construction

A mesh is built by the constructors, by each iteration of the adaptation that changes the cells, and by load balancing when a cell moves.
`Mesh_base` does, in this order:

1. `construct_subdomain`: the subdomain pyramid and its boxes, without message.
2. `exchange_neighbour_meshes`: with a reference mesh, one `all_reduce` to keep its neighbourhood; otherwise `find_neighbourhood` and `update_neighbour_subdomain` ({ref}`reference-mpi-neighbourhood`).
3. `finalize_mesh`, which drops the entry tables and the plan of the cells it replaces, then sends each neighbour:
   1. the cells of the mesh id `cells`, before the ghosts are built;
   2. the cells of `cells_and_ghosts`, while the prediction ghosts are built (when `min_level() != max_level()`);
   3. the cells of `reference`, to complete the reference with the cells that the out-of-domain ghosts read;
   4. the mesh ids not sent yet and the reference again, now complete, with the configuration (`exchange_missing_neighbour_cells`).

   With the restricted scope, each message holds a bit mask of the mesh ids, then for each one the levels sent with their cells, cut by `cut_for` (`exchange_neighbour_cells`); the domain, the subdomain and the union are not sent.
   With the full scope, the last message is `update_mesh_neighbour()`, which sends the whole mesh.
4. `record_exchange_plan`: the plan of the ghost and tag exchanges, then the check that the ranks agree on it ({ref}`reference-mpi-plan`).

### Ghost update

`update_ghost_mr(fields...)` fills the ghosts of every field, level by level, with one message per neighbour of the plan at that level, which carries the values of all the fields:

1. from the max level down to level 0: exchange of the ghosts of the interface and of the out-of-domain ghosts, periodic ghosts, ghosts outside the domain (`update_outer_ghosts`), a second exchange that brings to every rank the out-of-domain ghosts computed by their computing rank, the outer corners copied again to the two levels below, periodic ghosts again, then the field projection onto the level below;
2. from level 1 up to the max level: prediction, exchange, periodic ghosts.

The exchanges between subdomains follow the plan of the mesh (`detail::exchange_subdomains_merged`); the periodic exchanges (`update_ghost_periodic`) send to every neighbour, whatever the scope.
Interface cells lie inside the global domain and belong to a neighbouring rank. Out-of-domain ghosts lie outside the global domain and are filled by boundary conditions. All these cells may lie outside the local subdomain; out of domain always refers to the global domain, never to the subdomain. A real cell has a cell owner, the rank that holds it; an out-of-domain ghost has none, but it has a computing rank, the one that evaluates its boundary condition: the rank whose subdomain holds the boundary cell the condition fills it from, layer by layer (`out_of_domain_ghosts_sent_to`, `out_of_domain_ghosts_received_from`).
The computing rank computes it and sends it to the others.

The ghost update of an AMR mesh (`update_ghost`) sends nothing: it has no exchange between subdomains.

### Adaptation

Each iteration of the multiresolution adaptation (`Adapt::harten`):

1. updates the ghosts of the adapted fields (`update_ghost_mr`);
2. computes the details and the tags of its own cells, and exchanges the tags of the interface at each level twice (`update_tag_subdomains`): once overwriting (`erase = true`), once merging with a bitwise or, from the plan, one message per neighbour of the plan at the level;
3. builds the new cells from the tags and grades them with `make_graduation(..., mesh.neighbourhood_scope())`:
   one `all_reduce` of the level range, then, from the max level down, the region required at each level (`F[l]`) is sent to each neighbour of the scope at that level, cut by `cut_for` (`exchange_level_mpi`, tag `l`); with a stencil radius of 2 or more, the boundary contiguity repeats exchanges and one `all_reduce` per turn until no rank changes `F[l]`;
4. checks whether the cells changed on any rank (one `all_reduce`); if none did, the adaptation stops;
5. builds the new mesh ({ref}`reference-mpi-time-step`, mesh construction), updates the ghosts of the other fields, and transfers the fields onto the new mesh; the transfer reads the ghosts already filled and sends nothing.

The graduation decides from the boxes of the mesh being adapted, and sends cells of the new one: the adaptation does not move a cell between ranks, so the boxes of the old mesh bound the new cells.

### Load balancing

Every `N` adaptations with `--load-balancing-at N`, or when the program calls a `LoadBalancer`, the strategy computes the destination of each cell, one `all_to_all` sends the counts, and the cells and the field values travel point to point to any rank.
When a cell moved, a new mesh is built from the kept and received cells; its subdomain changed, so it finds its neighbourhood again.
When no cell moved anywhere, the mesh and the fields are left as they are.
The {doc}`load balancing reference <load_balancing>` describes the steps.

### Schemes

A scheme updates the ghosts it reads (`update_ghost_if_needed`), then evaluates its own cells without any message.
The interfaces between a cell of the rank and a ghost that holds the value of a neighbour cell are evaluated by both ranks, each for its own cell.

With MPI, a level jump can face a neighbour subdomain whose cells are finer than any cell of the rank: `flux_levels` and the legacy traversal look for jumps up to `max_level + 1` of the rank's own cells, bounded by the max level of the mesh.
A run of fine interfaces cut by the boundary of a subdomain can start on the second child of its coarse cell: it is the only place where the flux tables use the receiving mode `coarse_odd` (see the {ref}`level jumps of the flux-based schemes <reference-flux-based-level-jumps>`).
The running example has none on four stripes; rebalanced with the Hilbert curve on three ranks, it has two such rows.

### Output and global values

`samurai::save` is collective and writes all the ranks into one file.
Global values, such as a sum over the cells, need a reduction written by the user (see the {doc}`MPI how-to guide <../howto/mpi>`).

(reference-mpi-plan)=

## The exchange plan

The ghost and tag exchanges between subdomains read a plan recorded once per mesh, `NeighbourExchangePlan` (`mpi/exchange_plan.hpp`).
For each level and each neighbour that has cells to send or to receive at that level, an `Exchange` holds four ranges of runs of storage indices (`StorageRun`: first index and length):

| Range | Cells |
| --- | --- |
| `received_interface` | the cells of the reference of this rank that lie in the subdomain of the neighbour and in its reference |
| `received_out_of_domain_ghosts` | the out-of-domain ghosts of this rank whose computing rank is the neighbour (`out_of_domain_ghosts_received_from`) |
| `sent_interface` | the cells of the reference of the neighbour that lie in the subdomain of this rank and in its reference |
| `sent_out_of_domain_ghosts` | the out-of-domain ghosts of the neighbour whose computing rank is this rank (`out_of_domain_ghosts_sent_to`) |

The sent cells are in the order the neighbour receives them, because both ranks traverse the same set expressions from their two sides.
A ghost update exchanges `interface_and_out_of_domain_ghosts`, a tag exchange `interface` only.
`make_exchange_plan` skips the pairs that do not exchange at the level (`exchanges_with`): it reads the copies of the neighbours within the margin only, so a full copy and a halo give the same plan.

On the running example, the plan of rank 1 is, in cells (interface + out-of-domain ghosts):

| Level | With rank 0, received | sent | With rank 2, received | sent |
| --- | --- | --- | --- | --- |
| 1 | 2 | 2 | | |
| 2 | 4 + 1 | 4 + 1 | 2 + 1 | 4 + 1 |
| 3 | 8 + 2 | 8 + 2 | 15 + 7 | 8 + 2 |
| 4 | 31 + 8 | 24 + 5 | 28 + 8 | 22 + 5 |
| 5 | 49 + 4 | 52 + 4 | 52 + 4 | 52 + 4 |
| 6 | 64 | 72 | 80 | 80 |

Rank 1 also sends 2 cells of level 1 to rank 3, and has no other entry with rank 3: the pair is near at levels 0 to 5, but their references share no other cell.

### Recording and checking

`finalize_mesh` records the plan with `record_exchange_plan`, at a point every rank reaches, from the copies of the neighbours, which are final.
Each rank then sends each neighbour it exchanges with at one level at least the number of cells it will send it at every level, in the interface and in the out-of-domain ghosts, and compares with what it expects to receive (`detail::check_exchange_plan`).
On a disagreement, the rank prints `samurai: rank <r> expects <n> cells in the interface at level <l> from rank <k>, which sends <m>: the ranks do not hold the same cells of each other` (or `in the out-of-domain ghosts`) and calls `abort`.
With the restricted scope, the message adds that the margin does not cover the mesh.

The plan is copied and swapped with the mesh, and kept by the neighbour updates that receive copies of the same geometry.
It does not depend on the entry tables: `SAMURAI_ENTRY_TABLES=0` does not change it.

### Messages

One exchange of a level posts one `MPI_Irecv` per neighbour with cells to receive, then one `MPI_Isend` per neighbour with cells to send, then waits for all of them (`detail::exchange_on_plan`).
Both sizes are known on both sides from the plan, so no size is sent.
A value type that Boost.MPI maps to an MPI datatype goes as that type (`MPI_DOUBLE` for `double`); any other trivially copyable value type goes as bytes.
The buffers are kept from one level to the next during a ghost update.
The messages use a range of tags above every other convention of samurai (`detail::plan_tag`): base + 4 × level + kind of message.

(reference-mpi-determinism)=

## Determinism and partition independence

On any number of ranks, the mesh has the same cells as on one process, and the fields the same values up to round-off.
What makes this hold:

- **The graduation sees the union of the ranks.** At each level, it adds to the finer region of the rank that of its neighbours, and the boundary contiguity is computed from the cells of the rank and of its neighbours together, so its result does not depend on how the partition splits them.
- **Out-of-domain ghosts have one computing rank.** Each out-of-domain ghost is computed by the rank that holds the boundary cell facing it, layer by layer, then sent to the ranks that hold it as a ghost.
- **The reference holds the children a single process would read.** `complete_reference_from_neighbours` adds the children that only a neighbour holds.
- **The adaptation does not move cells.** The partition changes only through load balancing, and the cells it moves keep their values.
- **The order of the messages is fixed.** Each exchange receives from the neighbours in the order of the neighbourhood, which is sorted by rank.

`python/compare.py` checks a run against a run on one process; the CI runs it on the demos on 1, 2, 3, 4 and 9 ranks, and `tests/test_load_balancing.py` on every load balancing strategy.

The limits:

- **Reductions.** A global sum written by the user adds in another order on each partition, and can differ in the last digits.
- **The partition depends on the run.** The cells a rank holds depend on the number of ranks and on load balancing.

(reference-mpi-costs)=

## Costs and trade-offs

- **The neighbourhood is global once per new subdomain.** `find_neighbourhood` gathers one box per rank on every rank (`all_gather`), so its cost and memory grow with the number of ranks. A mesh that keeps the neighbourhood pays one `all_reduce` instead.
- **A coarse rank sees far.** The reach of the ghosts is counted in cells of the coarsest level of the rank: one coarse cell is enough to make every rank a neighbour, as in the running example. The restricted scope keeps the cost of such neighbours to their halo and to the levels where they are near.
- **What the restricted scope saves.** At 8 ranks, [#841](https://github.com/hpc-maths/samurai/pull/841) measured the total time of the double Mach reflection of samurai-euler (levels 3 to 8) at 15.5 s with the restricted scope, against 30.0 s with whole meshes sent to every neighbour; `finite-volume-advection-2d` (max level 10) at 0.94 s against 1.94 s.
- **The plan is recorded with each mesh.** `record_exchange_plan` traverses the interfaces with each near neighbour at each level and sends one small message per near neighbour; it is paid once per mesh built, also when no ghost update follows.
- **Load balancing reaches every rank.** The `all_to_all` of the migration counts and the destinations of the strategies are not restricted to the neighbourhood.
- **Full copies cost memory.** A strategy that reads the whole meshes of the neighbours (`Metis`, `Scotch`, `Diffusion`) receives them before partitioning; they are cut back to the halo when no cell moved.

(reference-mpi-headers)=

## Appendix: headers

| Header | Role | Main entities |
| --- | --- | --- |
| `mesh.hpp` | the mesh: partition, subdomain, boxes, neighbourhood, the exchanges of the cells, the plan | `Mesh_base::partition_mesh`, `construct_subdomain`, `subdomain_boxes`, `neighbourhood_margin`, `neighbourhood_scope`, `find_neighbourhood`, `exchange_neighbour_meshes`, `finalize_mesh`, `exchange_neighbour_cells`, `update_mesh_neighbour`, `update_neighbour_subdomain`, `update_meshid_neighbour`, `ensure_full_neighbour_meshes`, `release_full_neighbour_meshes`, `exchange_plan`, `MPI_Subdomain`, `NeighbourMeshExtent` |
| `domain.hpp` | the domain shared by the meshes | `Domain` |
| `mpi/subdomain_bbox.hpp` | the box of a subdomain in physical coordinates, for the screening of `find_neighbourhood` | `mpi_neighbor::SubdomainBoundingBox`, `mpi_neighbor::compute_subdomain_bbox` |
| `mpi/level_bounding_boxes.hpp` | the boxes of a subdomain at each level, in cells | `LevelBoundingBox`, `LevelBoundingBoxes`, `level_bounding_boxes`, `are_near`, `clip` |
| `mpi/neighbourhood_scope.hpp` | which neighbours exchange at a level and what they are sent | `NeighbourhoodScope` |
| `mpi/outer_ghost_owner.hpp` | the computing rank of the out-of-domain ghosts, read by the plan and by the completion of the reference | `for_each_owned_outer_ghosts` |
| `mpi/exchange_plan.hpp` | the plan of the ghost and tag exchanges, the out-of-domain ghosts, the messages | `NeighbourExchangePlan`, `StorageRun`, `RunRange`, `ExchangedCells`, `out_of_domain_ghosts_sent_to`, `out_of_domain_ghosts_received_from`, `make_exchange_plan`, `detail::exchange_on_plan`, `detail::check_exchange_plan`, `detail::plan_tag` |
| `mpi/serialization_traits.hpp` | the cell containers sent as plain values by Boost.Serialization | traits of `Interval`, `LevelCellArray`, `CellArray` |
| `mr/mesh.hpp` | the ghosts of a multiresolution mesh, from its cells and those of its neighbours | `MRMesh::update_sub_mesh_impl` |
| `algorithm/update_ghost_mr.hpp` | the ghost update | `update_ghost_mr`, `detail::update_ghost_mr_aggregated`, `detail::exchange_subdomains_merged` |
| `algorithm/update_subdomain.hpp` | the tag exchange | `update_tag_subdomains` |
| `algorithm/update_periodic.hpp` | the periodic ghosts and tags, with every neighbour | `update_ghost_periodic`, `update_tag_periodic` |
| `algorithm/graduation.hpp` | the graduation | `make_graduation`, `exchange_level_mpi` |
| `mr/adapt.hpp` | the adaptation and its load balancing | `Adapt`, `make_MRAdapt` |
| `load_balancing/` | the strategies and the migration | see the {doc}`load balancing reference <load_balancing>` |

`mpi/serialization_traits.hpp` changes the format of the messages: every rank of a program must be built from the same headers.

(reference-mpi-settings)=

## Appendix: settings

| Setting | Effect |
| --- | --- |
| `SAMURAI_WITH_MPI` (CMake `WITH_MPI`, `SAMURAI_WITH_MPI`) | compiles the MPI layer |
| `SAMURAI_WITH_PETSC` | full scope: the neighbours exchange whole meshes and take part at every level |
| `mesh_config::periodic(...)` | a periodic direction gives the full scope |
| `mesh_config::max_stencil_radius(r)`, `--max-stencil-radius` | enters the ghost reach and the margin |
| `mesh_config::graduation_width(w)`, `--graduation-width` | enters the margin |
| `mesh_config::start_level(l)`, `--start-level` | the level of the first split |
| `--load-balancing-at N` | rebalance every `N` adaptations of `make_MRAdapt` with the Hilbert curve |
| `--dont-redirect-output` | keeps the standard output of the ranks other than 0 |
| `--timers` | reports `exchange neighbour meshes`, `update_mesh_neighbour`, `update_meshid_neighbour`, `complete_reference_from_neighbours`, `record_exchange_plan`, `make_graduation`, `ghost update` |

(reference-mpi-tests)=

## Appendix: tests

| File | What it checks |
| --- | --- |
| `tests/test_level_bounding_boxes.cpp` | the boxes, `are_near` and `clip` |
| `tests/mpi/test_neighbourhood_exchanges.cpp` | the boxes of the neighbours; the scope and its margin; the neighbourhood kept or found again; the halo; the graduation restricted and not restricted; the plan, independent of the extent of the copies, and its check; ghost and tag exchanges for several value types, with and without entry tables; adaptation with `--load-balancing-at 2` against a run without it; full meshes for the strategies that need them |
| `tests/mpi/test_ghost_update_parallel.cpp` | the ghost values in 2D and 3D, stencil radius 1 to 3, periodic or not, on decompositions where the ghosts of a rank reach through a neighbour |
| `tests/mpi/test_outer_ghosts.cpp` | the out-of-domain ghosts exchanged across a slit or a diagonal gap of the domain hold no cell of the domain |
| `tests/mpi/test_mr_outer_ghosts.cpp` | the details of the adaptation read no unfilled out-of-domain ghost, from level `min_level() - 1` on |
| `tests/mpi/test_lb_ghosts.cpp` | the ghost values of an affine field after load balancing, on subdomains that touch by a corner |
| `tests/mpi/test_entry_tables_neighbours.cpp` | the tables of the copies of the neighbours, dropped when they are received again |
| `tests/test_load_balancing.py` | every strategy against a run on one process, with `python/compare.py` |

(reference-mpi-limits)=

## Appendix: known limits

- **Multiresolution meshes only.** The ghost update of an AMR mesh (`update_ghost`) has no exchange between subdomains ({ref}`reference-mpi-time-step`).
- **No `DomainBuilder`.** A mesh built from a `DomainBuilder` throws in an MPI build ({ref}`reference-mpi-partition`).
- **Full scope with periodicity or PETSc.** The boxes ignore periodic images, and the PETSc assembly reads whole neighbour meshes ({ref}`reference-mpi-scope`).
- **Uneven first split.** The last rank takes the remainder of the division of the rows ({ref}`reference-mpi-partition`).
- **Global neighbour search.** `find_neighbourhood` gathers a box per rank on every rank ({ref}`reference-mpi-costs`).
- **Same build on every rank.** The format of the messages depends on the headers ({ref}`reference-mpi-headers`).
- **Same geometry for the neighbour updates.** `update_mesh_neighbour()` and its siblings must receive the cells the mesh was built with; other cells need a new mesh ({ref}`reference-mpi-holdings`).
