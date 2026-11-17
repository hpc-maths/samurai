# samurai

samurai represents adaptive cartesian meshes as sets of integer intervals, one set per resolution
level, and builds mesh adaptation and discretisation on top of a set algebra over those intervals.
This file is the project's glossary: it fixes the meaning of the words, not the implementation.

## Grid representation

**Level**:
An index of resolution. A cell at level `l` has edge length `scaling_factor / 2^l`, and a cell at
level `l` is exactly contained in a cell at level `l-1`.
_Avoid_: resolution, depth, refinement level, layer

**Interval**:
A half-open run `[start, end)` of integer coordinates along the x-direction at one level, carrying
the offset at which its values live in storage.
_Avoid_: range, span, segment, extent

**Cell**:
The hypercube identified by a level and integer coordinates. It is never stored individually: cells
exist as members of intervals.
_Avoid_: element, voxel, box, zone

**Box**:
A hyperrectangle in real coordinates, used to describe geometry before it is discretised.
_Avoid_: bounding box, rectangle, extent

**Domain**:
The region the computation covers, expressed in cells. It need not be a single box: it may be built
from several boxes and holes.
_Avoid_: global mesh, geometry, computational box

**Mesh**:
The full description of a discretisation: a domain, a level range, and one cell collection per mesh
id. Fields live on a mesh.
_Avoid_: grid, tree

**Mesh id**:
The name of one cell collection inside a mesh, from real cells up to all cells. Every mesh defines a
`reference` id: the collection that indexes storage, and therefore the one a field is sized on.
_Avoid_: mesh type, mesh kind

**Level cell array**:
The cells of a single level, as a sorted, immutable set of intervals. The unit of the set algebra.
_Avoid_: level set, level grid

**Cell array**:
One level cell array per level: a whole multi-level cell collection.
_Avoid_: mesh, hierarchy

**Cell list**:
The mutable, build-time counterpart of a cell array: intervals can be inserted in any order, then
frozen into a cell array.
_Avoid_: builder, mesh list

## Cell roles

**Real cell**:
A cell of the `cells` collection: it carries the solution and is where the scheme is evaluated.
_Avoid_: leaf, active cell, computational cell, fluid cell

**Ghost**:
A cell that carries a value but no equation: it exists only to feed an operator that reads outside
its own real cells. Always qualify which kind (see below).
_Avoid_: halo cell, guard cell, phantom cell

**Scheme ghost**:
A ghost created by expanding the real cells by the scheme's stencil radius, at the same level.

**Projection ghost**:
A coarse ghost written by field projection, so that a coarse level has values wherever a finer level
exists.

**Prediction ghost**:
A fine ghost written by interpolating from the level above, so that a fine level has values wherever
the scheme reaches beyond the real cells.

**Union**:
The coarse-level footprint of everything finer: level by level, the cells that cover the cells of
all finer levels. It is not one of the mesh's cell collections but a structure of its own, because
it describes where the mesh is refined rather than which cells carry values.
_Avoid_: union cells, parent cells, covering cells

**Corner**:
The inner cells sitting at a corner or edge of the domain, i.e. reachable only through a diagonal
direction. They need their own treatment because no axis direction reaches them.
_Avoid_: diagonal ghost

## Set algebra

**Set expression**:
A lazily evaluated description of a cell set built from other sets - the result of `intersection`,
`difference`, `union_`, `translate`, `expand`, `contract`. It holds no cells of its own; cells are
produced only when it is traversed.
_Avoid_: subset, set operator, view

**Set projection**:
Bringing a set expression to a common level so that its integer coordinates are comparable
(`.on(level)`). Projecting to a coarser level rounds outwards. Never say "projection" alone: the word
also names a field operation (see **Field projection**).
_Avoid_: projection (unqualified), restriction, coarsening, rescaling

**Traversal**:
Walking a set expression and yielding its intervals in order. This is the only way a set expression
produces cells.
_Avoid_: iteration, evaluation, materialisation

## Adaptation

**Adaptation**:
Deciding, at the end of a time step, which cells to refine and which to coarsen, and rebuilding the
mesh accordingly. Fields are transferred onto the new mesh.
_Avoid_: remeshing, regridding, refinement

**Multiresolution**:
The adaptation strategy driven by details: a cell is coarsened where its detail is below the
threshold. Abbreviated MR.
_Avoid_: MRA, wavelet adaptation

**AMR**:
The adaptation strategy driven by a user criterion evaluated on the field itself (e.g. a gradient),
without details. It names a specific mesh type in samurai, not the library as a whole.
_Avoid_: using AMR as a synonym for adaptation in general

**Detail**:
The discrepancy between a cell's value and the value predicted for it from the level above. Small
details mean the coarse representation is sufficient.
_Avoid_: wavelet coefficient, error, residual

**Epsilon**:
The threshold a detail is compared against to decide coarsening.
_Avoid_: eps, tolerance, threshold

**Regularity**:
The assumed smoothness exponent of the solution, which sets how the threshold varies across levels.
_Avoid_: smoothness, order

**Tag**:
The per-cell decision produced by adaptation: keep, coarsen, refine, or enlarge.
_Avoid_: flag, marker, cell flag

**Graduation**:
The constraint that two neighbouring cells differ by at most one level, enforced over a given width
of cells. It is what makes stencils and prediction well defined everywhere.
_Avoid_: balancing, 2:1 constraint, smoothing

**Prediction**:
Interpolating a coarse cell's value onto its children, at a chosen order. The operator that defines
details and fills prediction ghosts.
_Avoid_: interpolation, refinement operator, upscaling

**Field projection**:
Averaging the children of a cell into that cell, so that a coarse level holds the mean of what the
finer levels resolve. The counterpart of prediction. Never say "projection" alone: the word also
names a set operation (see **Set projection**).
_Avoid_: projection (unqualified), restriction, averaging, coarsening

**Portion**:
The value prediction assigns to one specific descendant of a cell, possibly several levels down.
_Avoid_: child value, sub-cell value

**Reconstruction**:
Rebuilding a field on a uniform mesh at the finest level, by predicting every coarse cell down. Used
for output and post-processing, not inside the time loop.
_Avoid_: refinement, resampling, interpolation

**Transfer**:
Moving a field from one adapted mesh to another, predicting where the new mesh is finer. What makes
adaptation possible without losing the solution.
_Avoid_: remapping, interpolation, copy

## Discretisation

**Field**:
The values attached to the cells of one mesh, with a fixed number of components per cell.
_Avoid_: variable, array, solution, unknown

**Component**:
One scalar carried by a field at each cell.
_Avoid_: size, dof, variable

**Stencil**:
The fixed set of cell offsets an operator reads around the cell it writes.
_Avoid_: neighbourhood, footprint

**Stencil radius**:
How far a stencil reaches from its centre, in cells, the centre excluded. Stencils are always
measured by radius, never by width: a width is ambiguous about whether the centre counts.
_Avoid_: stencil width, neighbourhood width, halo width

**Max stencil radius**:
The largest stencil radius any scheme will use on a given mesh. A property of the mesh, not of a
stencil: it is what the mesh must provision ghosts for.
_Avoid_: max stencil width, ghost width

**Prediction stencil radius**:
The radius `s` of the prediction operator's stencil. Distinct from the prediction order, which is
`2s+1`: a radius of 1 gives a third-order prediction.
_Avoid_: prediction order, prediction width

**Ghost width**:
The thickness of the ghost layer a mesh actually builds, wide enough for both the schemes and
prediction. The one place "width" is right rather than "radius", because the layer is one-sided.
_Avoid_: overlap, halo size, stencil radius

**Discrete operator**:
The discretisation of a differential operator - gradient, divergence, diffusion, convection - that a
user composes to build a problem. Never say "operator" alone: the word also names a traversal kernel
(see **Subset operator**).
_Avoid_: operator (unqualified), scheme, stencil operator

**Subset operator**:
A kernel applied to every interval yielded by a set expression (`apply_op`). It is the mechanism
schemes, projection, prediction and ghost updates are all written in. Never say "operator" alone:
the word also names a discretisation (see **Discrete operator**).
_Avoid_: operator (unqualified), functor, visitor

**Scheme**:
A discrete operator packaged so samurai can assemble and apply it on a whole mesh, defined either
per cell (cell-based) or through the fluxes between neighbouring cells (flux-based).
_Avoid_: operator (unqualified), discretisation, kernel

**Flux**:
The quantity exchanged across the interface between two cells, from which a flux-based scheme is
built.
_Avoid_: face value, interface term

## Point representation

Everything above reads integer coordinates as cells. The finite-difference path reads them as
points instead; the words below name what changes. Same-level set operations mean the same thing
in both readings, only level changes and inter-level transfers differ. See ADR 0002.

**Centring**:
How a mesh reads its integer coordinates: cell-centred (the coordinate names a cell and its value
is a cell average) or point-centred (the coordinate names a point and its value is a point value).
_Avoid_: staggering, layout, location

**Point**:
The position `k * scaling_factor / 2^l` identified by a level and integer coordinates in a
point-centred mesh. Points are nested: point `k` at level `l` is point `2k` at level `l+1`, so one
physical point appears on every finer level. A point is odd at level `l` when at least one of its
coordinates is odd: it does not exist on level `l-1`.
_Avoid_: node, vertex, grid point, sample

**Real point**:
The point-centred counterpart of a real cell: a point that carries the solution and where the scheme
is evaluated. Each physical point is real on one level only, the finest one that holds it.
_Avoid_: leaf, active point, node

**Point set projection**:
Bringing a set of points to another level (`point_projection(set, level)`). Towards a coarser level
it keeps the points that coincide with a coarse point; towards a finer level it keeps the fine
points whose coarse interpolation corners all belong to the set. It is not the set projection of
`.on(level)`, which rounds cells outwards, and the two must not be mixed in one set expression.
_Avoid_: projection (unqualified), restriction, sampling, decimation

**Field injection**:
Copying the value of a point onto its coincident coarse point. The point-centred counterpart of
field projection: no average is taken, since a coarse point and its fine counterpart are the same
point.
_Avoid_: projection (unqualified), restriction, subsampling

**Interpolatory prediction**:
The point-centred prediction: a fine point that coincides with a coarse point takes its value, an odd
fine point takes the value of the interpolating polynomial through the neighbouring coarse points.
Only odd points therefore carry a detail.
_Avoid_: point prediction, Deslauriers-Dubuc (unqualified), upsampling

## Parallel

**Subdomain**:
The part of the domain owned by one MPI rank. The domain is global and identical on every rank; the
subdomain is not.
_Avoid_: partition, local domain, block

**Neighbourhood**:
The set of ranks whose subdomains are close enough that they must exchange ghost values.
_Avoid_: neighbours list, halo exchange partners

**Load balancing**:
Redistributing cells between subdomains after adaptation so that ranks hold comparable work.
_Avoid_: repartitioning, rebalancing
