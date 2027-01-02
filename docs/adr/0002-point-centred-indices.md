# Point-centred meshes read interval indices as points

To run finite-difference schemes on adaptive meshes, samurai adds a point-centred reading of its
intervals: at level `l`, index `k` names the point `k / 2^l`, and point `k` at level `l` is point
`2k` at level `l+1`. Multiresolution on point values then uses field injection and interpolatory
prediction instead of field projection and the cell-average prediction. Same-level set operations
are reused unchanged; level changes go through a dedicated point set projection, and the
point-centred mesh is a mesh type of its own.

## Considered options

The cheaper option keeps the cell-centred mesh untouched and stores each value at the lower-left
corner of its cell. Since the corner of cell `(l, k)` is also the corner of its first child
`(l+1, 2k)`, the points are nested for free, and the set algebra, graduation and adaptation all
work as they are. Only the field operators would change.

We rejected it because adaptation would still decide per cell: a cell is refined, and its corner
points follow. Multiresolution on point values decides per point - an odd point is kept when its
detail exceeds epsilon - and that only makes sense when the index names the point itself. A
domain of `N` cells also has `N+1` points per direction, so with corners the last row of points
would have to live outside the mesh.

Changing the meaning of `.on(level)` for point sets was rejected too: the cell rule is spread over
the projection traversers, the n-ary operators (which refine coarser operands implicitly) and about
two hundred call sites outside the set algebra. A separate expression type leaves the
cell-centred path bit-identical.

## Consequences

- `point_projection(set, level)` is a new set expression. Coarsening keeps the coincident points;
  refining keeps the fine points whose coarse interpolation corners are all present. It must not be
  combined with `.on(level)`, nor with n-ary operations between sets of different levels, which
  silently refine as cells.
- The point-centred mesh does not reuse the multiresolution mesh: its collections, adaptation,
  graduation and ghost update are written for points. Storage (level cell arrays, fields) and the
  same-level set algebra are shared.
- Boundary points belong to the mesh, so a Dirichlet condition is imposed on mesh points and no ghost
  is needed outside the domain.
- The two paths may be merged later, once the point-centred one shows what is actually common.
