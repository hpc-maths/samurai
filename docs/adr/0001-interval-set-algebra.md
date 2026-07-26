# Intervals and set algebra, not a tree

samurai stores an adaptive mesh as a sorted set of integer intervals per level, and expresses every
mesh operation - adaptation, ghost construction, boundary treatment, inter-level transfer - as an
algebra over those sets rather than as navigation in a quadtree or octree. A subsequent decision
follows from it: the mesh holds no parent/child pointers at all, so "where is my neighbour" is
answered by a set operation, never by a pointer walk.

## Considered options

A quadtree/octree, possibly ordered along a space-filling curve, is the usual data structure for
adaptive cartesian meshes (p4est and others). It inserts and deletes a node in O(1) once you know
where it is, which makes adaptation cheap to express.

The trade-off we made runs the other way. Solving a PDE means, for every cell, reaching its
neighbours through a stencil - far more often than adapting the mesh. In a tree that is a search;
with intervals it is a linear sweep over contiguous, sorted runs, and cells that are neighbours in
space are neighbours in memory. We accepted a more expensive and less local-looking adaptation step
in exchange for the operation that dominates the time loop.

## Consequences

- Adding or removing a single cell is not a cheap local edit: the mesh is rebuilt, and adaptation is
  expressed as set operations producing new interval sets.
- Anything that needs mesh topology must be phrased as a set expression. There is no fallback API
  for walking to a parent or a child, and adding one would erode the reason the design pays off.
- Set-expression traversal is on the critical path of nearly every algorithm, so its cost is the
  library's cost. Optimisation effort belongs there rather than in the individual algorithms.
- The representation is exact only for coordinates of the form `i/2^l`: the mesh cannot follow an
  arbitrary geometry, only a dyadic one.
