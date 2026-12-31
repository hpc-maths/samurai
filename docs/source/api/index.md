# API reference

The API reference lists the C++ classes, structs and functions of {{ project }}, generated from the comments in the headers.
Each page covers one header or one group of headers and links the guide that shows them in use.
To learn the library, follow the {doc}`tutorials <../tutorial/index>`; to carry out a precise task, see the {doc}`how-to guides <../howto/index>`.
For the behavior of a feature as a whole, see the {doc}`reference <../reference/index>`.

## Geometry and cells

- {doc}`box`: `samurai::Box`, the hyperrectangle a mesh is built on.
- {doc}`geometry`: `samurai::Geometry`, the shape of a body, and `samurai::Surface`, the surface read from a file.
- {doc}`interval`: `samurai::Interval`, the run of cells from which meshes are built.
- {doc}`cell`: `samurai::Cell`, a cell of the mesh with its level, coordinates and storage index.

```{toctree}
:caption: Geometry and cells
:hidden:

box
geometry
interval
cell
```

## Meshes and fields

- {doc}`mesh`: the uniform, multiresolution and AMR meshes, their configuration, and the cell arrays and cell lists they are made of.
- {doc}`field`: `samurai::ScalarField`, `samurai::VectorField` and the functions that create them.

```{toctree}
:caption: Meshes and fields
:hidden:

mesh
field
```

## Sets and loops

- {doc}`subset`: `samurai::SetBase` and the functions that build set expressions.
- {doc}`dynamic_subset`: `samurai::DynamicSet` and the `samurai::dyn` functions that build set expressions at runtime.
- {doc}`algorithm`: the loops over the levels, intervals and cells of a mesh, and the functions that find a cell.

```{toctree}
:caption: Sets and loops
:hidden:

subset
dynamic_subset
algorithm
```

## Adaptation and output

- {doc}`mr`: `samurai::make_MRAdapt`, `samurai::mra_config` and the multiresolution adaptation they run.
- {doc}`io`: `samurai::save`, `samurai::dump` and `samurai::load`, with the HDF5 options and the metadata callbacks.
- {doc}`timers`: `samurai::ScopedTimer` and the `samurai::Timers` registry behind the `--timers` report.

```{toctree}
:caption: Adaptation and output
:hidden:

mr
io
timers
```

## Numerical schemes

- {doc}`schemes`: the finite volume discrete operators, the configuration of user-defined schemes and the functions that combine them.
- {doc}`bc`: the boundary condition types and `samurai::make_bc`.
- {doc}`petsc`: `samurai::petsc::solve`, `samurai::petsc::make_solver` and the linear, non-linear and block solvers.
- {doc}`lbm`: `samurai::LBMScheme`, the velocity schemes it is built from and the lattice Boltzmann wall boundary conditions.

```{toctree}
:caption: Numerical schemes
:hidden:

schemes
bc
petsc
lbm
```

## Parallel computing

- {doc}`load_balancing`: `samurai::load_balancing::LoadBalancer`, its strategies, the weight policies and the imbalance metrics.

```{toctree}
:caption: Parallel computing
:hidden:

load_balancing
```
