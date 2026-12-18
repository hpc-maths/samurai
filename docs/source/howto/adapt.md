# How-to: adapt a mesh with multiresolution

This guide shows you how to make a multiresolution mesh follow your solution: fine cells where the solution varies, coarse cells where it is smooth.
You create the adaptation for a field with `samurai::make_MRAdapt`, set its threshold with `samurai::mra_config`, and call it each time the solution changes.
{ref}`plate-adapt-loop` shows what one call does to the mesh.

```{plate} The adaptation loop
:figure: adapt_loop
:label: plate-adapt-loop

**Fig. 1.** `samurai::mra::make_mesh` puts every cell at the maximum level.

**Fig. 2.** The mesh after one call of `MRadaptation(mra_config)`: the finest cells, hatched in [red]{.sm-red}, sit around the bump, and the cells get coarser away from it.

**Fig. 3.** The call runs a loop of four steps.
*compute details*: a parent (filled) between its two neighbors, its two children under it, and above them their values; the detail of each child is the gap between its value ([red]{.sm-red}) and the value predicted from the parent and its neighbors (dashed), and the two children have opposite details.
*tag*: each cell is tagged to keep, to coarsen (ruled) or to refine (hatched), by comparing its detail with the threshold of its level.
*coarsen or refine*: the tags give a new mesh.
*a*, the coarse cell and the fine cells touch by a corner and are two levels apart, so the mesh is not graded yet.
*graduate*: the graduation refines the coarse cell (hatched), so that cells that touch, by a face or by a corner, differ by at most one level.
The loop stops as soon as a pass leaves the mesh unchanged, and after at most `max_level - min_level` passes.

*Figs. 1 and 2 come from the example below run with `--max-level 5 --mr-eps 1e-2`, so that each cell stays visible: the mesh has levels 3 to 5 instead of 3 to 7.
The adapted mesh was saved by a copy of the example with a `samurai::save` call added after the adaptation.*
```

## Before you start

- You have a multiresolution mesh built with `samurai::mra::make_mesh`, and a field on it. If not, see the [mesh how-to guide](mesh.md) and the [field how-to guide](field.md).
- Include `samurai/mr/adapt.hpp`.
- Call `samurai::initialize` at the start of `main` and `samurai::finalize` at the end, so that the command-line options described below have an effect.

The example below builds a 2D mesh with levels 3 to 7, sets the field `u` to a Gaussian bump centered in the unit square, then adapts the mesh to `u`:

```{literalinclude} snippet/adapt/mr_adapt.cpp
  :language: c++
```

## Fill the field at the finest level

Give the field its values before the first adaptation.
`samurai::mra::make_mesh` puts every cell at the maximum level, and the adaptation needs the solution there to decide which cells it can coarsen.
If the mesh uniform at the maximum level is too large, adapt to the initial condition from a coarse mesh instead, as the next section explains.

Attach the boundary conditions of the field with `samurai::make_bc` before adapting too, as the [boundary conditions how-to guide](bc.md) explains.
Near a non-periodic boundary, the adaptation reads the ghosts outside the domain, and the boundary conditions fill them.

## Adapt to the initial condition from a coarse mesh

The mesh uniform at the maximum level is the largest mesh of the simulation: with a high maximum level, it may not fit in memory.
On a domain periodic in every direction and without hole, the adaptation can skip it: build the mesh at a coarse level and give it the initial condition as a function of a point.
On any other domain, the same call gives the same result but builds the uniform mesh, with its memory.

```{literalinclude} snippet/adapt/mr_adapt_initial_condition.cpp
  :language: c++
  :start-after: // Create a mesh uniform at the min level
  :end-before: std::cout << "After
  :dedent:
```

1. Set `start_level` on the mesh configuration: `samurai::mra::make_mesh` puts every cell at that level instead of the maximum level.
2. Write the initial condition as a callable that takes a point (`x[0]`, `x[1]`, ...) and returns the value there: a number for a scalar field, or one value per component for a vector field.
3. Call `adapt_to_initial_condition` on the adaptation, with the configuration and the callable.

The result is the one of the uniform mesh at the maximum level, cells and values bit for bit:

- each cell of the maximum level holds the average of the initial condition over the cell, computed by a Gauss-Legendre quadrature;
- each coarser cell holds the field projection of its children, the mean of their values: never a quadrature over the coarse cell;
- from there, the levels are coarsened one at a time, from the maximum level down, with the criterion and the graduation of `MRadaptation(mra_config)`, until each level stops changing.

The criterion only reads values that depend on the initial condition and on the cell, so the result depends neither on the start level nor on the order of the computation.
The current mesh only gives the domain.
On a domain periodic in every direction and without hole, the call does not build the uniform mesh: it computes the finest levels one block of the domain at a time, then coarsens the mesh assembled from the blocks.
On a domain with a boundary or a hole, it builds the uniform mesh at the maximum level: near a boundary, the adaptation reads ghosts that the boundary conditions fill from the coarser levels down to the min level, which depend on cells far from any block.

Run the example, which builds a periodic mesh at level 3 and adapts it up to level 10 with $\epsilon = 10^{-5}$:

```bash
./mr_adapt_initial_condition
```

```{literalinclude} snippet/adapt/mr_adapt_initial_condition_output.txt
  :language: text
```

With `--start-level 10`, the same program builds the uniform mesh of $1024 \times 1024$ cells first and prints the same adapted mesh.

Keep these points in mind:

- The initial condition is called at every quadrature point of every cell of the maximum level, and again in the halos of the blocks: about 1.4 times the calls of a uniform mesh in 2D. Keep it cheap, and pure: a point must give the same value at every call. Do not count on one call per cell.
- The field passed to `make_MRAdapt` must be the only one that drives the adaptation. The other fields on the mesh are not transferred: resize them and set their values after the call.
- The details must be absolute: with `relative_detail(true)` or `--mr-rel-detail`, which normalise them over the current mesh, the call throws `std::invalid_argument`.
- The default quadrature is exact for polynomials of degree $2(2s+1)+1$, with $s$ the prediction stencil radius: 4 points per direction for $s = 1$. To choose another one, pass a `samurai::GaussLegendre<degree>` object after the callable: `MRadaptation.adapt_to_initial_condition(mra_config, f, samurai::GaussLegendre<5>{})`.
- The block layout, a `samurai::initial_condition_blocks` passed last, sets the memory and the time of the call, never its result. The default suits most cases; `{.level = 0}` builds the uniform mesh instead.
  A layout with a level or a depth set on a domain with a boundary, or a halo smaller than the prediction stencil radius, throws `std::invalid_argument` before any computation; so does, once the blocks are computed, a halo that gives a mesh that is not graded.
- `max_iterations` is not read: each level is coarsened until it stops changing. The mesh can therefore differ slightly from the one of `MRadaptation(mra_config)` from the same uniform mesh, which stops after `max_level - min_level` passes.
- The domain is the one of the mesh, built at its start level: a box whose corners do not fall on the cells of that level is rounded to them.
- The call is not implemented with several MPI processes: it throws `std::runtime_error`.

### Skip the regions where the initial condition is constant

An initial condition made of plateaus, such as a shock or a Riemann problem, is constant on most of the domain, and the cells there hold the same average.
Wrap it in `samurai::box_evaluable` to skip these regions:

```c++
auto initial_condition = [](const auto& x)
{
    const auto r2 = (x[0] - 0.5) * (x[0] - 0.5) + (x[1] - 0.5) * (x[1] - 0.5);
    return r2 < 0.09 ? 1.0 : 0.1;
};
MRadaptation.adapt_to_initial_condition(mra_config, samurai::box_evaluable(initial_condition));
```

The call then also evaluates the initial condition on boxes, with bounds of the coordinates instead of a point, and finds where it takes a single value.
There, it computes no quadrature and does not descend to the maximum level.
The result is the same, cells and values bit for bit: a cell of the result is left whole only when the initial condition is constant around it, over the cells that its details read, and when a constant field has no significant detail there.

The initial condition is then evaluated on boxes too, so write it for both:

- take the point as `const auto& x`;
- declare with `auto` the values computed from `x`, not with `double`; the constants may stay `double`;
- use arithmetic, comparisons, `&&`, `||`, `!`, `?:`, and the functions `sqrt`, `abs`, `fabs`, `min`, `max`, `fmin`, `fmax`, `floor`, `ceil`, `exp` and `tanh`, called unqualified: `tanh(x[0])`, not `std::tanh(x[0])`.

Anything else does not compile with the wrapper: remove the wrapper to come back to the call above.
A comparison that is true on part of a box only, or a value that varies over it, makes the call descend into the box, so a smooth initial condition costs what it costs without the wrapper, plus the evaluations on boxes.
`tanh` of an argument beyond 22 is taken as exactly 1, as the C library returns it, so the plateaus of a smooth front are skipped too.

In 3D up to level 7, the initial condition of a sphere is called on 1.8 million points instead of 350 million, and the call takes 0.35 s instead of 0.89 s; the rest of the time is the coarsening of the levels, common to both.

Keep these points in mind:

- The field must be scalar.
- The program must use IEEE arithmetic: with `-ffast-math`, the wrapped call does not compile.
- The initial condition must be pure, as above: the box evaluations assume that a point always gives the same value.
- `tanh` assumes that the C library returns exactly 1 from 22 on, as the libraries derived from fdlibm, glibc included, do.
- Near a boundary that is not periodic, the details read the ghosts that the boundary conditions fill: the call descends to the maximum level along the boundary.
- The block layout is not read, and the uniform mesh is never built, on a domain with a boundary or a hole too: the memory of the call follows the size of the result.

## Create the adaptation

Pass the field that drives the adaptation to `samurai::make_MRAdapt`:

```{literalinclude} snippet/adapt/mr_adapt.cpp
  :language: c++
  :start-at: auto MRadaptation
  :end-at: auto MRadaptation
  :dedent:
```

Create it once, before the time loop.
It keeps a reference to the field and allocates its working fields (the details and the tags) on the same mesh.

To drive the adaptation with several fields, pass them all: `samurai::make_MRAdapt(u, v)`.
The fields must live on the same mesh.
A cell is refined if the detail of any component of any of these fields asks for it, and coarsened only if all of them allow it.

## Set the threshold

Describe the adaptation criterion with a `samurai::mra_config` object and chain the setters you need:

```{literalinclude} snippet/adapt/mr_adapt.cpp
  :language: c++
  :start-at: auto mra_config
  :end-at: mra_config.epsilon
  :dedent:
```

| Setter | Default | Effect |
| --- | --- | --- |
| `epsilon(double)` | `1e-4` | Threshold on the details. A smaller value keeps more fine cells. |
| `regularity(double)` | `1` | Assumed smoothness of the solution. A larger value raises the threshold for refining and gives a coarser mesh. |
| `relative_detail(bool)` | `false` | Divides the details of each component by the maximum of its absolute value over the cells, so that one threshold fits components of different magnitudes. |
| `max_iterations(std::size_t)` | unbounded | Upper bound on the number of iterations of one call. The value 0 is rejected. |

```{definition} detail
:label: def-detail

The detail of a cell is the difference between its value and the value predicted from its parent.
```

```{diagram}
:figure: child_details

The details of the two children of a cell, in one dimension.
The parent holds the mean of its children; the prediction (dashed) keeps that mean, and so do the real values ([red]{.sm-red}), so $d_1 = -d_2$.
```

With $d$ the dimension and $L$ the maximum level, the threshold at level $\ell$ is $\epsilon_\ell = \epsilon / 2^{d(L - \ell)}$.
Cells at level $\ell$ are merged into their parent when their details are at most $\epsilon_\ell$ and the detail of the parent is at most $2^{\text{regularity}} \, \epsilon_\ell$.
A cell is refined when its detail exceeds $2^{\text{regularity} + d} \, \epsilon_\ell$.
{ref}`plate-adapt-1d` applies these rules to the bump of the example in one dimension, with the same levels and `epsilon`.

```{plate} The adaptation in one dimension
:figure: adapt_1d
:label: plate-adapt-1d

**Fig. 1.** The bump $u(x) = \exp(-200 (x - 1/2)^2)$ on $[0, 1)$, as the program sets it: one step per adapted cell, at the value of $u$ at the center of the cell.
*a*, at the top of the bump the cells are at level 7; their steps are hatched in [red]{.sm-red}.
*b*, where $u$ is almost zero the cells stay at level 4, for two reasons.
Their own details are tiny, but the prediction of their level 3 parent reads a neighbor that holds the bump, so the detail of the parent is too large for them to merge.
And a level 3 cell there would touch the level 5 cells next to it, two levels apart, which the graduation forbids.

**Fig. 2.** The adapted mesh, one row per level, with the number of cells of each level: 64 cells instead of the 128 of level 7.
Level 3 holds no cell, and neighboring cells differ by at most one level.

**Fig. 3.** The threshold of each level, $\epsilon_\ell = \epsilon / 2^{L - \ell}$ with $d = 1$, $L = 7$ and $\epsilon = 10^{-3}$, on a logarithmic scale.
It halves at each coarser level, so cells merge into a coarse cell only where the solution is very smooth.
```

The plate is drawn from the output of `mr_adapt_1d.cpp`, the example in one dimension, which prints the threshold and the cells of each level:

```{literalinclude} snippet/adapt/mr_adapt_1d_output.txt
  :language: text
```

Start with the default `epsilon` and lower it if the solution is not resolved enough, or raise it if the mesh keeps too many cells.
With `relative_detail(true)`, `epsilon` becomes a relative tolerance.

## Adapt the mesh

Call the adaptation with the configuration:

```{literalinclude} snippet/adapt/mr_adapt.cpp
  :language: c++
  :start-after: // Adapt the mesh
  :end-before: std::cout << "After
  :dedent:
```

The call rebuilds the mesh and transfers the field onto the new cells.
It repeats the detail computation up to `min(max_iterations, max_level - min_level)` times, and stops as soon as the mesh no longer changes.
If the minimum and maximum levels are equal, it returns without changing the mesh.

Pass after the configuration the other fields that must follow the mesh without driving the adaptation, such as `v` in the example.
They are transferred to the new mesh with the same prediction as the driving fields.
A field that you pass neither to `make_MRAdapt` nor to the call keeps its old size: call `resize()` on it before you use it again, as the demos do for the field that receives the next time step.

In a time loop, adapt the mesh at the start of each time step, before the scheme reads the solution.
The [getting started tutorial](../tutorial/getting_started.md) and the demo `demos/FiniteVolume/advection_2d.cpp` follow this pattern.

### Adapt once per time step

Iterating to the fixed point is needed for the initial condition, but not inside a time loop: a refined cell receives values predicted from its parent, so a second iteration finds no new detail, and only the time step brings new information.
Adapt to the initial condition first, then set `max_iterations(1)` on the same configuration before the time loop:

```c++
auto mra_config = samurai::mra_config().epsilon(1e-3);
MRadaptation(mra_config);       // initial condition: iterates to the fixed point
mra_config.max_iterations(1);   // time loop: one pass per step
while (t != Tf)
{
    MRadaptation(mra_config);
    // ...
}
```

The mesh can then differ slightly from the fixed-point mesh, and a cell gains at most one level per step.
There is no command-line option for `max_iterations`: it would also limit the initial adaptation.

```{remark}
The call `MRadaptation(epsilon, regularity)` with two numbers is deprecated.
Use a `samurai::mra_config` object instead.
```

## Override the threshold from the command line

When your program calls `samurai::initialize(argc, argv)`, these options replace the values of the `mra_config` at each call of the adaptation:

| Option | Replaces |
| --- | --- |
| `--mr-eps` | `epsilon` |
| `--mr-reg` | `regularity` |
| `--mr-rel-detail` | `relative_detail` (sets it to `true`) |

The configuration you pass is modified in place: after the first call, it holds the values from the command line.
`--mr-rel-detail` can only turn relative details on; when it is absent, the value set in the code stays.
For example, `./mr_adapt --mr-eps 1e-4` adapts with $\epsilon = 10^{-4}$ whatever `epsilon` says in the code.
The [options how-to guide](options.md) lists the other predefined options.

## Fill the ghosts after adapting

After an adaptation, and after any change to a field, the ghosts of the field are out of date.
Before a loop of your own that reads the neighbors of a cell, call `samurai::update_ghost_mr` on the fields it reads:

```{literalinclude} snippet/adapt/mr_adapt.cpp
  :language: c++
  :start-at: samurai::update_ghost_mr
  :end-at: samurai::update_ghost_mr
  :dedent:
```

It fills the ghosts at every level: from the boundary conditions outside the domain, from the periodic images and the neighboring MPI subdomains, by field projection on coarser levels, and by prediction on finer levels.
`samurai::update_ghost_mr(u, v)` updates several fields in one call.
The finite volume schemes (for example the one returned by `samurai::make_convection_upwind`) update the ghosts of their input field themselves when they are out of date, so you do not need to call it before them.

## Check the result

Count the cells of each level before and after the adaptation, with `mesh.nb_cells(level, mesh_id_t::cells)`.
The function `print_cells_per_level` in the example does this.
Run the program:

```bash
./mr_adapt
```

```{literalinclude} snippet/adapt/mr_adapt_output.txt
  :language: text
```

Before the adaptation, all $128 \times 128$ cells are at level 7.
After it, the mesh has about a tenth of the cells: level 7 is kept around the bump, and the cells get coarser away from it.
With a smaller threshold, the mesh keeps more fine cells:

```bash
./mr_adapt --mr-eps 1e-4
```

```{literalinclude} snippet/adapt/mr_adapt_eps_output.txt
  :language: text
  :start-at: After adaptation:
```

If every cell stays at the maximum level, the threshold is too small for your solution.
To see where each level sits, save the mesh with the `--save-debug-fields` option and color it by `levels` in ParaView, as the [save how-to guide](save.md) explains.

## If you run with MPI

- The adaptation is collective: every rank must call it.
- With `--load-balancing-at N`, the adaptation also redistributes the cells between the ranks every `N` calls, starting with the first one. See the {doc}`load balancing reference <../reference/load_balancing>`.

## Related

- [How-to: create a samurai mesh](mesh.md), for the level range and the graduation of the mesh.
- [How-to: set options in samurai](options.md), for the command-line options.
- The [getting started tutorial](../tutorial/getting_started.md) and the [reaction-diffusion tutorial](../tutorial/reaction_diffusion.md), which adapt the mesh at each time step.
- The [graduation tutorial](../tutorial/graduation.md), for the constraint the adaptation enforces between neighboring levels.
