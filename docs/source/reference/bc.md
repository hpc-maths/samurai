# Boundary conditions

A boundary condition attached to a field gives the values of the field's ghosts outside the domain.
{{ project }} provides Dirichlet and Neumann conditions, applies a polynomial extrapolation to the ghosts that no condition reaches, and accepts user-defined conditions.
A periodic direction has no boundary condition: periodicity is a property of the mesh.
{doc}`../howto/bc` shows how to set each kind of condition, with examples that print the ghost values.

The conditions are declared in `<samurai/bc.hpp>`.
The lattice Boltzmann conditions are declared in `<samurai/schemes/lbm/boundary.hpp>`.

## Attachment to a field

{cpp:func}`samurai::make_bc` builds a condition and attaches it to a field.
The condition type is a template argument; the value follows the field.

| Call | Value imposed |
| --- | --- |
| `samurai::make_bc<BC>(u)` | 0 for every component |
| `samurai::make_bc<BC>(u, v1, ..., vn)` | the constants `v1` to `vn`, one per component |
| `samurai::make_bc<BC>(u, f)` | the value returned by the function `f` |

`BC` is either a tag such as `samurai::Dirichlet<1>`, which exposes the condition class through a member alias template `impl_t<Field>`, or a class template with a single `Field` parameter (see {ref}`reference-bc-custom`).

```c++
auto u = samurai::make_scalar_field<double>("u", mesh);
samurai::make_bc<samurai::Dirichlet<1>>(u, 0.);

auto v = samurai::make_vector_field<double, 3>("v", mesh);
samurai::make_bc<samurai::Dirichlet<1>>(v, 1., 2., 3.);
```

### Constant values

The number of constants must equal the number of components of the field, and their common type must be the value type of the field.
Both rules are checked at compile time.

### Value function

The function has the signature

```c++
value_t f(const samurai::DirectionVector<dim>& direction, const cell_t& cell_in, const coords_t& coords);
```

- `direction` is the outward unit vector of the boundary, for example `{-1, 0}` for the left boundary in 2D.
- `cell_in` is the {cpp:class}`samurai::Cell` inside the domain that touches the boundary.
- `coords` is an `xt::xtensor_fixed<double, xt::xshape<dim>>` holding the center of the boundary face of `cell_in` in `direction`.
- The return value is the value type of the field for a scalar field, and a `samurai::Array<value_type, n_comp>` for a vector field.
  A vector field with one component is no exception: the function returns a `samurai::Array<value_type, 1>`, not a `value_type`.
  The type is `typename Field::local_data_type` in both cases.

The function is evaluated each time the ghosts are filled, so it may capture variables such as the current time.

```c++
samurai::make_bc<samurai::Dirichlet<1>>(u,
                                        [](const auto&, const auto&, const auto& x)
                                        {
                                            return x[0] * x[0];
                                        });
```

For a vector field, build the array of components:

```c++
auto v = samurai::make_vector_field<double, 1>("v", mesh);
samurai::make_bc<samurai::Dirichlet<1>>(v,
                                        [](const auto&, const auto&, const auto& x)
                                        {
                                            return samurai::Array<double, 1>{x[0] * x[0]};
                                        });
```

### Return value and errors

{cpp:func}`samurai::make_bc` returns a pointer to the condition stored in the field, of type `samurai::Bc<Field>*`.
The field owns the condition; the pointer is used to restrict it to a region with `->on(...)`.

A condition fills `stencil_size / 2` ghost layers.
If its stencil size exceeds the `max_stencil_size` of the mesh configuration, {cpp:func}`samurai::make_bc` throws `std::invalid_argument`:

```text
The stencil size required by this boundary condition (6) is larger than the max_stencil_size parameter of the mesh (4).
You can set it with mesh_config.max_stencil_radius(3) or mesh_config.max_stencil_size(6).
```

### Several conditions on one field

A field holds a list of conditions.
Each call to {cpp:func}`samurai::make_bc` appends one.
They are applied in the order they were attached: where two regions overlap, the condition attached last sets the ghost values.

Copying a field or assigning a field to another copies its conditions.
`u.copy_bc_from(other)` appends copies of the conditions of `other` to those of `u`.
`u.get_bc()` returns the list.

## Built-in conditions

| Condition | Orders | Stencil size | Ghost layers filled |
| --- | --- | --- | --- |
| `samurai::Dirichlet<order>` | 1 to 4 | `2 * order` | `order` |
| `samurai::Neumann<order>` | 1 | 2 | 1 |

`order` defaults to 1.
An order outside these ranges fails at compile time with a `static_assert`.

With the default mesh configuration, `max_stencil_size` is 4: `samurai::Dirichlet<1>`, `samurai::Dirichlet<2>` and `samurai::Neumann<1>` fit within it.
`samurai::Dirichlet<3>` and `samurai::Dirichlet<4>` need `mesh_config.max_stencil_radius(order)`.

### samurai::Dirichlet

`samurai::Dirichlet<order>` imposes the value {math}`v` of the field on the boundary face.
It builds the polynomial {math}`p` of degree `order` that takes the values of the `order` inner cells next to the boundary at their centers and the value {math}`v` at the boundary face.
Each ghost receives {math}`p` at its center.
On the right boundary, the condition reads and writes the cells at the offsets `[-order + 1, order + 1)` from the boundary cell: `order` cells inside, then `order` ghosts.

```{diagram}
:figure: dirichlet_order_2

`samurai::Dirichlet<2>` on the right boundary.
The parabola $p$ goes through the values $u_{-1}$ and $u_0$ at the centers of the two inner cells and through the value $v$ on the boundary face.
The two ghosts, dashed, receive $p$ at their centers (open circles).
```

For `order = 1`, with {math}`u_0` the boundary cell and {math}`u_g` the ghost,

$$
u_g = 2v - u_0.
$$

```{remark}
The construction treats the cell values as point values at the cell centers.
A finite volume field stores cell averages: on cell averages, `samurai::Dirichlet<order>` reproduces polynomials of degree 1 exactly, whatever the order.
`tests/test_bc_ghost_values.cpp` checks both conventions.
```

### samurai::Neumann

`samurai::Neumann<1>` imposes the derivative {math}`v` of the field along the **outward** normal {math}`\mathbf{n}`:

$$
v = \frac{\partial u}{\partial \mathbf{n}}, \qquad u_g = u_0 + \Delta x \, v,
$$

where {math}`\Delta x` is the length of the cell.
On the left boundary of a 1D domain, {math}`\mathbf{n} = -\mathbf{e}_x` and {math}`v = -\partial u / \partial x`.
For {math}`u(x) = x` on {math}`[0, 1]`, the value that matches the solution is {math}`v = -1` on the left boundary and {math}`v = 1` on the right boundary.
`samurai::make_bc<samurai::Neumann<1>>(u)` imposes a zero normal derivative.

### Lattice Boltzmann conditions

`samurai::BounceBack`, `samurai::AntiBounceBack` and `samurai::ImposedDistribution` are conditions for the distribution functions of a lattice Boltzmann scheme.
Their `make_bc` overloads take the lattice velocities or the imposed distribution; their parameters are documented in `include/samurai/schemes/lbm/boundary.hpp`.

## Regions

By default a condition applies to the whole boundary.
`->on(...)` on the pointer returned by {cpp:func}`samurai::make_bc` restricts it to a region, and returns the same pointer.

| Argument of `on` | Region |
| --- | --- |
| one or more `samurai::DirectionVector<dim>` | the boundary faces whose outward normal is one of the given directions |
| a `std::array` of `samurai::DirectionVector<dim>` | same, from an array |
| a set expression | the cells of the set that touch the boundary, in every Cartesian direction where they touch it |
| a predicate | the boundary faces, in the Cartesian directions, whose center `x` satisfies `predicate(x)` |
| `samurai::make_bc_region(mesh, predicate)` | same, as a region object |

The predicate takes an `xt::xtensor_fixed<double, xt::xshape<dim>>` and returns `bool`.
A diagonal direction such as `{-1, -1}` (the bottom-left corner) is accepted; it has an effect only on a condition that fills diagonal directions (see [Ghosts beyond the condition](#ghosts-beyond-the-condition)).

The demo `demos/FiniteVolume/diff_heated_cavity.cpp` uses directions:

```{literalinclude} ../../../demos/FiniteVolume/diff_heated_cavity.cpp
  :language: c++
  :start-at: samurai::DirectionVector<dim> left
  :end-at: ->on(top, bottom);
  :dedent:
```

A predicate selects the upper half of the boundary:

```c++
samurai::make_bc<samurai::Dirichlet<1>>(u, 1.)->on(
    [](const auto& x)
    {
        return x[1] > 0.5;
    });
```

A set expression selects the cells of the left boundary:

```c++
const samurai::DirectionVector<dim> left = {-1, 0};
auto left_cells = samurai::difference(mesh.domain(), samurai::translate(mesh.domain(), -left));
samurai::make_bc<samurai::Neumann<1>>(u, 0.)->on(left_cells);
```

The corner cells of `left_cells` also touch the bottom and top boundaries, so the condition applies there as well.

## Periodicity

A periodic direction is set on the mesh configuration, not with a boundary condition:

```c++
auto config   = samurai::mesh_config<dim>().periodic(true);          // every direction
auto config_x = samurai::mesh_config<dim>().periodic({true, false}); // x only
```

The ghosts of a periodic direction take the values of the cells on the opposite side of the domain.
A condition attached to the field is not applied in a periodic direction, nor in a diagonal direction that has a periodic component.

## Ghosts beyond the condition

The ghost width of a mesh can exceed the number of layers a condition fills: it is set by the max stencil radius of the mesh, which is raised to 2 unless the mesh configuration calls `disable_minimal_ghost_width()`.
{{ project }} fills the remaining ghosts by polynomial extrapolation, implemented by `samurai::PolynomialExtrapolation<Field, stencil_size>`.

The layers beyond the largest `stencil_size / 2` of the attached conditions are filled one at a time, from the closest to the farthest.
The stencil of the layer {math}`k` ends on the ghost to fill and holds {math}`\min(2k, 6)` cells: it grows with the layer up to 6 cells (a polynomial of degree 4), then slides outward at constant size and uses the ghosts already filled.
The extrapolation reaches 5 ghost layers.
A mesh with a larger ghost width throws `std::runtime_error` when its ghosts are updated.

```{diagram}
:figure: ghost_layers

A ghost width of 3 under `samurai::Dirichlet<1>`.
The condition fills layer 1; the extrapolation fills layers 2 and 3, each from the stencil that ends on its ghost.
Each stencil, under its bracket, reads the shaded cells and writes the red ghost.
```

The ghosts in the diagonal directions (the corners in 2D, the edges and corners in 3D) receive the mirror image of the inner diagonal cells about the corner.
The other ghosts of the corner block copy the diagonal ghost that has the same offset along the first axis of the diagonal direction, x in 2D.
A condition replaces this treatment only when it fills diagonal directions itself (`fills_diagonal_directions()` returns `true`), as the lattice Boltzmann reflections do for velocity sets with diagonal velocities.

```{diagram}
:figure: corner_ghosts

The top-right corner of a mesh of level 3 with a ghost width of 3, for $u = 10 i + j$, after a ghost update.
The hatched diagonal ghosts mirror the inner diagonal cells (red outline) about the corner (red dot).
Every other ghost of the corner block copies the diagonal ghost of its column.
The ghosts beside the boundaries, filled by the condition and the extrapolation, are left blank.
```

`samurai::PolynomialExtrapolation` is not attached with {cpp:func}`samurai::make_bc`: it has two template parameters, and {{ project }} applies it on its own.

## Application of the conditions

The conditions fill the ghosts during a ghost update: {cpp:func}`samurai::update_ghost_mr`, {cpp:func}`samurai::update_ghost` and {cpp:func}`samurai::update_outer_ghosts`.
Explicit finite volume schemes call `samurai::update_ghost_if_needed` on their input field before they evaluate it.

On an adapted mesh, a ghost update applies the conditions at every level that holds cells.
The outer ghosts of a level are also filled from the finer level, as the average of their children, and from the coarser level by a copy of the parent value, which is the prediction of stencil radius 0 (order 1).
These two steps depend on the ghost width of the mesh, not on the condition: the projection fills half the ghost width, and the prediction fills the ghosts within the ghost width of the faces from the parents in half the ghost width.

Where a face cuts a cell of a level (see `incomplete_domain_cells` in {doc}`../api/mesh`), some outer ghosts of that level have only some of their children, or none:

- a ghost without children is extrapolated linearly from the two cells before it, towards the domain, or gets a copy of the cell before it where the domain is a single cell thick;
- a ghost with only some of its children gets their average, which is centered on these children and not on the ghost: it is not exact for an affine field. Near the edge of the ghost layers, this also happens on a domain that no face cuts.

### Domains that are not a box

A domain is not a box when it is built from a `samurai::DomainBuilder` with holes or removed boxes, or from a cell list whose cells do not fill a box.
Outside such a domain, the outer layers of several directions overlap at the re-entrant corners, and a ghost there can be written by each of them.
At each level from the min level to the max level, `samurai::update_outer_ghosts` first fills the corner ghosts by polynomial extrapolation and copies them to the two coarser levels.
It then treats the cartesian directions one after the other, and for each direction:

1. below the max level, it projects the condition from the finer level;
2. from the min level on, it applies the condition;
3. from the min level on, it extrapolates the layers beyond those the condition fills;
4. from the min level on and below the max level, it predicts the ghosts of the finer level from those of this level.

Below the min level, at `min_level - 1` and `min_level - 2` where the prediction of the cells of the min level puts ghosts, only the projection of step 1 writes the face ghosts, from their children, and the corner ghosts hold the copies of the corner ghosts of the min level and the level above it.

A ghost beyond several faces holds the value of the last direction that writes it.
Since the projection and the prediction cover the same layers whatever the number of layers the condition fills, the same direction gives a ghost for every field.
Under MPI, the rank of that direction computes the ghost and sends it to the others.
The MPI tests of the outer ghosts (`tests/mpi/test_outer_ghosts.cpp`) check that a partition in columns on 2 ranks and partitions that scatter the cells on 2, 3 and 4 ranks give the values of a single process, around a hole with a face refined over four levels and around a cubic hole in 3D.

```{note}
Up to version 0.36, all the conditions of a level ran before all the extrapolations, and the prediction from the coarser level came after both: the value of a corner ghost depended on the number of layers the condition fills.
On a domain that is not a box, a condition that fills fewer layers than the ghost width (`samurai::Dirichlet<1>` with the default ghost width of 2) now gives other values at the corners of the holes, and the adapted mesh can change: the final mesh of the demo `finite-volume-linear-convection-obstacle` goes from 4032 to 3966 cells.
Box domains are unchanged: their outer layers do not overlap.
```

The implicit schemes assembled with PETSc read the conditions to write the boundary equations into the matrix.
They assemble `samurai::Dirichlet` and `samurai::Neumann` only, with the order equal to the number of boundary ghosts of the scheme.
Any other condition is skipped with the message `Unknown boundary condition type. Only Dirichlet and Neumann are implemented at the moment.`

(reference-bc-custom)=

## Custom conditions

A condition is a class derived from {cpp:class}`samurai::Bc` that defines:

- `get_stencil`: the cells the condition reads and writes, for the right boundary (direction {math}`+\mathbf{e}_x`). {{ project }} rotates it for the other directions. The origin `{0, ..., 0}` is the boundary cell; the default is `samurai::line_stencil<dim, 0, stencil_size>()`, which runs from `-stencil_size / 2 + 1` to `stencil_size / 2`.
- `get_apply_function`: a function that receives the field, the `std::array` of the cells captured by the stencil and the value of the condition, and writes the ghosts.

The macro `INIT_BC(Name, stencil_size)` declares the constructors and the types `stencil_t`, `constant_stencil_size_t`, `stencil_cells_t`, `apply_function_t`, `value_t` and `direction_t`.
The stencil size is between 1 and 10.

The built-in conditions pair an implementation class template with a tag.
The example below follows the same design: the ghost receives the value of the boundary cell plus the value of the condition.

```c++
template <class Field>
struct ExtrapolationImpl : public samurai::Bc<Field>
{
    INIT_BC(ExtrapolationImpl, 2)

    stencil_t get_stencil(constant_stencil_size_t) const override
    {
        return samurai::line_stencil<dim, 0>(0, 1);
    }

    apply_function_t get_apply_function(constant_stencil_size_t, const direction_t&) const override
    {
        return [](Field& u, const stencil_cells_t& cells, const value_t& value)
        {
            u[cells[1]] = u[cells[0]] + value;
        };
    }
};

struct Extrapolation
{
    template <class Field>
    using impl_t = ExtrapolationImpl<Field>;
};

samurai::make_bc<Extrapolation>(u, 0.);
```

`samurai::line_stencil<dim, 0>(0, 1)` captures the boundary cell (`cells[0]`) and the ghost on its right (`cells[1]`).
The second argument of `get_apply_function` is the outward direction of the boundary being filled.
The {ref}`stencil configuration <stencil-configuration>` section of the finite volume reference describes stencils in more detail.

{cpp:func}`samurai::make_bc` also accepts the implementation class template directly, as in `samurai::make_bc<Mybc>(u, 0.)` in the demo {download}`advection_2d_user_bc.cpp <../../../demos/FiniteVolume/advection_2d_user_bc.cpp>`.
