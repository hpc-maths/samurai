# Flux-based scheme internals

A non-linear conservative flux-based scheme can evaluate a direction in two ways: the legacy traversal, which walks the interfaces through set expressions at each call, and the flux tables, which walk a list of storage indices recorded once.
This page follows one small mesh through both, then describes the parts of `include/samurai/schemes/fv/flux_based/` that implement them.
It is written for contributors who change these headers and for users who want to know what `scheme(u)` does; to write a scheme, see the {doc}`how-to <../howto/fv_scheme>`, and for the user-facing types and the built-in schemes, the {doc}`finite volume schemes reference <finite_volume_schemes>`.

The first sections explain the mechanism: {ref}`reference-flux-based-cached`, {ref}`reference-flux-based-equation`, {ref}`reference-flux-based-example`, {ref}`reference-flux-based-evaluation`, {ref}`reference-flux-based-tables`, {ref}`reference-flux-based-fallback`, {ref}`reference-flux-based-kernels`, {ref}`reference-flux-based-level-jumps` and {ref}`reference-flux-based-costs`.
The appendices, from {ref}`reference-flux-based-design` on, list the headers, the classes, the settings, the algebra, the assembly, the errors, the tests and the known limits.

All the names below are in the namespace `samurai`, or `samurai::detail` where the text says `detail::`.

(reference-flux-based-cached)=

## What the flux tables cache

Both paths do the same computation: they visit the same interfaces, in the same order, evaluate the same flux on the same stencil values, and add it to the same cells with the same factors.
They differ in how they find the interfaces:

- without tables, each evaluation builds the set expressions of the interfaces again and traverses them with the interface iterators of `interface.hpp`;
- with tables, that traversal is recorded once as rows of storage indices and factors (`detail::FluxRow`), and each evaluation reads the rows.

What is cached, per mesh and per key (direction, stencil, `include_boundary_fluxes()`, and `finer_level_flux()` when it is not 0), as long as the cells of the mesh do not change:

- the storage indices of the stencil cells of each interface;
- the storage indices of the two cells that receive its flux;
- the contribution factors of both sides and the cell length the flux is computed with.

What is not cached: the values of the field, the fluxes, the contributions to the output, the boundary conditions and the ghost update.
Each call still updates the ghosts, applies the boundary conditions, and evaluates every flux.

Since the key does not name the scheme, two schemes with the same stencil, direction and boundary setting share one table of a mesh.

(reference-flux-based-equation)=

## The computation

For one direction `d`, an interface has a cell $C_0$ before it and a cell $C_1$ after it.
The flux $F$ of the interface is the flux in the positive direction `d`, computed from the values of the stencil cells and the cell length $h$.
The scheme adds it to both cells, with opposite signs:

$$
\text{output}(C_0) \mathrel{+}= a_0\,F, \qquad \text{output}(C_1) \mathrel{-}= a_1\,F,
$$

$a_0$ and $a_1$ being the contribution factors of the two cells.
Summed over the interfaces of a cell, this gives $\big(F_{\text{right}} - F_{\text{left}}\big)/h$ in 1D: the scheme computes the divergence of the flux, with a plus sign, and a time step reads `u - dt * scheme(u)`.
A boundary interface has one cell only; the missing side receives nothing.

Each term maps to one field of a flux row:

| Term | `FluxRow` field |
| --- | --- |
| $C_0$, $C_1$ | `receiving_cell[0]`, `receiving_cell[1]` (`no_flux_cell` for a missing side) |
| the stencil values | `stencil[s]`, the storage index of the stencil cell `s` |
| $F$ | the value the kernel (or the flux function) returns |
| $a_0$, $a_1$ | `contribution_factor[0]`, `contribution_factor[1]` |
| $h$ | `cell_length` |

The factor of a cell is `detail::flux_h_factor<dim>(h_face, h_cell)` $= h_\text{face}^{\,\text{dim}-1} / h_\text{cell}^{\,\text{dim}}$, the measure of the face over the measure of the cell:

| Interface | `h_face` | $a_0$ | $a_1$ |
| --- | --- | --- | --- |
| same level $l$ | $h_l$ | `flux_h_factor(h_l, h_l)` | `flux_h_factor(h_l, h_l)` |
| level jump, coarse cell on side 0 | $h_{l+1}$ | `flux_h_factor(h_{l+1}, h_l)` | `flux_h_factor(h_{l+1}, h_{l+1})` |
| level jump, coarse cell on side 1 | $h_{l+1}$ | `flux_h_factor(h_{l+1}, h_{l+1})` | `flux_h_factor(h_{l+1}, h_l)` |
| boundary at level $l$ | $h_l$ | the side with a cell: `flux_h_factor(h_l, h_l)` | |

At a level jump the flux is computed at the finer level, once per fine interface, and a coarse cell receives the fluxes of its $2^{\text{dim}-1}$ fine neighbours, each with the factor of the coarse cell.
With fluxes at finer levels (see {ref}`reference-flux-based-finer-level`), `h_face` is the cell length of the level of computation.

(reference-flux-based-example)=

## Running example

A 1D mesh with `min_level(2)`, `max_level(3)`, two cells at level 2 on $[0, 0.5]$ and four cells at level 3 on $[0.5, 1]$, and a scheme with a stencil of 2 cells (offsets `{0, 1}`), with the boundary fluxes:

```c++
auto config = samurai::mesh_config<1>().min_level(2).max_level(3);
samurai::CellList<1> cl;
cl[2][{}].add_interval({0, 2});
cl[3][{}].add_interval({4, 8});
auto mesh = samurai::mra::make_mesh(cl, config);
```

```{diagram}
:svg: figures/flux_based_example.svg

The running example. Each box is a cell (solid) or a ghost of the reference mesh (dashed), labelled with its storage index. Under each interface, the row of the flux table of direction 0 that holds it, and for row 2, which has three interfaces, `2.ii` with `ii` the interface in the row.
```

**Storage.**
Each field stores its values in the order of the reference mesh, cells and ghosts together.
Here the level 2 interval $[-2, 5)$ has the storage indices 7 to 13, so the cells 0 and 1 of level 2 are 9 and 10; the level 3 interval $[2, 10)$ has 14 to 21, so the cells 4 to 7 of level 3 are 16 to 19.
The ghosts 8, 15 and 20 hold the values the boundary conditions and the prediction give them.

**Interfaces.**
The legacy traversal finds, in this order: the interfaces between cells of level 2, those between cells of level 3, the level jump between 10 and 16, then the boundary interfaces of each level.
The flux table of direction 0 records them as five rows; these are the values `FluxRowsKey::produce` gives on this mesh:

| Row | `interface_count` | `stencil` | `receiving_cell` | `contribution_factor` | `cell_length` | What it is |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | `{9, 10}` | `{9, 10}` | `{4, 4}` | 0.25 | level 2, between 9 and 10 |
| 2 | 3 | `{16, 17}` | `{16, 17}` | `{8, 8}` | 0.125 | level 3, the three interfaces from 16 to 19 |
| 3 | 1 | `{15, 16}` | `{10, 16}` | `{4, 8}` | 0.125 | level jump: the stencil reads the ghost 15, the flux goes to the coarse cell 10 |
| 4 | 1 | `{8, 9}` | `{no_flux_cell, 9}` | `{0, 4}` | 0.25 | left boundary, at $x = 0$ |
| 5 | 1 | `{19, 20}` | `{19, no_flux_cell}` | `{8, 0}` | 0.125 | right boundary, at $x = 1$ |

Every mode is `consecutive`.
Row 3 shows the difference between the stencil and the receiving cells: the flux is computed at level 3 from the ghost 15 (the right half of cell 10, predicted) and the cell 16, and it goes to the cell 10 itself, with the factor of a level 2 cell.

**One row, interface by interface.**
`apply_flux_rows` sets one pointer per stencil cell, `values[s] = input + stencil[s] * n_comp`, and one per receiving cell, then advances all of them by one cell per interface.
For row 2, with `n_comp = 1`:

| `ii` | `values` point to | flux | contributions |
| --- | --- | --- | --- |
| 0 | 16, 17 | $F_{16,17}$ = `kernel(direction, values, 0.125, flux)` | `output[16] += 8 F`, `output[17] -= 8 F` |
| 1 | 17, 18 | $F_{17,18}$ | `output[17] += 8 F`, `output[18] -= 8 F` |
| 2 | 18, 19 | $F_{18,19}$ | `output[18] += 8 F`, `output[19] -= 8 F` |

This is why `stencil[s] + ii` is valid: the recorder emits a row of `n` interfaces only when every stencil cell and every receiving cell of the `n` interfaces is stored at consecutive indices.

**Final contributions.**
After the five rows, writing $F_{i,j}$ for the flux computed on the stencil cells $i$ and $j$:

| Cell | `output` | Rows |
| --- | --- | --- |
| 9 | $4\,(F_{9,10} - F_{8,9})$ | 1, 4 |
| 10 | $4\,(F_{15,16} - F_{9,10})$ | 3, 1 |
| 16 | $8\,(F_{16,17} - F_{15,16})$ | 2, 3 |
| 17 | $8\,(F_{17,18} - F_{16,17})$ | 2 |
| 18 | $8\,(F_{18,19} - F_{17,18})$ | 2 |
| 19 | $8\,(F_{19,20} - F_{18,19})$ | 5, 2 |

With the upwind flux $F_{i,j} = u_i$, the tables and the legacy traversal give the same output on this mesh, bit for bit.

(reference-flux-based-evaluation)=

## One evaluation

### From `scheme(u)` to the directions

`scheme(u)`, `scheme.apply(output, u)`, `scheme(d, u)` and `scheme.apply(d, output, u)` are members of `FVScheme`.
Each one:

1. updates the ghosts of `u`, and of the parameter field if there is one, when they are out of date (`update_ghosts_if_needed`); a scheme whose stencil has one cell skips `u`;
2. starts a timer named after the scheme;
3. builds `make_explicit(scheme)`, an `Explicit<Scheme>`, for this call only;
4. calls its `apply_to(u)` or `apply(output, u)` (or the overload with `d`).

`apply_to` creates the output field, named `"<scheme name>(<field name>)"`, fills it with zeros and calls `apply`.
`ExplicitFVScheme::apply(output, input)` throws `std::invalid_argument` when `cfg::stencil_size` exceeds `max_stencil_size()` of the mesh configuration, then calls `apply(d, output, input)` for each direction `d` in increasing order.
`scheme(d, u)` calls `apply(d, ...)` directly, without this check.

Each specialization of `Explicit` overrides `apply(d, output, input)`:

| Scheme | `apply(d, output, input)` |
| --- | --- |
| `LinearHomogeneous` | boundary conditions of `d`; `for_each_interior_interface_and_coeffs<Run::Parallel, Get::Intervals>`, the coefficients applied to whole intervals; the boundary interfaces if included |
| `LinearHeterogeneous` | boundary conditions of `d`; `for_each_interior_interface_and_coeffs`, sequential, cell by cell; the boundary interfaces if included |
| `NonLinear` `FluxBasedScheme` | boundary conditions of `d`; the report of `d`; the flux tables if the report says they are used, the legacy traversal otherwise |
| `FluxKernelScheme` | the same, with the kernel in place of the flux function |

The boundary conditions of `d` are applied by `FVScheme::apply_directional_bc(input, d)`, which fills the ghosts of `d` outside the domain only when the domain is not a box (on a box, the ghost update of step 1 has filled them); with MPI, it then sends the ghosts of a re-entrant corner from the rank of their boundary cell (see the {doc}`MPI subdomains reference <mpi_subdomains>`).
The linear families always run the legacy traversal; the rest of the page is about the non-linear direction.

### The non-linear direction

```{diagram}
:svg: figures/flux_based_flow.svg

One non-linear direction. The report sends it to the flux tables (blue) or to the legacy traversal (green). On the tables, the key finds the rows in the mesh, or records them on the first call after the cells changed; the input, prepared once if the kernel asks for it, is read through the rows. Both paths end with the same operation for each interface (red).
```

`Explicit<...>::apply(d, output, input)`, for a `NonLinear` `FluxBasedScheme` and for a `FluxKernelScheme`:

1. calls `scheme().apply_directional_bc(input, d)`;
2. builds the report of `d` (see {ref}`reference-flux-based-fallback`) and records it in the scheme with `record_flux_tables_report`;
3. if the report says `used`, calls `detail::apply_flux_tables<cfg>(kernel, stencil, include_boundary_fluxes(), d, input, output)` and returns (see {ref}`reference-flux-based-reading`);
4. otherwise runs the legacy traversal.

```{diagram}
:svg: figures/flux_based_objects.svg

The objects of one evaluation. `FluxKernelScheme` derives from `FVScheme` directly, not from `FluxBasedScheme`. `scheme(u)` builds an `Explicit` at each call; the `Explicit` of a scheme with a kernel owns a legacy adapter, a `FluxBasedScheme` without flux function, built on its first fallback. Both read the flux tables kept by the mesh.
```

The two scheme classes and the two paths give four combinations:

| | Flux tables | Legacy traversal |
| --- | --- | --- |
| `FluxBasedScheme` | **Called per interface:** `FunctionFluxKernel<cfg>`, wrapping `cons_flux_function`. **Per interface:** copy of the `S` values into a `StencilValues`, one `std::function` call, copy of the flux out. **Direction:** made compile-time in `run_flux_rows`, then ignored by the function. **`prepare`:** none. **Restrictions:** conservative flux only, no parameter field, fluxes at finer levels only where the legacy traversal computes them (an even stencil, or copied values) and with a prediction box within the ghosts, not requested by default, `data.cells` default-constructed (see the warning in {ref}`reference-flux-based-fallback`). | **Called per interface:** `applied_flux_function(d)`, a `std::function`. **Per interface:** the iterators give the stencil cells, their values are copied into a `StencilValues`, one `std::function` call, contributions added with `omp atomic`. **Direction:** not passed. **`prepare`:** none. **Restrictions:** none; this path handles non-conservative fluxes, fluxes at finer levels and parameter fields. |
| `FluxKernelScheme` | **Called per interface:** the kernel itself, inlined in the loop. **Per interface:** one call on pointers into the input or the prepared buffer, no copy. **Direction:** made compile-time once per table, in `run_flux_rows`. **`prepare`:** once per stored cell, before the loop. **Restrictions:** those of the class (no parameter field, xtensor fields, both checked at compile time); fluxes at finer levels only where the legacy traversal computes them (an even stencil, or copied values) and with a prediction box within the ghosts. | **Called per interface:** `KernelFluxFunction<cfg, Kernel, d>`, through the legacy adapter, a `FluxBasedScheme` built on the first fallback of the `Explicit`. **Per interface:** values copied into arrays, then `call_flux_kernel`. **Direction:** made compile-time once per direction and call, before the traversal. **`prepare`:** each stencil cell, at each interface. **Restrictions:** those of the class only (no parameter field, xtensor fields); handles fluxes at finer levels. |

`Explicit<FluxKernelScheme>` keeps its adapter in a `std::shared_ptr`.
Before each use it copies into the adapter the direction and the stencil of `d` and the settings of the scheme (`copy_flux_settings`), so a change the user made between two calls is never missed.
Since `scheme(u)` builds a new `Explicit` at each call, a `FluxKernelScheme` that falls back builds its adapter again at each call.

### The legacy traversal

`apply_legacy(d, output, input, flux_function)` calls `_apply<true>` when `args::finer_level_flux` or the setting of the scheme asks for fluxes at finer levels, `_apply<false>` otherwise.
`_apply<enable_finer_level_flux>`:

1. calls `for_each_interior_interface_with<Run::Parallel, enable_finer_level_flux>(d, input, flux_function, contrib)`, where `contrib(cell, flux)` adds each component of `flux` to `output` at `cell`, under `#pragma omp atomic update` when OpenMP is enabled;
2. if `include_boundary_fluxes()`, calls `for_each_boundary_interface_with<Run::Parallel, enable_finer_level_flux>(d, input, flux_function, contrib)`, which adds without an atomic.

`for_each_interior_interface_with` reads the levels from `detail::flux_levels(mesh)`:

| Member of `FluxLevels` | Value | Use |
| --- | --- | --- |
| `min_level` | `max(mesh.min_level(), cells.min_level() - 1)` | first level of both loops |
| `max_level` | `min(mesh.max_level(), cells.max_level() + 1)` | last level of the interfaces between cells of the same level |
| `jump_max_level` | `max_level` without MPI; `min(max_level + 1, mesh.max_level())` with MPI | the level jumps $l \mid l+1$ are those with $l <$ `jump_max_level` |

The interfaces of a subdomain reach one level below and one level above its cells because a neighbour subdomain may be coarser or finer.

For each level of the first loop it calls `for_each_interior_interface__same_level<run_type, Get::Intervals>`; for each level of the second, `for_each_interior_interface__level_jump_direction` then `for_each_interior_interface__level_jump_opposite_direction`.
Each visits the intervals of interfaces of a set expression with an interface iterator and an iterator over the computational stencil, and `process_interior_interfaces` calls the flux function on each interface of the interval: it copies the values of the stencil cells into a `StencilValues<cfg>`, calls `flux_function(flux_values, data, values)`, multiplies `flux_values[0]` and `flux_values[1]` by the factors of their side and passes them to `contrib`.
The cells of `data.cells` are those of the stencil iterator, valid during the call.

`for_each_boundary_interface_with` returns at once in a periodic direction.
Otherwise, for each level of the mesh, it visits the boundary interfaces in the direction `d` (the cell on side 0), then those in the opposite direction (the cell on side 1), and `process_boundary_interfaces` adds the flux of the side that has a cell, with the factor `flux_h_factor(h, h)` of the level and `data.cell_length` set to the length of the first stencil cell.
The boundary fluxes are always computed at the level of their cell, whatever `finer_level_flux()`.

(reference-flux-based-finer-level)=

### Fluxes at finer levels

With `enable_finer_level_flux`, an interface between cells of level $l$ (or a level jump whose finer side is $l$) has its flux computed at the level `detail::get_dest_level(l, finer_level_flux, max_level)`: `max_level` for `-1`, `min(l + finer_level_flux, max_level)` otherwise.
`FluxParameters::set_level` derives from it `delta_l = detail::finer_level_delta(l, finer_level_flux, max_level)`, the number of levels up, and `n_fine_fluxes` $= 2^{(\text{dim}-1)\,\delta_l}$, the number of fine interfaces that cover the interface.
For each interface, `process_interior_interfaces` computes the flux of each fine interface, sums them in the order of the fine interfaces with `detail::evaluate_and_sum_fine_fluxes`, then multiplies the sum by the factor of each side and passes it to `contrib` once per side; `h_face`, in the factors and in `data.cell_length`, is the cell length of the destination level.

The stencil values of the fine interfaces are:

- when `delta_l` is 0, or when the values are copied (`detail::finer_level_values_copied`: a prediction stencil radius of 0 and at most 4 cells), the values of the coarse stencil cells, the same for every fine interface;
- otherwise predicted with `detail::FinerLevelPrediction<dim, stencil_size, radius>` (`finer_level_prediction.hpp`), into one `StencilValues<cfg>` per fine interface, the form the flux function takes. The predictions of the direction are built once per traversal, one per `delta_l` (`detail::finer_level_items`), and `set_level` points to the one of the level.

`FinerLevelPrediction` is the prediction of radius `prediction_stencil_radius` written as a tensor product of two dense 1D matrices (`detail::PredictionMatrix1D`, built by `detail::prediction_matrix_1d`):

- `along`, in the direction `d`, gives the `stencil_size` fine cells of the stencil, `stencil_size / 2` on each side of the interface;
- `across`, in each other direction, gives the $2^{\delta_l}$ children of a coarse cell; 1D has none.

The columns of each matrix are exactly the coarse cells its rows read, so the prediction of an interface reads a box of coarse cells: `box_offset()` is its first cell, as an offset from the cell right of the interface (the stencil cell `stencil_size / 2`), and `box_shape()` its number of cells in each direction.
This geometry is `detail::FinerLevelBox`, the base of `FinerLevelPrediction`, which computes it from the prediction maps without building the coefficients: what the recording of a table and the fallback decision need.
`predict(box)` takes the values of one component on that box, x fastest, applies `along`, then `across` in each other direction, lowest first, and returns the `stencil_size` fine values of each fine interface; the fine interface `c1 + n_children * c2` uses the children `c1` and `c2` in the other directions.

The interfaces of an interval advance along x and share the rows of their boxes: `find_coarse_box_rows` looks up, once per interval, the storage index of the first cell of each row of the box of its first interface, and the interface `ii` reads `n_x` cells from each row, `ii` cells further.
`FinerLevelPrediction::predict_fine_stencils(rows, ii, read, write)` copies them into a `thread_local` box, one component at a time, calls `predict` and writes the fine stencil values, `[fine flux][stencil cell][component]`; `read(index, c)` reads the component `c` of a stored cell and `write(f, s, c, value)` writes a value, through the field and into `StencilValues<cfg>` on the traversal, through a pointer and into a `detail::FineStencilValues` on the tables: the only parts of the prediction that differ between the two.
Writing the values once, where the flux function reads them, matters: predicting into a `FineStencilValues` and copying it into the `StencilValues` makes the traversal of the 2D WENO5 Burgers demo 4 % slower.

The prediction needs an even `stencil_size`.
`Explicit` for `NonLinear` instantiates `_apply<true>` only when `detail::finer_level_flux_implemented` holds (an even stencil size, or copied values), and throws `std::runtime_error` when fluxes at finer levels are asked for on any other scheme.

The flux tables compute the fluxes at finer levels with the same prediction, or the same copies, from a table of their own per setting of `finer_level_flux()` (see {ref}`reference-flux-based-finer-level-tables`).
They do not compute them where no path does, an odd stencil size whose values are predicted (reason `finer_level_flux`), nor when the box of the prediction reaches beyond the ghost width of the mesh (reason `prediction_beyond_ghosts`): the direction then runs the legacy traversal.

(reference-flux-based-tables)=

## Flux tables

### Rows

```c++
template <std::size_t S>
struct FluxRow
{
    std::size_t interface_count;
    std::array<std::size_t, S> stencil;        // storage index of each stencil cell, for the first interface
    std::array<std::size_t, 2> receiving_cell; // receiving cell on side 0 and side 1, for the first interface
    std::array<double, 2> contribution_factor; // h_face^(dim-1) / h_cell^dim, on each side
    double cell_length;                        // length of the cells the flux is computed on
    std::array<ReceivingCellMode, 2> mode;     // how the receiving cell of a side moves along the row
};
```

For the interface `ii` of a row (`0 <= ii < interface_count`):

- the stencil cell `s` has the storage index `stencil[s] + ii`;
- the cell that receives the flux of side `side` has the storage index `receiving_cell[side] + flux_row_step(mode[side], ii)`, unless `receiving_cell[side]` is `no_flux_cell`.

`flux_row_step` is `ii` for `consecutive`, `ii >> 1` for `coarse_even` and `(ii + 1) >> 1` for `coarse_odd`; {ref}`reference-flux-based-level-jumps` shows when each one is used.
A storage index `i` points to `input + i * n_comp` in the input and to `output + i * output_n_comp` in the output.

(reference-flux-based-key)=

### Key

`detail::FluxRowsKey<S, dim>` names a flux table in the store of the mesh (see {doc}`entry_tables`).
It holds what the rows depend on besides the mesh, all as `std::size_t`, so it has no padding:

| Member | Value |
| --- | --- |
| `d` | the direction |
| `include_boundary` | `1` if the boundary interfaces of the domain are included, `0` otherwise |
| `stencil` | the `S * dim` offsets of the stencil cells, cell by cell, as two's complement |

`detail::make_flux_rows_key(d, stencil, include_boundary)` builds it from a `StencilAnalyzer`.
The factors and the cell lengths depend on the mesh only, so they are part of the rows and not of the key.

### Cache and lifetime

`detail::with_flux_rows(mesh, key, f)` calls `f(std::span<const FluxRow<S>>)`:

- when the mesh has an entry table store and `entry_tables_enabled()` is true, with the table kept by the mesh under `key`, recorded on the first call;
- otherwise, with a table recorded for this call and dropped after it.

The mesh drops its tables when its cells change, which includes every adaptation and load balancing; the next call records them again.
`SAMURAI_ENTRY_TABLES=0`, or `set_entry_tables_enabled(false)`, disables the store.
The {doc}`entry tables reference <entry_tables>` gives the rules, including the change of a mesh through a non-const accessor, after which the user calls `mesh.clear_entry_tables()`.

(reference-flux-based-recording)=

### Recording

`FluxRowsKey::produce(mesh, emit)`, in `flux_rows_recorder.hpp`, rebuilds the `StencilAnalyzer` and the unit direction from the key, then visits the interfaces in the order of the legacy traversal:

1. for each level from `flux_levels(mesh).min_level` to `max_level`, the interfaces between cells of the same level, with `for_each_interior_interface__same_level<Run::Sequential, Get::Intervals, true>`;
2. for each level $l$ below `jump_max_level`, the level jumps $l \mid l+1$ with the coarse cell on side 0, then on side 1, the flux being computed at $l+1$;
3. unless `include_boundary` is 0 or the mesh is periodic in `d`, for each level of the mesh, the boundary interfaces in the direction `d` (the cell on side 0), then in the opposite direction (the cell on side 1).

In a periodic direction, steps 1 and 2 also visit the interfaces through the periodic boundary, as the legacy traversal does: the iterators intersect the cells with their translates by the periodic shift, and with MPI with the meshes of the neighbours and their translates.
Such an interface is visited twice, once from each side: one receiving cell is a cell of the subdomain, the other a periodic ghost, whose contribution the next ghost update overwrites.
Each cell of the subdomain thus receives the flux of each of its interfaces once, and the stencil cells across the periodic boundary are periodic ghosts of the reference mesh, filled by `update_ghost_periodic`.

For each interval of `n` interfaces given by an iterator, it emits one row of `n` interfaces when every stencil cell and every receiving cell is stored consecutively along the interval, and one row per interface otherwise (see {ref}`reference-flux-based-level-jumps`).
It checks this by looking up, in the reference mesh of its level, the cell `n - 1` interfaces (or `flux_row_step(mode, n - 1)` receiving cells) after the first one, and comparing the storage indices.
A cell that a row needs and that the reference mesh does not have makes `produce` throw `std::runtime_error("The flux table of a scheme needs a cell that is not in the mesh.")`.

(reference-flux-based-reading)=

### Reading

`detail::apply_flux_tables<cfg>(kernel, stencil, include_boundary_fluxes, finer_level_flux, d, input, output)`, with `finer_level_flux` 0 (otherwise see {ref}`reference-flux-based-finer-level-tables`):

1. builds the key with `make_flux_rows_key(d, stencil, include_boundary_fluxes)`;
2. calls `with_flux_rows(mesh, key, ...)`, and on the rows, `detail::dispatch_flux_rows<dim, S, n_comp, output_n_comp>(kernel, rows, d, input.data(), stored_cells(input), output.data())`, `stored_cells` being the number of cells and ghosts of the input;
3. sets `output.ghosts_updated()` to `false`.

`dispatch_flux_rows` calls `kernel.run(rows, d, input, n_cells, output)` when the kernel runs the loop itself (`detail::table_running_flux_kernel`, which `ErasedFluxKernel` satisfies), and `detail::run_flux_rows` otherwise.

`run_flux_rows<dim, S, n_comp, output_n_comp>(kernel, rows, d, input, n_cells, output)` turns `d` into a `flux_direction<d>`, prepares the input if the kernel asks for it (see {ref}`reference-flux-based-prepare`), and calls `detail::apply_flux_rows`.
`apply_flux_rows` runs the loop of the {ref}`running example <reference-flux-based-example>` on each row, skipping a side whose receiving cell is `no_flux_cell`.
When both modes are `consecutive` the receiving cells move by pointer; otherwise their index is `receiving_cell[side] + flux_row_step(mode[side], ii)`.

(reference-flux-based-finer-level-tables)=

### Tables of the fluxes at finer levels

With `finer_level_flux()` not 0, a direction reads another table, keyed by `detail::FinerFluxRowsKey<S, dim, radius>`, `radius` being the prediction stencil radius of the mesh:

| Member | Value |
| --- | --- |
| `interfaces` | the `FluxRowsKey` of the direction |
| `finer_level_flux` | `finer_level_flux()`, as two's complement |

`detail::make_finer_flux_rows_key<radius>(d, stencil, include_boundary, finer_level_flux)` builds it, so each setting has a table of its own.
Its entries are `detail::FinerFluxRow<S>`: a `FluxRow<S>`, a `PoolRange box_rows` in the pool of the table (see `tables/entry_table.hpp`) and the `delta_l` of its interfaces.
A row holds the box rows it reads and no more: `box_rows.count` is the `box_rows()` of the box of its `delta_l`, 0 for a row that reads its stencil.

| Row | What the first interface reads | The interface `ii` reads |
| --- | --- | --- |
| `delta_l` 0, or copied values | the stencil cells `row.stencil`, `box_rows` empty | the stencil cells `ii` further, as a `FluxRow` |
| `delta_l` > 0, predicted values | the first cell of each row of the coarse box of `FinerLevelBox`, `cells_of(pool, box_rows)`; `row.stencil` unused, `no_flux_cell` | `box_shape()[0]` consecutive cells from each of them plus `ii` |

`cell_length` is the cell length of the destination level, and the contribution factors are `flux_h_factor(h_face, h_cell)` with that length, as on the legacy traversal.

**Recording.**
`FluxRowsKey::produce` and `FinerFluxRowsKey::produce` share `detail::record_flux_rows`, which visits the interfaces as described in {ref}`reference-flux-based-recording`; the first passes no box and `finer_level_flux` 0.
`FinerFluxRowsKey::produce` builds the `FinerLevelBox` of each `delta_l` the mesh reaches, from 1 to `detail::finer_level_max_delta(mesh, finer_level_flux)`, and none when the values are copied; it opens a range of the pool for each row that reads a box (`emit.new_range()`, `emit.add()`).
For an interface of level $l$ (the finer side of a level jump), the recorder computes `delta_l = finer_level_delta(l, finer_level_flux, max_level)`; when it is not 0, it looks up the first cell of each row of the box in the reference mesh of $l$.
A row covers the interfaces of an interval when, besides the stencil or receiving cells, the `box_shape()[0] - 1` cells after the last interface are stored consecutively; otherwise it emits one row per interface, each of whose box rows must still be stored consecutively, or `produce` throws `std::runtime_error("The flux table of a scheme needs a row of cells that is not stored consecutively.")`.
The boundary interfaces have `delta_l` 0, since the legacy traversal computes them at their level.

**Reading.**
`apply_flux_tables` builds this key and the predictions of the direction (`detail::finer_level_predictions<cfg>`, none for copied values), once per call: the fallback decision and the recording only build boxes.
It calls `detail::run_finer_flux_rows` with the rows and the pool, which turns `d` into a `flux_direction<d>` once per table and calls `detail::apply_finer_flux_rows`.
For a row of `delta_l` 0, it calls the kernel on the stencil cells; for a row of copied values, it calls it $2^{(\text{dim}-1)\,\delta_l}$ times on the stencil cells and sums the fine fluxes. Both are a `detail::StencilFluxOf`, the function object of `apply_flux_rows`, whose `Call` (`PreparingKernelCall`, `CopiedFineFluxesCall`) says how the kernel is called.
For a row of predicted values, at each interface, `detail::PredictedFineFluxesOf` predicts the stencil values of the fine interfaces with `predict_fine_stencils`, calls the kernel on each and sums the fine fluxes in their order with `evaluate_and_sum_fine_fluxes`, then adds the sum to the receiving cells.
All rows add their contributions through `detail::add_row_fluxes`, the loop of `apply_flux_rows`.
The fine fluxes are summed and added in the order of the legacy traversal: without OpenMP, a `FluxBasedScheme` gives the same result bit for bit with and without the tables, as at the level of the interfaces.

There is no `prepare` pass on this path: the kernel is called through `call_flux_kernel`, which prepares each value on its own, the predicted values included, as on the legacy traversal (see {ref}`reference-flux-based-prepare`).
An erased kernel is called per interface, not through its table function.

(reference-flux-based-fallback)=

## Fallback and report

The tables are decided for each direction, at each call, in this order:

```text
does the scheme ask for the tables?  (use_flux_tables(), false by default for FluxBasedScheme, true for FluxKernelScheme)
|
+-- no  -> legacy traversal, reason not_requested
|
+-- yes -> detail::flux_tables_fallback<cfg>(mesh, finer_level_flux(), d), first reason that applies:
           unsupported_fields         fields not in xtensor containers, or of different value types (compile time)
           parameter_field            cfg::has_parameter_field                                   (compile time)
           finer_level_flux           finer_level_flux() != 0 and no path computes it: an odd stencil size
                                      whose values are predicted (the legacy traversal throws too)
           stencil_too_large          cfg::stencil_size > mesh.cfg().max_stencil_size()
           prediction_beyond_ghosts   finer_level_flux() != 0 and the box of a prediction reaches beyond the
                                      ghost width: below -ghost_width or above ghost_width - 1 in d, beyond
                                      ghost_width on either side in another direction
           |
           then, for a FluxBasedScheme only:
           no_flux_function           cons_flux_function of d is not set
           non_conservative_flux      flux_function of d is set
           |
           +-- a reason -> legacy traversal, warning if warn_on_flux_tables_fallback()
           +-- none     -> flux tables
```

`stencil_too_large` is only seen through `scheme(d, u)`: `scheme(u)` throws before it reaches any direction.

```{warning}
On the flux tables, a `FluxBasedScheme` calls its flux function with `data.cell_length` set and `data.cells` default-constructed.
A flux function that reads the coordinates, the level or the indices of its cells gets wrong values, and nothing detects it.
This is why a `FluxBasedScheme` does not ask for the tables by default; ask for them only for a flux that reads the stencil values and `data.cell_length` alone.
A `FluxKernelScheme` is not concerned: a kernel never sees the cells.
```

**Periodic directions.**
A periodic direction runs on the tables: they record the interfaces through the periodic boundary as the legacy traversal visits them (see {ref}`reference-flux-based-recording`).

### Report

`flux_tables_report(d)` returns the `FluxTablesReport` of the last call of the direction `d`:

| Member | Meaning |
| --- | --- |
| `requested` | `flux_tables_requested()` of the scheme |
| `applicable` | no reason prevents the tables |
| `used` | `requested && applicable`: the direction ran on the tables |
| `reason` | `none` if used; the blocking reason if requested and not applicable; `not_requested` if not requested |

Three reports of one direction:

```text
the tables are used        a non-conservative flux              the scheme does not ask
requested  = true          requested  = true                    requested  = false
applicable = true          applicable = false                   applicable = true
used       = true          used       = false                   used       = false
reason     = none          reason     = non_conservative_flux   reason     = not_requested
```

`not_requested` is neither an error nor an unexpected fallback: it is the default of a `FluxBasedScheme`, and `applicable` still says whether the tables could have run.
With `warn_on_flux_tables_fallback()`, a direction that asks for the tables and falls back prints, the first time and again when its reason changes:

```text
Warning: the scheme 'my_scheme' runs without flux tables in the direction 0: the flux of this direction is a non-conservative function.
```

With MPI, each rank keeps the report of its own scheme object, and every rank that falls back prints the warning.

### Checking a scheme on the tables

```c++
scheme.use_flux_tables();
scheme.warn_on_flux_tables_fallback();
auto with_tables = scheme(u);
for (std::size_t d = 0; d < dim; ++d)
{
    const auto& report = scheme.flux_tables_report(d);
    std::cout << d << ": " << report.used << ", " << samurai::to_string(report.reason) << "\n";
}
scheme.use_flux_tables(false);
auto legacy = scheme(u);
```

Then compare `with_tables` and `legacy` on the cells:

- without OpenMP, a `FluxBasedScheme` whose flux reads only the stencil values and `data.cell_length` gives the same result bit for bit;
- with OpenMP, the legacy traversal adds the contributions of a cell in an order of its own, and the two differ by round-off;
- a `FluxKernelScheme` and the same flux written as a `std::function` agree up to round-off only, since the compiler may contract or reorder the inlined kernel;
- a larger difference with a `FluxBasedScheme` usually means a flux function that reads `data.cells`.

(reference-flux-based-kernels)=

## Flux kernels

### Contract

A flux kernel of a scheme of dimension `dim`, whose input field has `n_comp` components of type `T`, whose stencil has `S` cells and whose flux has `output_n_comp` components, is a type callable as `kernel(direction, values, h, flux)` on a `const` kernel:

| Argument | Type | Meaning |
| --- | --- | --- |
| `direction` | `flux_direction<d>` | the direction of the interface; it converts to `std::size_t`, so the kernel may take a `std::size_t` or a `flux_direction<d>` with `d` a template parameter |
| `values` | `const std::array<const T*, S>&` | for each stencil cell, in the order of the stencil, a pointer to its `n_comp` values |
| `h` | `double` | the length of the cells the flux is computed on |
| `flux` | `T*` | the `output_n_comp` components of the flux in the positive direction `d`; the kernel assigns all of them |

The concepts of `flux_kernel.hpp` check it:

| Concept or trait | True when |
| --- | --- |
| `flux_kernel<Kernel, T, S, dim>` | `Kernel` is invocable as above with `flux_direction<d>` for every `d < dim`, and has `prepare` in every direction or in none |
| `preparing_flux_kernel<Kernel, T, dim>` | `Kernel` has `prepare` in every direction |
| `detail::prepares_in_direction<Kernel, T, d>` | `kernel.prepare(flux_direction<d>{}, input, n_cells, buffer)` is valid |

A kernel whose `prepare` is callable in some directions only is not a flux kernel: `make_flux_based_scheme` does not take it, and `FluxKernelScheme` refuses it with a `static_assert`.

The {doc}`how-to <../howto/fv_scheme>` writes a kernel step by step; `docs/source/howto/snippet/fv_scheme/fv_flux_kernel.cpp` is a complete example with a kernel specialised for each direction.

(reference-flux-based-prepare)=

### `prepare()`

A kernel may also have `void prepare(direction, input, n_cells, buffer) const`, with `direction` taken the same way, `input` and `buffer` of type `const T*` and `T*`, and `n_cells` a `std::size_t`.
It writes, for each stored cell, the values the kernel reads instead of the input, such as the primitive variables of the conserved ones.
On the tables, the data flows like this:

```text
input    [cell 0: n_comp values][cell 1]...[cell n_cells - 1]     n_cells = cells and ghosts of the input
            |
            |  kernel.prepare(direction, input, n_cells, buffer), once per direction and call
            v
buffer   [cell 0: n_comp values][cell 1]...[cell n_cells - 1]     allocated uninitialised, n_cells * n_comp values
            |
            |  values[s] = buffer + (stencil[s] + ii) * n_comp
            v
kernel(direction, values, h, flux)  ->  output + (receiving_cell[side] + step) * output_n_comp
```

- The cell `i` is at `input + i * n_comp` and at `buffer + i * n_comp`.
- `n_cells` counts the ghosts: the stencil of an interface reads them, as the cells 8, 15 and 20 of the running example.
- `run_flux_rows` allocates the buffer with `std::make_unique_for_overwrite`: `prepare` must write every value of every cell, ghosts included.
- The buffer lives for the whole loop over the rows of the table, and is freed after it.
- The result for a cell must depend on that cell only, since the legacy path prepares cells one by one.

Where the kernel is called outside the table loop (the legacy traversal, the tables with fluxes at finer levels, an erased kernel called per interface), `detail::call_flux_kernel` prepares each stencil cell on its own, `prepare(direction, raw[s], 1, prepared[s])`, just before the call; with fluxes at finer levels, it prepares the predicted values.
So the tables prepare each stored cell once per direction, while the legacy traversal prepares each stencil cell at each interface it belongs to, `S` times per cell and direction for a line stencil.
For a costly `prepare`, such as a conversion to primitive variables, this is a large part of the gain of the tables.

### Bridges between flux functions and kernels

| Class | From | To | Used by |
| --- | --- | --- | --- |
| `FunctionFluxKernel<cfg>` | a `cons_flux_func` (held by pointer) | a flux kernel | the flux tables of a `NonLinear` `FluxBasedScheme` |
| `KernelFluxFunction<cfg, Kernel, d>` | a flux kernel, for the direction `d` | a callable with the signature of `flux_func` | the legacy traversal of a `FluxKernelScheme` |
| `make_cons_flux_function<cfg>(kernel, d)` | a flux kernel | a `cons_flux_func` | `FluxKernelScheme::to_flux_based_scheme()` |

`FunctionFluxKernel` copies the pointed values into a `StencilValues<cfg>`, calls the `std::function` and copies the `FluxValue<cfg>` out.
The `StencilData` it passes has `cell_length` set and `cells` default-constructed (see the warning in {ref}`reference-flux-based-fallback`).
Its `StencilCells<cfg>` is `thread_local`, built once per thread and not once per call, and its `operator()` is `SAMURAI_ALWAYS_INLINE`; it has no other state, so it may be called from several threads.

`KernelFluxFunction<cfg, Kernel, d>` copies the stencil values into arrays, calls `call_flux_kernel` with `flux_direction<d>` and writes the result as the conservative flux on side 0 and its opposite on side 1, as `flux_function_as_conservative()` does.

(reference-flux-based-compile-time-direction)=

### Where the direction becomes a compile-time constant

`detail::with_flux_direction<dim>(d, f)` turns the run-time `d` into a `flux_direction<d>` by a chain of `if` on `d`, once, and calls `f(flux_direction<d>{})`.

| Path | Where | How often |
| --- | --- | --- |
| tables, typed kernel | `detail::run_flux_rows` | once per table, before `prepare` and the loop |
| tables, erased kernel | the table function of `ErasedFluxKernel`, which calls `run_flux_rows` | once per table, after the indirect call |
| tables with fluxes at finer levels, any kernel | `detail::run_finer_flux_rows` | once per table |
| legacy traversal, `FluxKernelScheme` | `Explicit<FluxKernelScheme>::apply`, which builds a `KernelFluxFunction<cfg, Kernel, d>` | once per direction and call |
| `to_flux_based_scheme()` | `make_cons_flux_function`, which captures the `flux_direction` in its lambda | once, when the scheme is converted |
| erased kernel called per interface | the constructor of `ErasedFluxKernel`, one `point_function` per direction | once, when the kernel is erased |

The flux functions of a `FluxDefinition` take no direction, and `FunctionFluxKernel` ignores the one it receives.

(reference-flux-based-level-jumps)=

## Level jumps

```{diagram}
:svg: figures/flux_based_level_jump.svg

A level jump in direction 1, on a 2D mesh with two coarse cells (level 1) below four fine cells (level 2). The four fine interfaces form one row of 4 interfaces. The stencil of each reads a ghost at level 2 and a fine cell; side 0 gives the flux to the coarse cell below, side 1 to the fine cell above.
```

The flux of a level jump is computed at the finer level, once per fine interface.
On the figure, from the recorded table:

| Field | Value |
| --- | --- |
| `interface_count` | 4 |
| `stencil` | `{49, 57}`: the ghost below the first fine interface, the fine cell above it |
| `receiving_cell` | `{23, 57}` |
| `contribution_factor` | `{1, 4}`: `flux_h_factor(0.25, 0.5)` for the coarse cell, `flux_h_factor(0.25, 0.25)` for the fine one |
| `cell_length` | 0.25 |
| `mode` | `{coarse_even, consecutive}` |

The stencil cells (the ghosts 49 to 52 and the fine cells 57 to 60) and the receiving cells differ on the coarse side: the ghosts only provide values, and the flux goes to the coarse cells 23 and 24.
Two fine interfaces share one coarse cell, so the receiving cell of the coarse side moves by one every two interfaces:

| `ii` | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| `consecutive`: `ii` | 0 | 1 | 2 | 3 |
| `coarse_even`: `ii >> 1` | 0 | 0 | 1 | 1 |
| `coarse_odd`: `(ii + 1) >> 1` | 0 | 1 | 1 | 2 |

`coarse_even` is the row of the figure: the run of fine interfaces starts on the first child of a coarse cell.
`coarse_odd` is a run that starts on the second child, so its first interface is alone on its coarse cell: this happens when the interval starts at an odd index, for instance at the edge of an MPI subdomain.
The recorder picks the mode from the parity of the start of the interval when the interval has more than one interface; a row of one interface is `consecutive` on both sides, as row 3 of the running example.

**One row per interface.**
The step formulas assume that the cells of a run are stored at consecutive indices.
When they are not, for instance because the stencil cells of the interval lie in two intervals of the reference mesh, the recorder emits one row per interface instead.
Each such row has `interface_count = 1`, so `ii` is always 0 and every index it reads is the exact index of its cell, as recorded: the result is the same, at the cost of a larger table and a shorter inner loop.

## MPI and determinism

Each rank evaluates its own mesh, whose ghosts the ghost update has filled from the neighbour subdomains.
The legacy traversal and the recording visit the same interfaces, through the same interface iterators, including those between a cell of the subdomain and a cell of a neighbour subdomain, on the levels of `flux_levels`.
A flux table is recorded on each rank from its own mesh; the {doc}`entry tables reference <entry_tables>` describes what happens to the tables of a mesh when it is rebuilt or its neighbours are received again.
The report and the warning are per rank, as described in {ref}`reference-flux-based-fallback`.

| Path | Threads | Result |
| --- | --- | --- |
| `LinearHomogeneous` | `Run::Parallel`: OpenMP tasks over the intervals of interfaces; with more than one thread, each interval accumulates in local vectors, then adds them to the output with `omp atomic` | the order of the additions to a cell depends on the threads |
| `LinearHeterogeneous` | sequential | deterministic |
| `NonLinear`, legacy traversal | `Run::Parallel`: OpenMP tasks over the intervals; interior contributions added with `omp atomic`, boundary contributions without | the order of the additions to a cell depends on the threads |
| `NonLinear` and `FluxKernelScheme`, flux tables | the loop over the rows runs on the calling thread | deterministic, the same for any number of threads |

The rows come in the order of the legacy traversal, and each flux reaches its cells with the same factors.
So, without OpenMP, a `FluxBasedScheme` whose flux reads only the stencil values and `data.cell_length` gives the same result bit for bit with and without the tables.
A flux that reads `data.cells` does not: see the warning in {ref}`reference-flux-based-fallback`.

(reference-flux-based-costs)=

## Costs and trade-offs

- **The first call records.** The first evaluation of a direction on a mesh traverses the set expressions, as the legacy traversal does, and looks up the cells of each run in the reference mesh to build the rows.
- **The next calls reuse.** Until the cells change, every evaluation with the same key (another stage of a time step, another scheme with the same stencil) reads the indices and the factors and traverses no set expression.
- **Adaptation and load balancing drop the tables.** The mesh drops them when its cells change; the first call after records again. A mesh adapted at every time step pays one recording per step and per key.
- **`SAMURAI_ENTRY_TABLES=0`** keeps the tables path, but records a table at each call and drops it after: the result is the same, the cost of a recording is paid each time.
- **Storage.** A table holds one `FluxRow<S>` per row, 72 bytes for `S = 2` and 88 for `S = 4`; a row covers `interface_count` interfaces, so the size follows the number of rows, which is about the number of intervals of interfaces, not the number of interfaces. A table with fluxes at finer levels holds a `FinerFluxRow<S>` per row, 128 bytes for `S = 6`, and in its pool the first cell of each row of the box of each row whose values are predicted, `box_rows()` indices; each setting of `finer_level_flux()` has its own table.
- **Fluxes at finer levels.** The tables save the traversal and the lookup of the box rows, which the legacy traversal does once per interval; the prediction and the $2^{(\text{dim}-1)\,\delta_l}$ fine fluxes of each interface are computed at each call on both paths, and dominate when `delta_l` is large.
- **One thread.** The table loop runs on the calling thread, while the legacy traversal runs OpenMP tasks: with several threads, the legacy traversal may be faster.
- **`prepare`.** A kernel that prepares its values gains the most, since the tables prepare each stored cell once per direction instead of at each interface (see {ref}`reference-flux-based-prepare`).

(reference-flux-based-design)=

## Appendix: headers

| Header | Role | Main entities |
| --- | --- | --- |
| `flux_definition.hpp` | what the user gives: the configuration, the stencil and the flux function of each direction | `FluxConfig`, `NormalFluxDefinitionBase`, `NormalFluxDefinition`, `FluxDefinition`, `StencilData`, `FluxValue`, `FluxValuePair`, `FluxStencilCoeffs` |
| `flux_h_factor.hpp` | the factor that turns a flux into the contribution to a cell | `detail::flux_h_factor` |
| `flux_levels.hpp` | the levels the interfaces of a subdomain lie on | `detail::FluxLevels`, `detail::flux_levels` |
| `conservative_flux_settings.hpp` | the settings shared by the scheme classes, and the report of the flux tables | `BoundaryFluxSettings`, `NonLinearFluxSettings`, `FluxTablesFallback`, `FluxTablesReport`, `copy_flux_settings` |
| `flux_based_scheme.hpp` | the primary template of the scheme, its common base and its factory | `FluxBasedScheme`, `FluxBasedSchemeBase`, `make_flux_based_scheme(flux_definition)`, `is_FluxBasedScheme` |
| `flux_based_scheme__lin_hom.hpp`, `flux_based_scheme__lin_het.hpp` | the linear families: coefficients per interface | `FluxBasedScheme` for `LinearHomogeneous` and `LinearHeterogeneous` |
| `flux_based_scheme__nonlin.hpp` | the non-linear family: the legacy traversal, the fluxes at finer levels, the Jacobian | `FluxBasedScheme` for `NonLinear`, `detail::get_dest_level` |
| `finer_level_prediction.hpp` | the prediction of the stencil values of the fluxes at finer levels, shared by the legacy traversal and the flux tables | `detail::FinerLevelBox`, `detail::FinerLevelPrediction`, `detail::FineStencilValues`, `detail::evaluate_and_sum_fine_fluxes`, `detail::PredictionMatrix1D`, `detail::prediction_matrix_1d`, `detail::finer_level_delta` |
| `explicit_flux_based_scheme__lin_hom.hpp`, `explicit_flux_based_scheme__lin_het.hpp`, `explicit_flux_based_scheme__nonlin.hpp` | the explicit application of each family | `Explicit<FluxBasedScheme<cfg, bdry_cfg>>` |
| `flux_rows.hpp` | the formats of the flux tables, their keys and their access | `detail::FluxRow`, `detail::ReceivingCellMode`, `detail::FluxRowsKey`, `detail::make_flux_rows_key`, `detail::FinerFluxRow`, `detail::FinerFluxRowsKey`, `detail::make_finer_flux_rows_key`, `detail::with_flux_rows` |
| `flux_rows_recorder.hpp` | the recording of the flux tables, included at the end of `flux_rows.hpp` | `detail::record_flux_rows`, `detail::FluxRowsKey::produce`, `detail::FinerFluxRowsKey::produce` |
| `flux_kernel.hpp` | the contract of a flux kernel and the loop over the rows of a table | `flux_direction`, `flux_kernel`, `preparing_flux_kernel`, `detail::run_flux_rows`, `detail::apply_flux_rows`, `detail::dispatch_flux_rows`, `detail::call_flux_kernel`, `detail::run_finer_flux_rows`, `detail::apply_finer_flux_rows` |
| `flux_function_kernel.hpp` | the bridges between flux functions and flux kernels, and the conditions of the tables | `FunctionFluxKernel`, `KernelFluxFunction`, `detail::flux_tables_fallback`, `detail::make_flux_tables_report`, `detail::apply_flux_tables`, `detail::finer_level_predictions` |
| `flux_kernel_scheme.hpp` | the scheme of a flux kernel and its factory | `FluxKernelScheme`, `make_flux_based_scheme(kernel, flux_definition)`, `make_cons_flux_function` |
| `explicit_flux_kernel_scheme.hpp` | the explicit application of a scheme with a kernel | `Explicit<FluxKernelScheme<cfg, bdry_cfg, Kernel>>` |
| `flux_kernel_algebra.hpp` | the algebra of the schemes with a kernel | `ScaledFluxKernel`, `SumFluxKernel`, `ErasedFluxKernel`, `erase_flux_kernel`, `operator*`, `operator+`, `operator-` |
| `algebraic_operators.hpp` | the algebra of `FluxBasedScheme` | `operator*`, `operator+`, `operator-` |

Users include `samurai/schemes/fv.hpp`, which includes the three `explicit_flux_based_scheme__*.hpp` headers, `explicit_flux_kernel_scheme.hpp`, `flux_kernel_scheme.hpp` and `flux_kernel_algebra.hpp`; `algebraic_operators.hpp` comes through `schemes/fv/scheme_operators.hpp`.
The built-in schemes of `schemes/fv/operators/` include the scheme header of their family only, and the PETSc assembly (`petsc/fv/flux_based_scheme_assembly.hpp`) includes `flux_based_scheme.hpp`.

The headers depend on these headers outside the directory:

| Header | Used for |
| --- | --- |
| `schemes/fv/FV_scheme.hpp` | `FVScheme`, the base of every scheme: name, boundary conditions, ghost update, `scheme(u)` |
| `schemes/fv/explicit_FV_scheme.hpp`, `schemes/explicit_scheme.hpp` | `ExplicitFVScheme`, the base of every `Explicit<...>`, and `make_explicit` |
| `interface.hpp` | the interface iterators: `for_each_interior_interface__same_level`, `__level_jump_direction`, `__level_jump_opposite_direction`, `for_each_boundary_interface__direction`, `__opposite_direction` |
| `tables/entry_table.hpp` | the store of the mesh that keeps the flux tables (see {doc}`entry_tables`) |
| `schemes/fv/scaled_scheme_name.hpp` | `detail::scaled_scheme_name`, the name of `scalar * scheme` |

### Vocabulary

Interface
: The face between two cells, in one direction. An interior interface has a cell on each side; a boundary interface has a cell on one side and the outside of the domain on the other.

Side
: Side 0 of an interface is the cell before it in the direction `d`, side 1 the cell after it (see {ref}`reference-flux-based-equation`).

Computational stencil
: The `stencil_size` cells the flux of an interface reads, given by `NormalFluxDefinitionBase::stencil`. Its cells `stencil_size / 2 - 1` and `stencil_size / 2` are the two cells of the interface at the level of the computation; at a level jump, one of them at least is a ghost.

Family
: The scheme type, `cfg::scheme_type`: `LinearHomogeneous`, `LinearHeterogeneous` or `NonLinear`. Each family has its own specialization of `FluxBasedScheme` and of its `Explicit`.

Legacy traversal
: The evaluation of a direction that traverses the set expressions of the interfaces at each call, through the interface iterators of `interface.hpp`. Every family has one.

Flux table, flux row
: The interfaces of one direction of a mesh, recorded once per key as runs of consecutive interfaces given by storage indices (`detail::FluxRow`). A flux table is an entry table of the mesh. Only conservative non-linear schemes read them.

Flux kernel
: The flux of one interface as a functor whose type is known at compile time, called on pointers to the values of the stencil cells. It is the flux of a `FluxKernelScheme`.

Fallback
: A direction that asks for the flux tables and runs the legacy traversal instead, for one of the reasons of `FluxTablesFallback`.

(reference-flux-based-definition)=

## Appendix: flux definition

`FluxConfig<scheme_type, stencil_size, output_field_t, input_field_t, parameter_field_t>` carries the static configuration of a scheme; the {doc}`finite volume schemes reference <finite_volume_schemes>` lists its members.

`FluxDefinition<cfg>` holds one `NormalFluxDefinition<cfg>` per positive Cartesian direction, read and written as `flux_definition[d]`.
Each one inherits `direction` (a `DirectionVector<dim>`) and `stencil` (a `StencilAnalyzer<stencil_size, dim>`) from `NormalFluxDefinitionBase<cfg>`.
The constructor sets, in each direction `d`, the unit vector along `d` and the line stencil along `d` whose first offset is `-static_cast<int>(stencil_size) / 2 + 1`: `{0, 1}` for 2 cells, `{-1, 0, 1, 2}` for 4, `{-2, ..., 3}` for 6.
`FluxDefinition(flux)` also sets the same `cons_flux_function` in every direction.

The members of `NormalFluxDefinition<cfg>` depend on the family:

| Family | Members | Flux function signature |
| --- | --- | --- |
| `LinearHomogeneous` | `cons_flux_function` | `void(FluxStencilCoeffs<cfg>&, double h)` |
| `LinearHeterogeneous` | `cons_flux_function` | `void(FluxStencilCoeffs<cfg>&, const StencilData<cfg>&)` |
| `NonLinear` | `cons_flux_function`, `flux_function`, `cons_jacobian_function`, `jacobian_function` | `void(FluxValue<cfg>&, const StencilData<cfg>&, const StencilValues<cfg>&)` for `cons_flux_function`; `FluxValuePair<cfg>&` in place of `FluxValue<cfg>&` for `flux_function` |

All of them are `std::function`.
A `NonLinear` definition with `flux_function` set is non-conservative: the flux function gives the contribution to side 0 and to side 1 itself, and the direction never runs on the tables.
`flux_function_as_conservative()` builds a `flux_func` that calls `cons_flux_function` and sets `fluxes[1] = -fluxes[0]`, and `jacobian_function_as_conservative()` does the same for the Jacobian.

`StencilData<cfg>` is what a flux function receives besides the values: `cells`, a reference to the `StencilCells<cfg>` of the computational stencil (default-constructed on the tables), and `cell_length`, the length of the cells the flux is computed on.

(reference-flux-based-schemes)=

## Appendix: scheme classes and settings

### `FluxBasedScheme`

`FluxBasedScheme<cfg, bdry_cfg, check>` is empty in its primary template; one partial specialization per family derives from `FluxBasedSchemeBase<cfg, bdry_cfg>`.
`FluxBasedSchemeBase` derives from `FVScheme<FluxBasedScheme<cfg, bdry_cfg>, cfg, bdry_cfg>`, which gives the name, the boundary conditions, the parameter field and the application `scheme(u)`, and from `BoundaryFluxSettings`.
It holds the `FluxDefinition<cfg>` (a copy, so the scheme can outlive the definition it was built from) and provides:

- `flux_definition()`, const and non-const;
- `h_factor(h_face, h_cell)`, static, which forwards to `detail::flux_h_factor`;
- `for_each_interior_interface_group<run_type, get_type, include_periodic>(d, mesh, [min_level, max_level,] on_group)`, which calls `on_group(h_face, left_factor, right_factor, for_each_interface)` for the interfaces of the same level, then for the level jumps with the coarse cell on side 0, then on side 1, level by level; the linear families and the non-linear assembly visit their interfaces through it;
- `for_each_interior_interface_and_coeffs(field, apply_coeffs)`, which calls the overload of the derived class for each direction.

What each specialization adds:

| Family | Settings | Explicit application | Implicit assembly |
| --- | --- | --- | --- |
| `LinearHomogeneous` | `BoundaryFluxSettings` | coefficients computed once per group of interfaces | `for_each_interior_interface_and_coeffs`, `for_each_boundary_interface_and_coeffs` |
| `LinearHeterogeneous` | `BoundaryFluxSettings` | coefficients computed per interface, cell by cell (`Get::Cells`) | the same |
| `NonLinear` | `BoundaryFluxSettings`, `NonLinearFluxSettings` | legacy traversal (`for_each_interior_interface_with`, `for_each_boundary_interface_with`) or flux tables | the same, from the Jacobian function |

The `NonLinear` specialization also has:

- `applied_flux_function(d)`: `flux_function` if it is set, otherwise `flux_function_as_conservative()`, empty if neither is set;
- `for_each_interior_interface(d, field, apply_contrib)` and `for_each_boundary_interface(d, field, apply_contrib)`, which call the `_with` versions below with `applied_flux_function(d)` and do nothing when it is empty;
- `for_each_interior_interface_with<run_type, enable_finer_level_flux>(d, field, flux_function, apply_contrib)` and `for_each_boundary_interface_with<...>(...)`, the legacy traversal with any callable of the signature of `flux_func` as the flux function, which is how a scheme with a kernel calls its kernel without a `std::function`;
- `flux_value_cmpnent(flux_value, i)`, the component `i` of a flux value, or the value itself for a scalar output field.

`is_FluxBasedScheme_v<Scheme>` is true for `FluxBasedScheme` and the classes derived from it; it selects the PETSc `Assembly` of flux-based schemes.

### `FluxKernelScheme`

`FluxKernelScheme<cfg, bdry_cfg, Kernel>` is a non-linear conservative scheme whose flux is a flux kernel of type `Kernel` (see {ref}`reference-flux-based-kernels`).
It is a class of its own, not a specialization of `FluxBasedScheme`: it derives from `FVScheme<FluxKernelScheme<...>, cfg, bdry_cfg>`, `BoundaryFluxSettings` and `NonLinearFluxSettings`, and holds the kernel and a `FluxDefinition<cfg>` whose `direction` and `stencil` it reads and whose flux functions it ignores.

Its `static_assert`s require `cfg::scheme_type == SchemeType::NonLinear`, a type `Kernel` that satisfies `flux_kernel`, fields stored in xtensor containers of one value type (`detail::flux_tables_supported<cfg>()`), and no parameter field.

| Member | Effect |
| --- | --- |
| `kernel()` | the kernel |
| `flux_definition()` | the direction and the stencil of each direction |
| `to_flux_based_scheme()` | a `FluxBasedScheme` with the same geometry and settings, whose `cons_flux_function` calls the kernel through a `std::function` (`make_cons_flux_function`); the scheme itself never uses it |
| `copy_settings_from(other)` | `copy_flux_settings(*this, other)` from a scheme with another kernel |

It has no Jacobian and no `Assembly`: it is applied explicitly only; to assemble it, convert it with `to_flux_based_scheme()` and set a Jacobian function.

### Settings

`BoundaryFluxSettings` holds one flag, `include_boundary_fluxes()`, `true` by default: whether the boundary interfaces of the domain contribute.

`NonLinearFluxSettings<dim, stencil_size>` holds the settings of the non-linear conservative schemes, `FluxBasedScheme` and `FluxKernelScheme`:

| Member | Effect |
| --- | --- |
| `use_flux_tables(bool use = true)`, `flux_tables_requested()` | ask for the flux tables; `false` by default for a `FluxBasedScheme`, `true` for a `FluxKernelScheme`. **For a `FluxBasedScheme`, the flux function then gets default-constructed `data.cells`, and nothing detects a function that reads them** (see the warning in {ref}`reference-flux-based-fallback`) |
| `finer_level_flux()`, const and non-const | the level the fluxes are computed at: `0` at the level of the interface, `k > 0` at `k` levels finer (at most the max level of the mesh), `-1` at the max level; starts from `args::finer_level_flux`, the option `--finer-level-flux`; not `0` reads the tables of {ref}`reference-flux-based-finer-level-tables`, or sends the direction to the legacy traversal (reasons `finer_level_flux` and `prediction_beyond_ghosts`) |
| `enable_finer_level_flux()` | `finer_level_flux() != 0` |
| `enable_max_level_flux(bool)`, `enable_max_level_flux()` | set `finer_level_flux()` to `-1` or `0`, and test for `-1`; the setter prints the warning of large stencils (see {ref}`reference-flux-based-errors`) |
| `flux_tables_report(d)` | the `FluxTablesReport` of the last call of the direction `d`, on this rank |
| `warn_on_flux_tables_fallback(bool warn = true)`, `warns_on_flux_tables_fallback()` | print the reason of a fallback on the standard error |
| `record_flux_tables_report(d, report, name)` | called by the explicit application of each direction: stores the report, and prints the warning the first time a direction falls back, and again when its reason changes |
| `copy_nonlinear_settings_from(other)` | takes `finer_level_flux`, the request for the tables and the warning flag of another scheme |

`copy_flux_settings(destination, source)` copies the name, `is_symmetric`, `is_spd`, `include_boundary_fluxes` and the settings above between two schemes of either class, in either direction; it does not copy the boundary conditions or the flux definition.

### Factories

| Function | Header | Returns |
| --- | --- | --- |
| `make_flux_based_scheme(const FluxDefinition<cfg>&)` | `flux_based_scheme.hpp` | `FluxBasedScheme<cfg, BoundaryConfigFV<cfg::stencil_size / 2>>` |
| `make_flux_based_scheme<cfg>(const Kernel&, const FluxDefinition<cfg>& = FluxDefinition<cfg>())` | `flux_kernel_scheme.hpp` | `FluxKernelScheme<cfg, BoundaryConfigFV<cfg::stencil_size / 2>, Kernel>`; takes part in overload resolution only for a `NonLinear` `cfg` and a `Kernel` that satisfies `flux_kernel` |
| `erase_flux_kernel(scheme)` | `flux_kernel_algebra.hpp` | the same scheme with an `ErasedFluxKernel` |

`make_divergence(flux_definition)`, in `schemes/fv/operators/flux_divergence.hpp`, calls the first one.

(reference-flux-based-algebra)=

## Appendix: algebra

### Schemes with a kernel

`flux_kernel_algebra.hpp` builds a new `FluxKernelScheme` around a new kernel, with the flux definition and the settings of the operand (`copy_settings_from`):

| Expression | Kernel | Name | Symmetry |
| --- | --- | --- | --- |
| `scalar * scheme` | `ScaledFluxKernel<Kernel, output_n_comp>`: the kernel, then each component times `scalar`; forwards `prepare` in the directions where the kernel has it | `detail::scaled_scheme_name(scalar, name)`: `"2 * name"` for an integer, `"2.5e+00 * name"` otherwise | `is_spd` kept unless `scalar` is 0 |
| `-scheme` | `(-1) * scheme` | `"-1 * name"` | the same |
| `scheme1 + scheme2` | `SumFluxKernel<Kernel1, Kernel2, output_n_comp>`: both kernels on the same values, summed | `"name1 + name2"` | `is_symmetric` and `is_spd` if both are |
| `erase_flux_kernel(scheme)` | `ErasedFluxKernel<dim, S, n_comp, output_n_comp, T>` | unchanged | unchanged |

The scaled and summed kernels pass their direction on as they receive it, so a kernel specialised for each direction stays specialised.

Restrictions of `scheme1 + scheme2`:

- the two schemes have the same `cfg` and `bdry_cfg`;
- neither kernel prepares its values (`static_assert`), since they would need one buffer each;
- the two schemes have the same direction and stencil in every direction (`detail::check_same_flux_geometry`, which compares the stencil offsets through `make_flux_rows_key`), and the same `include_boundary_fluxes()` and `finer_level_flux()` (`detail::check_same_flux_settings`); otherwise it throws `std::invalid_argument`, since the sum reads the cells of one stencil and has one value of each setting.

`ErasedFluxKernel` hides the type of a kernel behind two kinds of `std::function`:

- a table function, which runs `run_flux_rows` with the typed kernel: `dispatch_flux_rows` calls it through `run`, so a table costs one indirect call and the loop keeps the inlined kernel;
- one point function per direction, built with its `flux_direction`, which `operator()` calls for one interface, preparing the values itself with `call_flux_kernel`.

`ErasedFluxKernel` has no `prepare`: the typed kernel inside prepares its values on both paths.
`ScaledFluxKernel` and `SumFluxKernel` have no `run`, so the table loop of `scalar * erase_flux_kernel(s)`, or of a sum with an erased kernel, calls the erased kernel per interface through its point function and prepares the values cell by cell: erase the kernel after composing it.

### Schemes made from a flux definition

`algebraic_operators.hpp` combines the flux functions of two `FluxBasedScheme` of the same `cfg` and `bdry_cfg`, direction by direction:

| Expression | Effect |
| --- | --- |
| `scalar * scheme` | a copy of the scheme whose flux functions (and, for `NonLinear`, Jacobian functions) multiply their result by `scalar`; with `scalar == 1` the functions are kept; the name comes from `detail::scaled_scheme_name` |
| `-scheme` | `(-1) * scheme` |
| `scheme1 + scheme2` | linear families: a copy of `scheme1` whose flux function calls both and adds the results, named `"name1 + name2"`; `NonLinear`: does not compile, see below |

`scheme1 + scheme2` does not compile for two `NonLinear` `FluxBasedScheme` of the same configuration: `operator+` assigns `cons_flux_function`, `flux_function`, `cons_jacobian_function` and `jacobian_function` on the scheme instead of on its flux definition.
Add them through `make_operator_sum`, or write them as schemes with a kernel.

The copy keeps the settings of the operand, including `use_flux_tables()` and `finer_level_flux()`.
Two schemes of different configurations, or a flux-based and a cell-based scheme, are added through `make_operator_sum` in `schemes/fv/scheme_operators.hpp`, whose `Explicit` applies each scheme in turn; a `FluxKernelScheme` can be one of its terms.

(reference-flux-based-assembly)=

## Appendix: implicit assembly

The PETSc `Assembly` of a `FluxBasedScheme` (`petsc/fv/flux_based_scheme_assembly.hpp`) reads the scheme through two members of each family, which visit the interfaces with the legacy iterators and never with the flux tables:

| Member | Linear families | `NonLinear` |
| --- | --- | --- |
| `for_each_interior_interface_and_coeffs(field, apply_coeffs)` | `apply_coeffs(interface_cells, stencil_cells, left_coeffs, right_coeffs)` with the coefficients of the flux function times the factors | the same with the Jacobian of `jacobian_function`, or of `cons_jacobian_function` through `jacobian_function_as_conservative()`; throws `std::runtime_error` when there is neither |
| `for_each_boundary_interface_and_coeffs(field, apply_coeffs)` | `apply_coeffs(cell, stencil_cells, coeffs)` | the same |

The `NonLinear` version of `for_each_interior_interface_and_coeffs` visits the levels from `cells.min_level()` to `cells.max_level()` of the mesh, the linear ones the levels of `FluxBasedSchemeBase::for_each_interior_interface_group`.
The assembly calls it with `include_periodic = false`.
A `FluxKernelScheme` has no `Assembly`.

(reference-flux-based-errors)=

## Appendix: errors

| Situation | Behavior |
| --- | --- |
| `cfg::stencil_size` larger than `max_stencil_size()` of the mesh, through `scheme(u)` or `scheme.apply(output, u)` | `std::invalid_argument`, see the {doc}`finite volume schemes reference <finite_volume_schemes>` |
| fluxes at finer levels on a `NonLinear` scheme with an odd stencil size, unless the prediction stencil radius is 0 and the stencil has at most 4 cells | `std::runtime_error` naming the scheme and its stencil size |
| a flux table that needs a cell the reference mesh does not have | `std::runtime_error("The flux table of a scheme needs a cell that is not in the mesh.")` |
| a flux table with fluxes at finer levels whose interface reads a row of its box that is not stored consecutively | `std::runtime_error("The flux table of a scheme needs a row of cells that is not stored consecutively.")` |
| a kernel not callable in every direction, or with `prepare` in some directions only | `make_flux_based_scheme(kernel)` is not viable; `FluxKernelScheme` fails a `static_assert` |
| a `FluxKernelScheme` with a parameter field, or with fields outside xtensor containers | `static_assert` |
| `scheme1 + scheme2` of two schemes with a kernel that prepares its values | `static_assert` |
| `scheme1 + scheme2` of two schemes with a kernel that differ in a direction, a stencil, `include_boundary_fluxes()` or `finer_level_flux()` | `std::invalid_argument` |
| `scheme1 + scheme2` of two `NonLinear` `FluxBasedScheme` | compilation error |
| the Jacobian of a `NonLinear` scheme without Jacobian function, at assembly | `std::runtime_error`, see the {doc}`finite volume schemes reference <finite_volume_schemes>` |
| a stencil larger than 4 cells in 2D or 3D with fluxes at finer levels and without `--refine-boundary` | a warning, printed by `make_flux_based_scheme(flux_definition)` and by `enable_max_level_flux(true)` |
| a direction that asks for the tables and falls back, with `warn_on_flux_tables_fallback()` | a warning on the standard error, once per direction and reason, on each rank |
| a `FluxBasedScheme` on the tables whose flux function reads `data.cells` | none: wrong values, not detected |

(reference-flux-based-tests)=

## Appendix: tests

| File | What it checks |
| --- | --- |
| `tests/test_flux_tables.cpp` | the flux tables against the legacy traversal on meshes with level jumps in both orientations and both directions, boundaries, a domain with a hole, a stencil of 4 cells, 3D, and periodic directions in 1D, 2D and 3D on uniform meshes and on meshes with level jumps across the periodic boundary; `flux_row_step`; the key; the conditions of use; the tables kept by the mesh; the decision per direction and the report |
| `tests/test_flux_tables_bc.cpp` | the tables, with a `std::function` and with a kernel, against the legacy traversal, on a vector field with Dirichlet and Neumann conditions on an adapted mesh, with and without the boundary fluxes |
| `tests/test_flux_kernel_scheme.cpp` | the schemes with a kernel against the same flux as a `std::function`; the algebra, `make_operator_sum` and type erasure; `prepare`; the direction known at compile time; the fallbacks, the report and the warning; the settings shared with `FluxBasedScheme`; fluxes at the max level; the restrictions of a sum |
| `tests/test_flux_tables_finer_level.cpp`, `_3d.cpp`, `_weno5.cpp` | the tables with fluxes at finer levels against the legacy traversal, at the max level and a fixed number of levels finer, in 1D, 2D and 3D, on scalar and vector fields, with level jumps, periodic directions with level jumps across the periodic boundary, a domain with a hole and WENO5 with Dirichlet conditions; a kernel that prepares its values; copied values, odd stencils included; a uniform mesh, where every row has `delta_l` 0; the key, the box rows each row holds in the pool, the geometry of the boxes, the predictions built once per evaluation, the report and its reasons, the tables kept by the mesh |
| `tests/test_flux_based_nonlin.cpp` | `NonLinear` schemes with an odd stencil size, and the fluxes at the max level |
| `tests/test_flux_based_nonlin_prediction.cpp`, `_3d.cpp` | the stencil values that the legacy traversal predicts for the fluxes at finer levels, against `portion` (shared code in `tests/flux_based_nonlin_prediction.hpp`) |
| `tests/mpi/test_flux_tables_periodic.cpp` | the flux tables against the legacy traversal in periodic directions with MPI neighbours, on 2, 3 and 4 processes, in 2D and 3D |
| `tests/flux_table_test_utils.hpp` | what the tests share: a non-linear flux as a function and as a kernel, the meshes with level jumps, periodic or not, `expect_same_as_legacy` |
| `benchmark/benchmark_flux_tables_finer_level.cpp` | the size and the recording time of the tables with fluxes at finer levels of a 3D mesh, for a stencil of 6 cells and prediction radii 0 to 2; one evaluation with a kernel or a `std::function`, from the tables or the traversal, at `finer_level_flux()` 0, 1 and -1; the rows of `delta_l` 0 against the plain rows on a uniform mesh |

A comparison of the tables with the legacy traversal is bit for bit without OpenMP and to a round-off tolerance with OpenMP (`expect_same_as_legacy`); a comparison of a kernel with a `std::function` is to a relative tolerance.

(reference-flux-based-limits)=

## Appendix: known limits

Each limit is also stated where its feature is described.

- **Conservative non-linear schemes only.** The linear families and the non-conservative flux functions always run the legacy traversal, and so do the fluxes at finer levels with an odd stencil whose values are predicted or a prediction box beyond the ghosts ({ref}`reference-flux-based-fallback`).
- **Empty cells with a `std::function`.** A `FluxBasedScheme` that asks for the tables calls its flux function with default-constructed `data.cells`; nothing detects a flux function that reads them ({ref}`reference-flux-based-fallback`).
- **One thread on the tables.** The table loop does not use OpenMP ({ref}`reference-flux-based-costs`).
- **Algebra around an erased kernel.** Composing an erased kernel calls it per interface; erase after composing ({ref}`reference-flux-based-algebra`).
- **Sum of two non-linear `FluxBasedScheme` of the same configuration.** Does not compile ({ref}`reference-flux-based-algebra`).
- **No implicit assembly for a kernel.** A `FluxKernelScheme` has no Jacobian ({ref}`reference-flux-based-schemes`).
- **The legacy adapter is rebuilt at each call.** It belongs to the `Explicit` that `scheme(u)` builds at each call ({ref}`reference-flux-based-evaluation`).
