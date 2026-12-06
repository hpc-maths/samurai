# Flux-based scheme internals

A flux-based scheme computes, for each Cartesian direction, the flux through every interface between two cells, and adds it to the cells on both sides.
The code that does it lives in `include/samurai/schemes/fv/flux_based/`.
This page describes how its headers fit together: the flux definition, the scheme classes and their settings, the two ways a direction is evaluated (the traversal of the interfaces and the flux tables), the flux kernels and the algebra of the schemes.
It is written for contributors who change these headers and for users who want to know what a call to `scheme(u)` does; to write a scheme, see the {doc}`how-to <../howto/fv_scheme>`, and for the user-facing types and the built-in schemes, the {doc}`finite volume schemes reference <finite_volume_schemes>`.

The page has one section per part of the implementation:

- {ref}`reference-flux-based-design` gives the layers, the headers and the vocabulary;
- {ref}`reference-flux-based-definition` describes `FluxDefinition` and the factor that turns a flux into a contribution;
- {ref}`reference-flux-based-schemes` describes the scheme classes, their settings and their factories;
- {ref}`reference-flux-based-evaluation` follows one evaluation, `scheme(u)`, for each family and each path;
- {ref}`reference-flux-based-tables` describes the flux tables: their rows, their key, their recording and their loop;
- {ref}`reference-flux-based-kernels` states the contract of a flux kernel and describes the bridges to the flux functions;
- {ref}`reference-flux-based-algebra` describes `scalar * scheme`, `-scheme` and `scheme1 + scheme2`;
- {ref}`reference-flux-based-assembly` lists what the implicit assembly reads;
- {ref}`reference-flux-based-errors`, {ref}`reference-flux-based-tests` and {ref}`reference-flux-based-limits` list the errors, the tests and the known limits.

All the names below are in the namespace `samurai`, or `samurai::detail` where the text says `detail::`.

(reference-flux-based-design)=

## Design

### Layers

The headers form five layers.
A header includes headers of its own layer or of the layers below it, never of a layer above.

```{diagram}
:svg: figures/flux_based_layers.svg

The headers of `schemes/fv/flux_based/`, from the explicit application (top) to the definitions and settings (bottom). A `*` stands for the three families `lin_hom`, `lin_het` and `nonlin`. The legacy traversal reads the interfaces through `interface.hpp`, the flux tables (blue) are entry tables of the mesh.
```

| Header | Role | Main entities |
| --- | --- | --- |
| `flux_definition.hpp` | what the user gives: the configuration, the stencil and the flux function of each direction | `FluxConfig`, `NormalFluxDefinitionBase`, `NormalFluxDefinition`, `FluxDefinition`, `StencilData`, `FluxValue`, `FluxValuePair`, `FluxStencilCoeffs` |
| `flux_h_factor.hpp` | the factor that turns a flux into the contribution to a cell | `detail::flux_h_factor` |
| `flux_levels.hpp` | the levels the interfaces of a subdomain lie on | `detail::FluxLevels`, `detail::flux_levels` |
| `conservative_flux_settings.hpp` | the settings shared by the scheme classes, and the report of the flux tables | `BoundaryFluxSettings`, `NonLinearFluxSettings`, `FluxTablesFallback`, `FluxTablesReport`, `copy_flux_settings` |
| `flux_based_scheme.hpp` | the primary template of the scheme, its common base and its factory | `FluxBasedScheme`, `FluxBasedSchemeBase`, `make_flux_based_scheme(flux_definition)`, `is_FluxBasedScheme` |
| `flux_based_scheme__lin_hom.hpp`, `flux_based_scheme__lin_het.hpp` | the linear families: coefficients per interface | `FluxBasedScheme` for `LinearHomogeneous` and `LinearHeterogeneous` |
| `flux_based_scheme__nonlin.hpp` | the non-linear family: the legacy traversal, the fluxes at finer levels, the Jacobian | `FluxBasedScheme` for `NonLinear`, `detail::get_dest_level` |
| `explicit_flux_based_scheme__lin_hom.hpp`, `explicit_flux_based_scheme__lin_het.hpp`, `explicit_flux_based_scheme__nonlin.hpp` | the explicit application of each family | `Explicit<FluxBasedScheme<cfg, bdry_cfg>>` |
| `flux_rows.hpp` | the format of a flux table, its key and its access | `detail::FluxRow`, `detail::ReceivingCellMode`, `detail::FluxRowsKey`, `detail::make_flux_rows_key`, `detail::with_flux_rows` |
| `flux_rows_recorder.hpp` | the recording of a flux table, included at the end of `flux_rows.hpp` | `detail::FluxRowsKey::produce` |
| `flux_kernel.hpp` | the contract of a flux kernel and the loop over the rows of a table | `flux_direction`, `flux_kernel`, `preparing_flux_kernel`, `detail::run_flux_rows`, `detail::apply_flux_rows`, `detail::dispatch_flux_rows`, `detail::call_flux_kernel` |
| `flux_function_kernel.hpp` | the bridges between flux functions and flux kernels, and the conditions of the tables | `FunctionFluxKernel`, `KernelFluxFunction`, `detail::flux_tables_fallback`, `detail::make_flux_tables_report`, `detail::apply_flux_tables` |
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
: Side 0 of an interface is the cell before it in the direction `d`, side 1 the cell after it. The flux of an interface is the flux in the positive direction `d`; a conservative flux is added to side 0 and subtracted from side 1.

Computational stencil
: The `stencil_size` cells the flux of an interface reads, given by `NormalFluxDefinitionBase::stencil`. Its cells `stencil_size / 2 - 1` and `stencil_size / 2` are the two cells of the interface at the level of the computation; at a level jump, one of them at least is a ghost.

Family
: The scheme type, `cfg::scheme_type`: `LinearHomogeneous`, `LinearHeterogeneous` or `NonLinear`. Each family has its own specialization of `FluxBasedScheme` and of its `Explicit`.

Legacy traversal
: The evaluation of a direction that traverses the set expressions of the interfaces at each application, through the interface iterators of `interface.hpp`. Every family has one.

Flux table, flux row
: The interfaces of one direction of a mesh, recorded once as runs of consecutive interfaces given by storage indices (`detail::FluxRow`). A flux table is an entry table of the mesh. Only conservative non-linear schemes read them.

Flux kernel
: The flux of one interface as a functor whose type is known at compile time, called on pointers to the values of the stencil cells. It is the flux of a `FluxKernelScheme`.

Fallback
: A direction that asks for the flux tables and runs the legacy traversal instead, for one of the reasons of `FluxTablesFallback`.

(reference-flux-based-definition)=

## Flux definition

### `FluxConfig` and `FluxDefinition`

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
A `NonLinear` definition with `flux_function` set is non-conservative: the flux function gives the contribution to side 0 and to side 1 itself.
`flux_function_as_conservative()` builds a `flux_func` that calls `cons_flux_function` and sets `fluxes[1] = -fluxes[0]`, and `jacobian_function_as_conservative()` does the same for the Jacobian.

`StencilData<cfg>` is what a flux function receives besides the values: `cells`, a reference to the `StencilCells<cfg>` of the computational stencil, and `cell_length`, the length of the cells the flux is computed on.

### Contribution factor

`detail::flux_h_factor<dim>(h_face, h_cell)` returns $h_\text{face}^{\,d-1} / h_\text{cell}^{\,d}$, $d$ being the dimension: the measure of the face over the measure of the cell.
A flux through an interface reaches each of its two cells multiplied by the factor of that cell.
Every path computes it the same way; `FluxBasedSchemeBase::h_factor` forwards to it.

| Interfaces | `h_face` | Factor on side 0 | Factor on side 1 |
| --- | --- | --- | --- |
| same level $l$ | $h_l$ (or the length at the level of the computation, see {ref}`reference-flux-based-finer-level`) | `flux_h_factor(h_face, h_l)` | `flux_h_factor(h_face, h_l)` |
| level jump, coarse cell on side 0 | $h_{l+1}$ | `flux_h_factor(h_face, h_l)` | `flux_h_factor(h_face, h_{l+1})` |
| level jump, coarse cell on side 1 | $h_{l+1}$ | `flux_h_factor(h_face, h_{l+1})` | `flux_h_factor(h_face, h_l)` |
| boundary, at level $l$ | $h_l$ | `flux_h_factor(h_l, h_l)` | none |

At a level jump the flux is computed at the finer level $l+1$, once per fine interface: a coarse cell receives the fluxes of its $2^{d-1}$ fine neighbours, each scaled by the factor of the coarse cell.

(reference-flux-based-schemes)=

## Scheme classes

### `FluxBasedScheme`

`FluxBasedScheme<cfg, bdry_cfg, check>` is empty in its primary template; one partial specialization per family derives from `FluxBasedSchemeBase<cfg, bdry_cfg>`.
`FluxBasedSchemeBase` derives from `FVScheme<FluxBasedScheme<cfg, bdry_cfg>, cfg, bdry_cfg>`, which gives the name, the boundary conditions, the parameter field and the application `scheme(u)`, and from `BoundaryFluxSettings`.
It holds the `FluxDefinition<cfg>` (a copy, so the scheme can outlive the definition it was built from) and provides:

- `flux_definition()`, const and non-const;
- `h_factor(h_face, h_cell)`, static;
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
It derives from `FVScheme<FluxKernelScheme<...>, cfg, bdry_cfg>`, `BoundaryFluxSettings` and `NonLinearFluxSettings`, and holds the kernel and a `FluxDefinition<cfg>` whose `direction` and `stencil` it reads and whose flux functions it ignores.

Its `static_assert`s require `cfg::scheme_type == SchemeType::NonLinear`, a type `Kernel` that satisfies `flux_kernel`, fields stored in xtensor containers of one value type (`detail::flux_tables_supported<cfg>()`), and no parameter field.

| Member | Effect |
| --- | --- |
| `kernel()` | the kernel |
| `flux_definition()` | the direction and the stencil of each direction |
| `to_flux_based_scheme()` | a `FluxBasedScheme` with the same geometry and settings, whose `cons_flux_function` calls the kernel through a `std::function` (`make_cons_flux_function`); the scheme itself never uses it |
| `copy_settings_from(other)` | `copy_flux_settings(*this, other)` from a scheme with another kernel |

It has no Jacobian and no `Assembly`: it is applied explicitly only.

### Settings

`BoundaryFluxSettings` holds one flag, `include_boundary_fluxes()`, `true` by default: whether the boundary interfaces of the domain contribute.

`NonLinearFluxSettings<dim, stencil_size>` holds the settings of the non-linear conservative schemes, `FluxBasedScheme` and `FluxKernelScheme`:

| Member | Effect |
| --- | --- |
| `use_flux_tables(bool use = true)`, `flux_tables_requested()` | ask for the flux tables; `false` by default for a `FluxBasedScheme`, `true` for a `FluxKernelScheme` |
| `finer_level_flux()`, const and non-const | the level the fluxes are computed at: `0` at the level of the interface, `k > 0` at `k` levels finer (at most the max level of the mesh), `-1` at the max level; starts from `args::finer_level_flux`, the option `--finer-level-flux` |
| `enable_finer_level_flux()` | `finer_level_flux() != 0` |
| `enable_max_level_flux(bool)`, `enable_max_level_flux()` | set `finer_level_flux()` to `-1` or `0`, and test for `-1`; the setter prints the warning of large stencils (see {ref}`reference-flux-based-errors`) |
| `flux_tables_report(d)` | the `FluxTablesReport` of the last application of the direction `d` |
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
`ExplicitFVScheme::apply(output, input)` checks that `cfg::stencil_size` does not exceed `max_stencil_size()` of the mesh configuration, and throws `std::invalid_argument` otherwise, then calls `apply(d, output, input)` for each direction `d` in increasing order.
`scheme(d, u)` calls `apply(d, ...)` directly, without this check.

Each specialization of `Explicit` overrides `apply(d, output, input)`:

| Scheme | `apply(d, output, input)` |
| --- | --- |
| `LinearHomogeneous` | boundary conditions of `d`; `for_each_interior_interface_and_coeffs<Run::Parallel, Get::Intervals>`, the coefficients applied to whole intervals; the boundary interfaces if included |
| `LinearHeterogeneous` | boundary conditions of `d`; `for_each_interior_interface_and_coeffs` (sequential, cell by cell); the boundary interfaces if included |
| `NonLinear` | boundary conditions of `d`; the report of `d`; the flux tables if the report says they are used, the legacy traversal otherwise |
| `FluxKernelScheme` | the same as `NonLinear`, with the kernel in place of the flux function |

The boundary conditions of `d` are applied by `FVScheme::apply_directional_bc(input, d)`, which fills the ghosts of `d` outside the domain only when the domain is not a box (on a box, the ghost update of step 1 has filled them).

### The non-linear direction

```{diagram}
:svg: figures/flux_based_paths.svg

The two paths of `Explicit<...>::apply(d, output, input)` for a `NonLinear` `FluxBasedScheme` and for a `FluxKernelScheme`. On the flux tables (blue), the direction becomes a compile-time constant in `run_flux_rows`; on the legacy traversal (green), it does so before `apply_legacy` for a scheme with a kernel.
```

`Explicit<FluxBasedScheme<cfg, bdry_cfg>>::apply(d, output, input)` for a `NonLinear` scheme:

1. calls `scheme().apply_directional_bc(input, d)`;
2. builds the report of `d`: `detail::flux_tables_fallback<cfg>(mesh, scheme().finer_level_flux(), d)` gives what the mesh, the configuration and the settings allow (see {ref}`reference-flux-based-fallback`); when it allows them, a missing `cons_flux_function` gives `no_flux_function` and a set `flux_function` gives `non_conservative_flux`; `detail::make_flux_tables_report` combines it with `flux_tables_requested()`;
3. records the report with `scheme().record_flux_tables_report(d, report, scheme().name())`;
4. if `report.used`, wraps `cons_flux_function` of `d` in a `FunctionFluxKernel<cfg>` and calls `detail::apply_flux_tables<cfg>(kernel, stencil, include_boundary_fluxes(), d, input, output)`, then returns (see {ref}`reference-flux-based-tables`);
5. otherwise calls `apply_legacy(d, output, input, applied_flux_function(d))` if the scheme has a flux function in `d`, and does nothing if it has none.

Step 4 is compiled only when `detail::flux_tables_supported<cfg>()` holds.

`Explicit<FluxKernelScheme<cfg, bdry_cfg, Kernel>>::apply(d, output, input)` takes the same steps without the checks of the flux function, since a kernel is always conservative.
On the tables it passes `scheme().kernel()` to `apply_flux_tables`.
On the legacy traversal it uses an adapter, a `FluxBasedScheme<cfg, bdry_cfg>` built on the first fallback of this `Explicit` and kept by it: before each use it copies into the adapter the direction and the stencil of `d` and the settings of the scheme (`copy_flux_settings`), so a change the user made between two applications is never missed.
It then turns `d` into a `flux_direction<d>` with `detail::with_flux_direction<dim>(d, ...)`, builds a `KernelFluxFunction<cfg, Kernel, d>` and calls `make_explicit(adapter).apply_legacy(d, output, input, flux_function)`.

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
`FluxParameters::set_level` derives from it `delta_l`, the number of levels up, and `n_fine_fluxes` $= 2^{(d-1)\,\delta_l}$, the number of fine interfaces that cover the interface.
`process_interior_interfaces` computes the flux of each fine interface and adds each one, with `h_face` the cell length of the destination level in the factors and in `data.cell_length`.

`compute_stencil_values` fills one `StencilValues<cfg>` per fine interface:

- when `delta_l` is 0, or when the prediction stencil radius of the mesh is 0 and `stencil_size` is at most 4, it copies the values of the coarse stencil cells;
- otherwise it predicts `stencil_size / 2` values on each side of the interface at the destination level with `portion`, from the coarse cells next to the interface outwards, and goes through the transverse children of the interface like an odometer, the first direction other than `d` changing fastest.

The prediction needs an even `stencil_size`.
`Explicit` for `NonLinear` instantiates `_apply<true>` only when `finer_level_flux_supported` holds (an even stencil size, or a prediction stencil radius of 0 and at most 4 cells), and throws `std::runtime_error` when fluxes at finer levels are asked for on any other scheme.
The flux tables never compute fluxes at finer levels: the reason `finer_level_flux` sends the direction to the legacy traversal.

(reference-flux-based-compile-time-direction)=

### Where the direction becomes a compile-time constant

A flux kernel is called with a `flux_direction<d>`, a `std::integral_constant<std::size_t, d>`.
`detail::with_flux_direction<dim>(d, f)` turns the run-time `d` into it by a chain of `if` on `d`, once, and calls `f(flux_direction<d>{})`.
The places that do it:

| Path | Where | How often |
| --- | --- | --- |
| tables, typed kernel | `detail::run_flux_rows` | once per table, before `prepare` and the loop |
| tables, erased kernel | the table function of `ErasedFluxKernel`, which calls `run_flux_rows` | once per table, after the indirect call |
| legacy traversal, `FluxKernelScheme` | `Explicit<FluxKernelScheme>::apply`, which builds a `KernelFluxFunction<cfg, Kernel, d>` | once per direction and application |
| `to_flux_based_scheme()` | `make_cons_flux_function`, which captures the `flux_direction` in its lambda | once, when the scheme is converted |
| erased kernel called per interface | the constructor of `ErasedFluxKernel`, one `point_function` per direction | once, when the kernel is erased |

The flux functions of a `FluxDefinition` take no direction, and `FunctionFluxKernel` ignores the one it receives.

### Parallelism and determinism

| Path | Threads | Result |
| --- | --- | --- |
| `LinearHomogeneous` | `Run::Parallel`: OpenMP tasks over the intervals of interfaces; with more than one thread, each interval accumulates in local vectors, then adds them to the output with `omp atomic` | the order of the additions to a cell depends on the threads |
| `LinearHeterogeneous` | sequential | deterministic |
| `NonLinear`, legacy traversal | `Run::Parallel`: OpenMP tasks over the intervals; interior contributions added with `omp atomic`, boundary contributions without | the order of the additions to a cell depends on the threads |
| `NonLinear` and `FluxKernelScheme`, flux tables | the loop over the rows runs on the calling thread | deterministic, the same for any number of threads |

The rows of a flux table come in the order of the interface iterators (see {ref}`reference-flux-based-recording`), and the flux of each interface reaches its cells with the same factors.
So, without OpenMP, a `FluxBasedScheme` gives the same result bit for bit with and without the tables: only where the interfaces come from changes.
With OpenMP, the legacy traversal adds the contributions of a cell in an order of its own, and the two differ by round-off.
A `FluxKernelScheme` agrees with the `FluxBasedScheme` of the same flux written as a `std::function` up to round-off only: once the kernel is inlined, the compiler may contract a multiplication and an addition into a fused multiply-add, or evaluate the formula in another order.

### MPI

Each rank evaluates its own mesh, whose ghosts the ghost update of step 1 has filled from the neighbour subdomains.
The legacy traversal and the recording of a flux table visit the same interfaces, through the same interface iterators, including those between a cell of the subdomain and a cell of a neighbour subdomain, on the levels of `flux_levels`.
A flux table is recorded on each rank from its own mesh; the {doc}`entry tables reference <entry_tables>` describes what happens to the tables of a mesh when it is rebuilt or its neighbours are received again.

(reference-flux-based-tables)=

## Flux tables

A flux table keeps, for one direction of a mesh, every interface the legacy traversal of a conservative non-linear scheme visits, as runs of consecutive interfaces given by storage indices.
It is recorded once per mesh and read back by every evaluation: the evaluation then traverses no set expression.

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
- the cell that receives the flux of side `side` has the storage index `receiving_cell[side] + flux_row_step(mode[side], ii)`, unless `receiving_cell[side]` is `no_flux_cell`, the side of a boundary interface without a cell.

| `ReceivingCellMode` | `flux_row_step(mode, ii)` | Used for |
| --- | --- | --- |
| `consecutive` | `ii` | one cell per interface: same level, the fine side of a level jump, a boundary |
| `coarse_even` | `ii >> 1` | the coarse side of a level jump whose interval of fine interfaces starts at an even index |
| `coarse_odd` | `(ii + 1) >> 1` | the same, starting at an odd index |

The output and the input are read as arrays of `n_comp` (input) and `output_n_comp` (output) values per stored cell, so the storage index `i` of the input points to `data + i * n_comp`, and of the output to `data + i * output_n_comp`.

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
The key does not name the scheme: two schemes with the same stencil size, dimension, direction, stencil and boundary setting read the same table of a mesh.
The factors and the cell lengths depend on the mesh only, so they are part of the rows and not of the key.

### Lifetime

`detail::with_flux_rows(mesh, key, f)` calls `f(std::span<const FluxRow<S>>)`:

- when the mesh has an entry table store and `entry_tables_enabled()` is true, with the table kept by the mesh, recorded on the first call;
- otherwise, with a table recorded for this call and dropped after it.

A table lives as long as the cells of its mesh: the mesh drops its tables when its cells change, which includes every adaptation and load balancing, and `SAMURAI_ENTRY_TABLES=0` disables the store.
The {doc}`entry tables reference <entry_tables>` gives the rules, including the change of a mesh through a non-const accessor, after which the user calls `mesh.clear_entry_tables()`.

(reference-flux-based-recording)=

### Recording

`FluxRowsKey::produce(mesh, emit)`, in `flux_rows_recorder.hpp`, rebuilds the `StencilAnalyzer` and the unit direction from the key, then visits the interfaces in the order of the legacy traversal:

1. for each level from `flux_levels(mesh).min_level` to `max_level`, the interfaces between cells of the same level, with `for_each_interior_interface__same_level<Run::Sequential, Get::Intervals, true>`;
2. for each level $l$ below `jump_max_level`, the level jumps $l \mid l+1$ with the coarse cell on side 0, then on side 1, the flux being computed at $l+1$;
3. unless `include_boundary` is 0 or the mesh is periodic in `d`, for each level of the mesh, the boundary interfaces in the direction `d` (the cell on side 0), then in the opposite direction (the cell on side 1).

For each interval of `n` interfaces given by an iterator, it emits:

- one row of `n` interfaces when every stencil cell and every receiving cell is stored consecutively along the interval, which it checks by looking up the cell `n - 1` interfaces (or `flux_row_step(mode, n - 1)` receiving cells) after the first one in the reference mesh of its level and comparing the storage indices;
- one row per interface otherwise, with the modes `consecutive`.

At a level jump the coarse side gets `coarse_even` or `coarse_odd` from the parity of the start of the interval, when the interval has more than one interface.
A cell that a row needs and that the reference mesh does not have makes `produce` throw `std::runtime_error("The flux table of a scheme needs a cell that is not in the mesh.")`.

### Reading

`detail::apply_flux_tables<cfg>(kernel, stencil, include_boundary_fluxes, d, input, output)`:

1. builds the key with `make_flux_rows_key(d, stencil, include_boundary_fluxes)`;
2. calls `with_flux_rows(mesh, key, ...)`, and on the rows, `detail::dispatch_flux_rows<dim, S, n_comp, output_n_comp>(kernel, rows, d, input.data(), stored_cells(input), output.data())`, `stored_cells` being the number of cells and ghosts of the input;
3. sets `output.ghosts_updated()` to `false`.

`dispatch_flux_rows` calls `kernel.run(rows, d, input, n_cells, output)` when the kernel runs the loop itself (`detail::table_running_flux_kernel`, which `ErasedFluxKernel` satisfies), and `detail::run_flux_rows` otherwise.

`run_flux_rows<dim, S, n_comp, output_n_comp>(kernel, rows, d, input, n_cells, output)` turns `d` into a `flux_direction<d>`; if the kernel satisfies `preparing_flux_kernel`, it allocates an uninitialised buffer of `n_cells * n_comp` values, calls `kernel.prepare(direction, input, n_cells, buffer)` and reads the buffer instead of the input; then it calls `detail::apply_flux_rows`.

`apply_flux_rows` loops over the rows.
For each row it sets one pointer per stencil cell, then, for each interface, calls `kernel(direction, values, cell_length, flux)`, adds `contribution_factor[0] * flux` to the receiving cell of side 0 and subtracts `contribution_factor[1] * flux` from the receiving cell of side 1, skipping a side without a cell, and moves the pointers by `n_comp`.
When both modes are `consecutive` the receiving cells move by pointer; otherwise their index is `receiving_cell[side] + flux_row_step(mode[side], ii)`.

(reference-flux-based-fallback)=

### Conditions and report

The tables are decided for each direction, at each application.
`detail::flux_tables_fallback<cfg>(mesh, finer_level_flux, d)` returns the first reason that applies, in this order:

| `FluxTablesFallback` | Condition | Checked |
| --- | --- | --- |
| `unsupported_fields` | the input or output field is not stored in an xtensor container, or their value types differ (`detail::flux_tables_supported<cfg>()` is false) | at compile time |
| `parameter_field` | `cfg::has_parameter_field` | at compile time |
| `finer_level_flux` | `args::finer_level_flux != 0` or the `finer_level_flux` of the scheme is not 0 | at run time |
| `periodic_direction` | `mesh.periodicity()[d]` | at run time, for `d` only |
| `stencil_too_large` | `cfg::stencil_size` exceeds `mesh.cfg().max_stencil_size()` | at run time |
| `none` | none of the above | |

`Explicit` of a `NonLinear` `FluxBasedScheme` then checks the flux definition of `d`:

| `FluxTablesFallback` | Condition |
| --- | --- |
| `no_flux_function` | `cons_flux_function` is not set |
| `non_conservative_flux` | `flux_function` is set |

`stencil_too_large` is only seen through `scheme(d, u)`: `scheme(u)` throws before it reaches any direction.
`not_requested` is the reason of a direction whose scheme does not ask for the tables.

TODO: the code does not state why a periodic direction cannot use the tables, while the recorder visits the periodic interfaces (`include_periodic = true`).

`FluxTablesReport` is the outcome of one direction:

| Member | Meaning |
| --- | --- |
| `requested` | `flux_tables_requested()` of the scheme |
| `applicable` | no reason prevents the tables |
| `used` | `requested && applicable`: the direction ran on the tables |
| `reason` | `none` if used; the blocking reason if requested and not applicable; `not_requested` if not requested |

The warning reads `Warning: the scheme '<name>' runs without flux tables in the direction <d>: <reason>.`, the reason being `to_string(reason)`.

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

A kernel may also have `void prepare(direction, input, n_cells, buffer) const`, with `direction` taken the same way, `input` and `buffer` of type `const T*` and `T*`, and `n_cells` a `std::size_t`.
It writes into `buffer`, for each of the `n_cells` stored cells of `input` (`n_comp` values each), the values the kernel reads instead, such as the primitive variables of the conserved ones; the result for a cell must depend on that cell only.

The concepts of `flux_kernel.hpp` check it:

| Concept or trait | True when |
| --- | --- |
| `flux_kernel<Kernel, T, S, dim>` | `Kernel` is invocable as above with `flux_direction<d>` for every `d < dim`, and has `prepare` in every direction or in none |
| `preparing_flux_kernel<Kernel, T, dim>` | `Kernel` has `prepare` in every direction |
| `detail::prepares_in_direction<Kernel, T, d>` | `kernel.prepare(flux_direction<d>{}, input, n_cells, buffer)` is valid |

A kernel whose `prepare` is callable in some directions only is not a flux kernel: `make_flux_based_scheme` does not take it, and `FluxKernelScheme` refuses it with a `static_assert`.

Where a kernel that prepares its values is called outside the table loop (the legacy traversal, an erased kernel called per interface), `detail::call_flux_kernel` prepares each stencil cell on its own, `prepare(direction, raw[s], 1, prepared[s])`, just before the call; with fluxes at finer levels, it prepares the predicted values.

The {doc}`how-to <../howto/fv_scheme>` writes a kernel step by step; `docs/source/howto/snippet/fv_scheme/fv_flux_kernel.cpp` is a complete example with a kernel specialised for each direction.

### Bridges between flux functions and kernels

| Class | From | To | Used by |
| --- | --- | --- | --- |
| `FunctionFluxKernel<cfg>` | a `cons_flux_func` (held by pointer) | a flux kernel | the flux tables of a `NonLinear` `FluxBasedScheme` |
| `KernelFluxFunction<cfg, Kernel, d>` | a flux kernel, for the direction `d` | a callable with the signature of `flux_func` | the legacy traversal of a `FluxKernelScheme` |
| `make_cons_flux_function<cfg>(kernel, d)` | a flux kernel | a `cons_flux_func` | `FluxKernelScheme::to_flux_based_scheme()` |

`FunctionFluxKernel` copies the pointed values into a `StencilValues<cfg>`, calls the `std::function` and copies the `FluxValue<cfg>` out.
The `StencilData` it passes has `cell_length` set and `cells` default-constructed: a flux function that reads the coordinates or the level of its cells reads wrong values there, which is why a `FluxBasedScheme` does not ask for the tables by default.
Its `StencilCells<cfg>` is `thread_local`, built once per thread and not once per call, and its `operator()` is `SAMURAI_ALWAYS_INLINE`; it has no other state, so it may be called from several threads.

`KernelFluxFunction<cfg, Kernel, d>` copies the stencil values into arrays, calls `call_flux_kernel` with `flux_direction<d>` and writes the result as the conservative flux on side 0 and its opposite on side 1, as `flux_function_as_conservative()` does.

(reference-flux-based-algebra)=

## Algebra

### Schemes with a kernel

`flux_kernel_algebra.hpp` builds a new `FluxKernelScheme` around a new kernel, with the flux definition and the settings of the operand (`copy_settings_from`):

| Expression | Kernel | Name | Symmetry |
| --- | --- | --- | --- |
| `scalar * scheme` | `ScaledFluxKernel<Kernel, output_n_comp>`: the kernel, then each component times `scalar`; forwards `prepare` in the directions where the kernel has it | `detail::scaled_scheme_name(scalar, name)`: `"2 * name"` for an integer, `"2.5e+00 * name"` otherwise | `is_spd` kept unless `scalar` is 0 |
| `-scheme` | `(-1) * scheme` | `"-1 * name"` | the same |
| `scheme1 + scheme2` | `SumFluxKernel<Kernel1, Kernel2, output_n_comp>`: both kernels on the same values, summed | `"name1 + name2"` | `is_symmetric` and `is_spd` if both are |
| `erase_flux_kernel(scheme)` | `ErasedFluxKernel<dim, S, n_comp, output_n_comp, T>` | unchanged | unchanged |

The scaled and summed kernels pass their direction on as they receive it, so a kernel specialised for each direction stays specialised.

`scheme1 + scheme2` requires schemes of the same `cfg` and `bdry_cfg`.
It refuses kernels that prepare their values with a `static_assert`, since they would need one buffer each, and throws `std::invalid_argument` when the two schemes differ in the direction or the stencil of a direction (`detail::check_same_flux_geometry`, which compares the stencil offsets through `make_flux_rows_key`), or in `include_boundary_fluxes()` or `finer_level_flux()` (`detail::check_same_flux_settings`).
The sum reads the cells of one stencil and has one value of each setting, so it would not otherwise be the sum of the two results.

`ErasedFluxKernel` hides the type of a kernel behind two kinds of `std::function`:

- a table function, which runs `run_flux_rows` with the typed kernel: `dispatch_flux_rows` calls it through `run`, so a table costs one indirect call and the loop keeps the inlined kernel;
- one point function per direction, built with its `flux_direction`, which `operator()` calls for one interface, preparing the values itself with `call_flux_kernel`.

`ErasedFluxKernel` has no `prepare`: the typed kernel inside prepares its values on both paths.

### Schemes made from a flux definition

`algebraic_operators.hpp` combines the flux functions of two `FluxBasedScheme` of the same `cfg` and `bdry_cfg`, direction by direction:

| Expression | Effect |
| --- | --- |
| `scalar * scheme` | a copy of the scheme whose flux functions (and, for `NonLinear`, Jacobian functions) multiply their result by `scalar`; with `scalar == 1` the functions are kept; the name comes from `detail::scaled_scheme_name` |
| `-scheme` | `(-1) * scheme` |
| `scheme1 + scheme2` | a copy of `scheme1` whose flux function calls both and adds the results; named `"name1 + name2"` |

The copy keeps the settings of the operand, including `use_flux_tables()` and `finer_level_flux()`.
Two schemes of different configurations, or a flux-based and a cell-based scheme, are added through `make_operator_sum` in `schemes/fv/scheme_operators.hpp`, whose `Explicit` applies each scheme in turn; a `FluxKernelScheme` can be one of its terms.

(reference-flux-based-assembly)=

## Implicit assembly

The PETSc `Assembly` of a `FluxBasedScheme` (`petsc/fv/flux_based_scheme_assembly.hpp`) reads the scheme through two members of each family, which visit the interfaces with the legacy iterators and never with the flux tables:

| Member | Linear families | `NonLinear` |
| --- | --- | --- |
| `for_each_interior_interface_and_coeffs(field, apply_coeffs)` | `apply_coeffs(interface_cells, stencil_cells, left_coeffs, right_coeffs)` with the coefficients of the flux function times the factors | the same with the Jacobian of `jacobian_function`, or of `cons_jacobian_function` through `jacobian_function_as_conservative()`; throws `std::runtime_error` when there is neither |
| `for_each_boundary_interface_and_coeffs(field, apply_coeffs)` | `apply_coeffs(cell, stencil_cells, coeffs)` | the same |

The `NonLinear` version of `for_each_interior_interface_and_coeffs` visits the levels from `cells.min_level()` to `cells.max_level()` of the mesh, the linear ones the levels of `FluxBasedSchemeBase::for_each_interior_interface_group`.
The assembly calls it with `include_periodic = false`.

(reference-flux-based-errors)=

## Errors

| Situation | Behavior |
| --- | --- |
| `cfg::stencil_size` larger than `max_stencil_size()` of the mesh, through `scheme(u)` or `scheme.apply(output, u)` | `std::invalid_argument`, see the {doc}`finite volume schemes reference <finite_volume_schemes>` |
| fluxes at finer levels on a `NonLinear` scheme with an odd stencil size, unless the prediction stencil radius is 0 and the stencil has at most 4 cells | `std::runtime_error` naming the scheme and its stencil size |
| a flux table that needs a cell the reference mesh does not have | `std::runtime_error("The flux table of a scheme needs a cell that is not in the mesh.")` |
| a kernel not callable in every direction, or with `prepare` in some directions only | `make_flux_based_scheme(kernel)` is not viable; `FluxKernelScheme` fails a `static_assert` |
| a `FluxKernelScheme` with a parameter field, or with fields outside xtensor containers | `static_assert` |
| `scheme1 + scheme2` of two schemes with a kernel that prepares its values | `static_assert` |
| `scheme1 + scheme2` of two schemes with a kernel that differ in a direction, a stencil, `include_boundary_fluxes()` or `finer_level_flux()` | `std::invalid_argument` |
| the Jacobian of a `NonLinear` scheme without Jacobian function, at assembly | `std::runtime_error`, see the {doc}`finite volume schemes reference <finite_volume_schemes>` |
| a stencil larger than 4 cells in 2D or 3D with fluxes at finer levels and without `--refine-boundary` | a warning, printed by `make_flux_based_scheme(flux_definition)` and by `enable_max_level_flux(true)` |
| a direction that asks for the tables and falls back, with `warn_on_flux_tables_fallback()` | a warning on the standard error, once per direction and reason |

(reference-flux-based-tests)=

## Tests

| File | What it checks |
| --- | --- |
| `tests/test_flux_tables.cpp` | the flux tables against the legacy traversal on meshes with level jumps in both orientations and both directions, boundaries, a domain with a hole, a stencil of 4 cells and 3D; `flux_row_step`; the key; the conditions of use; the tables kept by the mesh; the decision per direction and the report |
| `tests/test_flux_tables_bc.cpp` | the tables, with a `std::function` and with a kernel, against the legacy traversal, on a vector field with Dirichlet and Neumann conditions on an adapted mesh, with and without the boundary fluxes |
| `tests/test_flux_kernel_scheme.cpp` | the schemes with a kernel against the same flux as a `std::function`; the algebra, `make_operator_sum` and type erasure; `prepare`; the direction known at compile time; the fallbacks, the report and the warning; the settings shared with `FluxBasedScheme`; fluxes at the max level; the restrictions of a sum |
| `tests/test_flux_based_nonlin.cpp` | `NonLinear` schemes with an odd stencil size, and the fluxes at the max level |
| `tests/flux_table_test_utils.hpp` | what the tests share: a non-linear flux as a function and as a kernel, the meshes with level jumps, `expect_same_as_legacy` |

A comparison of the tables with the legacy traversal is bit for bit without OpenMP and to a round-off tolerance with OpenMP (`expect_same_as_legacy`); a comparison of a kernel with a `std::function` is to a relative tolerance.

(reference-flux-based-limits)=

## Known limits

These limits follow from the code described above.

- **Conservative non-linear schemes only.** The linear families, the non-conservative flux functions and the fluxes at finer levels always run the legacy traversal.
- **Periodic directions.** A periodic direction runs the legacy traversal, with or without a kernel (see the TODO in {ref}`reference-flux-based-fallback`).
- **Empty cells with a `std::function`.** A `FluxBasedScheme` that asks for the tables calls its flux function with default-constructed `data.cells`; nothing detects a flux function that reads them.
- **One thread on the tables.** The table loop does not use OpenMP: a scheme on the tables is deterministic but runs on one thread, where the legacy traversal runs OpenMP tasks.
- **Algebra around an erased kernel.** `ScaledFluxKernel` and `SumFluxKernel` have no `run`, so the table loop of `scalar * erase_flux_kernel(s)` or of a sum with an erased kernel calls the erased kernel per interface, through its point function, and prepares the values cell by cell; erase the kernel after composing it.
- **Sum of two non-linear `FluxBasedScheme` of the same configuration.** `operator+` of `algebraic_operators.hpp` assigns `cons_flux_function`, `flux_function`, `cons_jacobian_function` and `jacobian_function` on the scheme instead of on its flux definition, so it does not compile for `NonLinear`; the linear families are not affected.
- **No implicit assembly for a kernel.** A `FluxKernelScheme` has no Jacobian; convert it with `to_flux_based_scheme()` and set a Jacobian function to assemble it.
- **The adapter of the legacy traversal** belongs to the `Explicit` of one call: `scheme(u)` builds a new `Explicit` at each call, so a `FluxKernelScheme` that falls back builds its adapter again at each call.
