# Entry tables

An entry table keeps what the traversal of a set expression gives, so that a kernel applied again and again on the same mesh does not traverse the set expression each time.
The mesh records a table the first time it is asked for and drops it when its cells change.
This page describes how the tables are built, stored and read, and the rules that each part relies on.
It is written for contributors who change the tables or add a family; to use them, see the {doc}`how-to <../howto/entry_tables>`.

The page has one section per part of the implementation:

- {ref}`reference-entry-tables-design` gives the layers and the vocabulary;
- {ref}`reference-entry-tables-engine` describes the store, the keys and the two paths of a call;
- {ref}`reference-entry-tables-generic` describes `Table`, its key and its parameters;
- {ref}`reference-entry-tables-family` states the contract of a family;
- {ref}`reference-entry-tables-stencil` and {ref}`reference-entry-tables-children` describe the two families of the library;
- {ref}`reference-entry-tables-cells` describes how a kernel reads and writes fields;
- {ref}`reference-entry-tables-errors`, {ref}`reference-entry-tables-tests` and {ref}`reference-entry-tables-limits` list the errors, the tests and the known limits.

(reference-entry-tables-design)=

## Design

### Layers

The tables are four layers, each in its own header.
A layer only knows the layers below it.

| Layer | Header | Namespace | Role |
| --- | --- | --- | --- |
| Cell references | `samurai/tables/cell_ref.hpp` | `samurai` | `CellRef`, `CellValue`, `CellProxy`: what a kernel reads and writes through `field[cell]` |
| Engine | `samurai/tables/entry_table.hpp` | `samurai::detail` (and `PoolRange`, `cells_of`, `entry_tables_enabled` in `samurai`) | the store of a mesh, the keys, the recording and the two paths of a call |
| Generic tables | `samurai/tables/table.hpp` | `samurai` | `Table`: a set function and a family; `for_each_entry`; the family contract |
| Families | `samurai/tables/stencil.hpp`, `samurai/tables/children.hpp` | `samurai` | what an entry holds and how the kernel sees it |

```{diagram}
:svg: figures/entry_tables_layers.svg

The headers of the entry tables; an arrow goes from a header to a header it includes. The mesh depends on the engine only, the families on the generic tables.
```

`samurai/tables.hpp` includes the generic tables and both families: it is the header users include.
`samurai/tables/row_lookup.hpp` holds `detail::RowLookup`, the lookup in one row of a level cell array that both families use.
The mesh includes only the engine (`mesh.hpp` holds an `EntryTableStore`), so a mesh does not depend on the families.

### One traversal, two destinations

Every call goes through `detail::for_each_table_entry(mesh, key, kernel)`.
The set expression is built and traversed below one call only, `key.produce(mesh, emit)`, and `emit` decides what becomes of the entries.
For a table, `produce` decodes the parameters, builds the set with the set function and passes it to the `record` of the family, which traverses it and emits the rows; a key written by hand has its own `produce`.

```{diagram}
:svg: figures/entry_tables_flow.svg

The two paths of a call. With tables (blue), the first call records the table through `produce` and an `EntryRecorder`, the next ones loop over its entries. Without tables (green), `produce` hands each entry to the kernel through an `EntryForwarder`. Both paths run the same `produce` (red), whose `record` is the one of the family: only the children family opens pool ranges.
```

The kernel is the same in both paths: only where the entries come from changes.
This is what lets `SAMURAI_ENTRY_TABLES=0` compare both paths bit for bit.

### Vocabulary

Set function
: A lambda without captures that builds a set expression, or a level cell array, from the mesh and the parameters of a table.

Family
: A small struct that says what a table keeps (its rows), how to record them from the set (`record`) and how the kernel sees them (`visitor`).

Key
: What names a table in the store of a mesh: its type and its bytes. A key gives the type of its entries and produces them.

Row, entry
: What a table keeps, one after the other: a trivially copyable struct. A stencil row covers consecutive cells; a children entry covers one cell. The engine calls both *entries*.

Pool
: A vector of storage indices kept next to the entries of a table, for entries with a variable number of cells.

Kernel
: The function the user gives to `for_each_entry`. The visitor of the family calls it once per cell, with what the family presents (a stencil entry, a cell and its children).

(reference-entry-tables-engine)=

## Engine

### Keys

A key is any type that satisfies `detail::check_entry_table_key<Key>()`:

- `typename Key::entry_type` is the type of the entries, trivially copyable;
- the key is trivially copyable and has unique object representations (no padding), or is empty;
- `key.produce(mesh, emit)` traverses the set and calls `emit` (see {ref}`reference-entry-tables-emit`).

Two keys name the same table when they have the same type and the same bytes.
The bytes are hashed with `std::hash<std::string_view>` over `std::bit_cast<std::array<char, sizeof(Key)>>(key)` and compared with `std::memcmp`.
This is why a key has no padding: padding bytes are indeterminate, and two equal keys could hash differently.
An empty key names one table per mesh.

`Table` builds its keys as `detail::table_key` (see {ref}`reference-entry-tables-generic`).
The engine also accepts keys written by hand, which the tests of the engine use.

### Store

`detail::EntryTableStore` is a member of `Mesh_base` (`m_entry_tables`).
It indexes the tables on two levels:

1. the type of the key, by the address of `table_type_tag<Key>`, a `static inline char` member template: one address per key type, without RTTI; it is writable so that no linker folds two tags, identical read-only bytes, into one address;
2. the value of the key, in an `std::unordered_map<Key, EntryTable<entry_type>, KeyBytesHash, KeyBytesEqual>` held in an `std::any`.

```{diagram}
:svg: figures/entry_tables_store.svg

Left, the store of a mesh: one map per key type, then one table per key value. Right, the bytes of the key of a stencil table with two stencil cells in 2D and two parameters, a level and a direction.
```

`EntryTable<Entry>` is `{std::vector<Entry> entries; std::vector<std::size_t> pool;}`.
`store.get(key, mesh)` returns a reference to the table of `key`, recorded the first time; the reference stays valid until `clear()`.

Shared libraries built with hidden visibility may each have their own `table_type_tag` address for the same key type.
Each then records and reads its own tables and never reads the tables of another, so the results stay correct.

### Lifetime of the tables

The tables are a cache of the cells of the mesh, and they leave with the cells they were recorded from.
A mesh is built with new cells and an empty store: `finalize_mesh`, where every constructor builds the cells, empties it first.
Adaptation and load balancing build a new mesh and swap it with the old one, so the old tables leave with the old cells.
An update of the neighbour meshes (`update_mesh_neighbour`, `update_neighbour_subdomain`, `update_meshid_neighbour`) does not change the cells of the mesh and keeps its tables; it drops the tables of each neighbour copy it receives in place.

| Operation on the mesh | Effect on the tables |
| --- | --- |
| copy construction | the copy starts without tables |
| copy assignment | the tables of the target are dropped, none are copied |
| move, `swap` | the tables follow the cells |
| change through a non-const accessor (`mesh.cfg()`, `mesh[mesh_id_t::cells]`, ...) | none: call `mesh.clear_entry_tables()` after it |
| neighbour mesh received again by an MPI update | the tables of that copy are dropped |

A copy never shares tables: they are a cache, and the copy records its own on first use.
The store defines its copy operations for that reason, since `std::shared_mutex` is not copyable.

`entry_tables_enabled()` reads an `std::atomic<bool>`, set once from the environment variable `SAMURAI_ENTRY_TABLES` (`0` disables the tables) and changed by `set_entry_tables_enabled(bool)`.
When it is `false`, every call takes the path without tables; the tables already recorded stay in their mesh.

(reference-entry-tables-threads)=

### Threads

Several threads can call `for_each_entry` on one mesh:

- a lookup takes the store's `std::shared_mutex` in shared mode;
- a missing table is recorded outside the lock, so that a set function may itself read other tables, then inserted under the exclusive lock with `try_emplace`: when two threads record the same table, the first one inserted is kept and the other one is dropped.

`set_entry_tables_enabled` may be called from any thread: a call already running keeps the path it started on.
`tests/test_entry_table.cpp` reads the tables of one mesh from eight threads.

With OpenMP, the tables are also recorded and read by several threads, with the same result as with one thread, to the last bit:

- **Recording ahead.** `TableRecording` records the tables of several row separable keys in one parallel region, before an update asks for them one by one. The table of a key is cut in chunks of rows (`produce(mesh, emit, rows)`, a traversal restricted with `rows_of`), the chunks of all the tables are shared out between the threads, the heaviest first, then the chunks of each table are put end to end, in the order of their rows, and inserted in the store. The ghost update records ahead, once per mesh, the projection and prediction tables of every level, and, for each field, the tables of its outer ghosts that depend on its B.C. (`add_outer_ghost_tables`, which follows the itinerary of `update_outer_ghosts`). The keys come from the functions the update uses, so that the update finds the tables recorded.
- **Row separable families.** A family declares `static constexpr bool row_separable = true` when `record` is one traversal of `set` with `for_each_table_interval`, in order, without pool: `ChunkRecorder`, what a chunk emits to, has no pool, so a family that uses one does not compile there.
- **Replay.** `for_each_entry_parallel` shares the entries of a table out between the threads, when no entry reads or writes a cell that another one writes, from `thread_tuning().parallel_replay_min_entries` entries.
- **Flux tables.** The loop over the rows of a flux table adds the contribution of an interface to the two cells it touches, and the round-off depends on the order of these sums. For a `thread_safe` kernel, the threads share out the cells, in bands (`flux_bands.hpp`): a band visits the interfaces that touch its cells in the order of the table and writes its own cells only (`accumulate_flux_segment`, shared with the sequential loop), so the sums are made in the sequential order for any number of threads. The interfaces between two bands are computed twice. A flux table itself is recorded by parts (the interfaces of a level, the level jumps, the boundary), one thread per part, the parts put end to end in order.

Without OpenMP or with one thread, every one of these runs the sequential code.

(reference-entry-tables-emit)=

### What `produce` emits to

`produce` receives an `emit` object with three operations:

| Operation | Effect |
| --- | --- |
| `emit(entry)` | delivers a complete entry |
| `emit.new_range()` | returns a `PoolRange{first = pool.size(), count = 0}`: an empty range at the end of the pool |
| `emit.add(range, index)` | appends `index` to the pool and increments `range.count` |

The two implementations share `detail::PoolWriter`, which holds `new_range` and `add`, and differ by `emit(entry)` only:

- `detail::EntryRecorder` pushes the entry into the table being recorded;
- `detail::EntryForwarder` calls the kernel at once.

Its pool lives for the whole traversal, as the pool of a table does, so that a range opened before an `emit` stays valid until the end.

```{diagram}
:svg: figures/entry_tables_pool.svg

A children table records three cells: each entry keeps a `PoolRange` into the pool. Below, the overlap that `emit.add()` asserts against.
```

An entry keeps positions in the pool, never pointers: the pool may be reallocated while it grows.
`add` always appends at the end of the pool, so a family fills one range at a time: it opens a range, adds its indices, then opens the next.
Two ranges opened before being filled would start at the same position; `add` asserts against it in Debug builds.

`detail::call_kernel` calls `kernel(entry, pool)` when the kernel takes the pool, `kernel(entry)` otherwise.

(reference-entry-tables-generic)=

## Generic tables

### `Table` and its key

`samurai::table(set_fn, family)` returns a `Table<SetFn, Family>`.
`table(parameters...)` returns the key of the table for these parameters, a `detail::table_key<SetFn, Family, Params...>`:

```text
table_key<SetFn, Family, Params...>
  family_holder<Family>     the family, omitted when it is empty
  params_holder<n_slots>    std::array<std::size_t, n_slots>, omitted when there are none
```

Empty bases add no bytes, so a table without parameters and with a stateless family has an empty key.
The type of the key carries the type of the set function (each lambda has its own type) and the types of the parameters.

`key.produce(mesh, emit)` decodes the parameters, calls `SetFn{}(mesh, params...)` and passes the set to `family.record(mesh, set, emit, params...)`.
`for_each_entry(mesh, key, kernel)` builds the visitor once, `family.visitor(params...)`, and calls it on each row: `visit(row, pool, kernel)`.

The set function and the stencil function of a stencil table are default-constructed at each use, which is why they must be empty and default-constructible: `Table` and `StencilFnFamily` refuse a capture, and a capture-default such as `[&]` (which makes a lambda not default-constructible even when it captures nothing), with a `static_assert`.
A capture would also hide from the key what the set depends on.

### Parameters

`detail::parameter<P>` says how a parameter is kept in the key:

| Type of the parameter | Slots | Decoded as |
| --- | --- | --- |
| integer or enumeration | 1 | `static_cast<P>` |
| `std::array<I, N>`, `I` an integer | `N` | the same array |
| `xt::xtensor_fixed<I, xt::xshape<N>>` (`DirectionVector<N>` among them) | `N` | the same array |

A slot is one `std::size_t`: an integer type wider than `std::size_t`, such as `__int128`, fails a `static_assert`.
`detail::table_parameter` evaluates an xtensor expression such as `-dir` with `xt::eval` before keeping it: the key of `t(level, -dir)` is the key of `t(level, DirectionVector<dim>(-dir))`.
Any other type fails a `static_assert`.

The type of a parameter is part of the type of the key: a level given once as `std::size_t` and once as `int` names two tables.
To accept another kind of parameter, add a specialization of `detail::parameter` with `slots`, `encode(p, code)` and `decode(code)`, and keep the encoding injective: two parameters that select different sets must give different slots.

### `for_each_table_interval`

`for_each_table_interval(mesh, set, f)` calls `f(mesh_interval)` on the intervals of `set`, through `for_each_meshinterval<Mesh::mesh_interval_t>`.
When `set` is a level cell array, it wraps it in `self(set)` first.
Both families traverse their set with it, and so should any family.

(reference-entry-tables-family)=

## Family contract

A family is a trivially copyable struct whose data members are 8-byte integers: it is part of the key, compared by its bytes.
`Table` copies it into each key: a family needs no default constructor and may have `const` members. An empty family is a private base of the key, which keeps the key without padding: it must not be `final`.

```c++
struct my_family
{
    template <class... Params>
    using row_type = ...; // what the table keeps, trivially copyable

    template <class Mesh, class Set, class Emit, class... Params>
    void record(const Mesh& mesh, Set& set, Emit& emit, const Params&... params) const;

    template <class... Params>
    auto visitor(const Params&... params) const; // returns visit(row, pool, kernel)
};
```

- `row_type` may depend on the parameters, as it does for a stencil computed from them.
- `record` traverses `set` with `for_each_table_interval` and emits rows. A row with a variable number of cells keeps a `PoolRange`, filled with `emit.new_range()` and `emit.add()`.
- `visitor` returns a callable `visit(row, pool, kernel)` that calls `kernel` once per cell of the row, with what the family presents; it reads ranges with `cells_of(pool, range)`.
- `row_separable`, optional, says that `record` is a single traversal of `set` with `for_each_table_interval`, emitting rows in its order, without pool, and using `set` for nothing else: the table can then be recorded by chunks of rows (see {ref}`Threads <reference-entry-tables-threads>`).

A family decides the granularity of its rows.
A row that covers consecutive cells keeps the table small and the kernel loop tight; a row per cell is simpler and fits entries of variable size.

The family `EachCell` of the {doc}`how-to <../howto/entry_tables>` (`docs/source/howto/snippet/entry_tables/entry_table.cpp`), one row per interval and one cell per kernel call, is a complete minimal example; `CellFamily` in `tests/test_stencil_table.cpp` is the same family, under test.

(reference-entry-tables-stencil)=

## Stencil family

### Stencils

A `Stencil<N, dim>` lays `N` cells on the level of the cell of the set.
A `LevelStencil<N, dim>` adds a level shift per cell: cell `k` is `level_shift[k]` levels finer (positive) or coarser (negative), at `offsets(k, .)` from the position of the cell at that level, $x \, 2^{s}$ for a finer level and $\lfloor x / 2^{-s} \rfloor$ for a coarser one (`detail::shifted_position`).
A `Stencil` is handled as a `LevelStencil` with zero shifts (`detail::as_level_stencil`).

`stencil_table(set_fn, stencil)` accepts:

| Stencil | Family | Kept in the key |
| --- | --- | --- |
| a `Stencil` or a `LevelStencil` value | `StencilFamily<N, dim, skip>` | the shifts and the offsets |
| a lambda without captures, from the parameters to a stencil | `StencilFnFamily<StencilFn, skip>` | nothing: the parameters name the table |

A stencil function returns a `Stencil`, a `LevelStencil` or a type derived from one of them, and runs when the table is recorded.
When it returns a `LevelStencil`, `visitor` runs it again at each call, for the shifts; when it returns a `Stencil`, the shifts are zero and it does not run.

### Rows

A stencil table keeps `detail::StencilRow<N, dim>`:

```c++
struct StencilRow
{
    std::size_t len;                       // consecutive cells of the set along x
    std::array<std::ptrdiff_t, dim> first; // coordinates of the first one
    std::array<std::size_t, N> at;         // storage index of each stencil cell of the first one
};
```

The cell `x` of the row has its stencil cell `k` at the storage index `at[k] + shifted_position(x, shift[k]) - shifted_position(first[0], shift[k])`.
A row is valid only when this formula holds for all its cells, that is when each stencil cell stays in one interval of the reference mesh along the row.

### Recording

`detail::record_stencil_rows` checks that the stencil has the dimension of the mesh (`static_assert`), then, for each interval of the set:

1. It checks that every stencil cell falls on a level of the reference mesh; otherwise the interval gets no row with `MissingCells::skip`, or the table throws.
2. It builds one `detail::RowLookup` per row of the reference mesh that the stencil reaches.
   Stencil cells with the same shift and the same offsets along $y$ and $z$ share their lookup.
   A `RowLookup` finds the intervals of one row of a level cell array, and tries the last interval found first, since the lookups go along increasing $x$.
3. When the stencil cells of the first and of the last cell of the interval each sit in one interval of their row, so do those of every cell between them: the interval is one row.
4. Otherwise, it looks each cell up and starts a new row whenever a stencil cell changes interval, which happens across a gap of the reference mesh.
   A cell with a missing stencil cell gets no entry with `MissingCells::skip`; without it, the table throws.

```{diagram}
:svg: figures/entry_tables_stencil_rows.svg

A stencil that reaches across a gap of the reference row. The cells whose stencil cell falls in the gap get no entry, and the cell after them starts a new row: its stencil cell is in another interval.
```

### Visitor

```{diagram}
:svg: figures/entry_tables_level_shifts.svg

The stencil cells of six consecutive cells of a row, for a shift of +1, 0 and -1.
```

`detail::StencilVisitor` gives the kernel a `StencilEntry<N, dim>` per cell, as a `const` reference:

- `s[k]` is the `CellRef` of the stencil cell `k`;
- `s.indices` holds their storage indices and `s.coords` the coordinates of the cell of the set.

On one level, the visitor increments every index by one from a cell to the next.
With level shifts, a stencil cell `s` levels finer moves by $2^{s}$ cells, and a stencil cell `s` levels coarser moves by one cell every $2^{s}$ cells.
The entry is reused from one cell to the next: it is valid only during the call of the kernel.

(reference-entry-tables-children)=

## Children family

`children_table(set_fn, max_depth)` gives each cell of the set with its children in the reference mesh, one level down or, when it has none there, up to `max_depth` levels down.

It keeps one `detail::ChildrenTableEntry{cell, children}` per cell, `children` being a `PoolRange`.
`ChildrenFamily::record` looks up, for each interval of the set:

- the row of the interval in the reference mesh, for the storage index of each cell: a cell outside the reference mesh throws;
- the rows of the children `depth` levels down, built the first time that depth is needed, the last direction changing slowest.

The children come in the order of a set traversal, $x$ fastest.
The visitor gives the kernel a `ChildrenEntry{cell, children}`, `children` being a `CellRange` over the pool.

(reference-entry-tables-cells)=

## Cell references

### Scalar and vector fields

`field[CellRef{index}]` reads the storage of the field at `index`:

- on a scalar field, it returns a reference to the value;
- on a vector field, it returns a `CellProxy<T, n_comp>` over the `n_comp` values of the cell, at `data() + index * n_comp`.

The proxy assumes that the values of a cell are contiguous in the storage (array of structures), which the xtensor container provides and the Eigen container provides once it stores its rows in row-major order ([#835](https://github.com/hpc-maths/samurai/pull/835)).

### The proxy is a temporary

```{diagram}
:svg: figures/entry_tables_proxy.svg

The storage of a vector field and the proxy of one of its cells; what the proxy accepts as a temporary, and what it refuses once named.
```

A named proxy would alias the cell where the same code on a scalar field copies the value.
Every member of `CellProxy` is `&&`-qualified, and every operation takes its operands by value.
A temporary `u[c]` is passed without a copy, by guaranteed copy elision, while a named proxy, even through `std::move`, needs the copy constructor of `CellProxy`, which is deleted; `CellProxy` has no move constructor either.
So no operation accepts a named proxy:

| Code | Result |
| --- | --- |
| `u[c] = v[a] - v[b];` | the components of `c`, written one by one |
| `u[c][0]` | a reference to the component 0 |
| `CellValue<double, n> w = v[a];` | a copy of the values |
| `cell_value_t<decltype(v)> w = v[a];` | the same copy, a number for a scalar field |
| `auto p = v[a]; p[0]; p + w; w = p; w = std::move(p);` | does not compile |

`operator[]` is the public, `const&&`-qualified access to a component.
Inside the operators, the parameter holding a proxy is an lvalue, so they read the components through the private `at(c)`, by way of `detail::CellAccess`.
Taking the operands by value also copies a number operand once: `v[c] /= v[c][0]` divides every component by the first one as it was before the call.

### Arithmetic

`+`, `-`, `*`, `/` and the compound assignments take cells (values or temporary proxies) and numbers, component by component; a number stands for the same number in each component.
`detail::componentwise` types each component of the result as the same expression on numbers, integral promotion included, so that `(v[a] + v[b]) / 2` on `std::uint8_t` gives the result of the scalar code.

The concept `detail::cell_operands<A, B>` keeps an operator only when one operand at least is a cell and the cells have the same size; otherwise the operator leaves the overload set.
`zero_value(field)` is a zero of the type of one cell: a number, or a `CellValue` of `n_comp` zeros.

(reference-entry-tables-errors)=

## Errors

| Situation | Behavior |
| --- | --- |
| a set function or a stencil function with captures, or written with a capture-default (`[&]`, `[=]`) | `static_assert` |
| a parameter that is not an integer, an enumeration or an array of integers, or wider than `std::size_t` | `static_assert` |
| a stencil whose dimension is not the dimension of the mesh | `static_assert` |
| a stencil cell outside the reference mesh, or on a level it does not have | `std::out_of_range` naming the cell; no entry with `MissingCells::skip` |
| a cell of a children table outside the reference mesh | `std::out_of_range` |
| two pool ranges filled at the same time | `assert` in Debug builds |
| a named `CellProxy` used by an operation | does not compile |

An exception thrown while a table is recorded leaves the store without that table: the next call records it again.
With tables, no kernel has run when the exception comes out; without tables, the kernel has already run on the rows emitted before the cell that throws.

(reference-entry-tables-tests)=

## Tests

| File | What it checks |
| --- | --- |
| `tests/test_entry_table.cpp` | the engine with keys written by hand: the same entries with and without tables, one table per key, eight threads, copy, move and swap of the store |
| `tests/test_stencil_table.cpp` | the families: the cells of `for_each_stencil` in 1D, 2D and 3D, periodic or not; `LevelStencil`; `MissingCells::skip` and the exceptions; parameters; a family written in the test; cell references |
| `tests/entry_table_test_utils.hpp` | what the tests share: `WithEntryTables`, `fill_all`, `same_bits`, `with_adapted_field` |

Each test of the families runs with and without tables, through `WithEntryTables`, which overrides `SAMURAI_ENTRY_TABLES`; the tests that count recordings run with tables only.
A change to a family is checked by comparing what the table gives with what the operation it replaces gives, bit for bit, on an adapted mesh.

(reference-entry-tables-limits)=

## Known limits

These limits follow from the design described above; each is a starting point for an improvement.

- **Tables depend on the mesh only.** A set that depends on the values of a field, such as the cells where `u > 0`, cannot be kept: nothing drops the table when the field changes.
- **No captures.** A set function receives everything through its parameters. Allowing captures by value would need to tell them from captures by reference, and from captured pointers, which C++20 cannot do. A table owned by the user, recorded for one mesh and recorded again when a generation counter of the mesh changes, would accept any lambda.
- **The type of a parameter names the table.** Normalizing every integer to one type would merge them, at the price of implicit conversions in the call to the set function.
- **Stale tables after an in-place change.** A change to the mesh through a non-const accessor does not empty the store: the user calls `clear_entry_tables()`. Making the members a table depends on immutable, or giving the mesh a generation counter that the tables check, would remove this step.
- **Recording cost.** A table is recorded once per key and per mesh, and twice when two threads ask for it at the same time. The path without tables keeps the whole pool during the traversal, as large as the pool of the table.
- **Stencil functions returning a `LevelStencil`** run at each call, for the shifts of the visitor.
- **Named cells.** A generic function cannot take a cell of a vector field as a parameter, since a named proxy is refused: it takes a copy, `cell_value_t<Field>`, and writes through the field and a `CellRef`.
- **Comparisons and functions of cells.** `<`, `std::abs` and the like apply to one component at a time.
