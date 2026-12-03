# How-to: run a kernel on the cells of a set expression with an entry table

This guide shows how to run a computation again and again on the cells a set expression selects, without traversing the set expression each time.
You describe the cells once, in a table, and write a kernel that is called once per cell.
The mesh keeps what the traversal gives and hands it back at each call.
The ghost update of {{ project }} fills its ghosts this way.

## Before you start

- You have a mesh and a field. See the {doc}`mesh how-to <mesh>` and the {doc}`field how-to <field>`.
- You know how to build a set expression. See the {doc}`set algebra reference <../reference/subset>`.
- Your computation runs many times between two changes of the mesh. A table is recorded the first time it is asked for, and dropped when the mesh rebuilds its cells: it pays off when it is read more than once.
- Your set expression depends on the mesh and on a few parameters only: integers (a level, a number of layers), enumerations, or fixed-size arrays of integers such as directions.

The examples come from one program, `docs/source/howto/snippet/entry_tables/entry_table.cpp`, built with `-DBUILD_SNIPPETS=ON`.
Include `samurai/tables.hpp` to use entry tables.

## Describe a stencil table

A stencil table lays a stencil on each cell of a set expression.
Create it with `samurai::stencil_table(set_function, stencil)`:

- `set_function` builds the set expression from the mesh and the parameters of the table. It must be a lambda without captures: pass what the set depends on as parameters, so that the table only depends on the mesh and on them.
- `stencil` gives the cells of an entry, as offsets from the cell of the set. The order of the offsets is the role of each cell in the kernel.

The following table selects, at one level, the cells whose next cell along $x$ is also a cell, and gives each of them with its next cell:

```{literalinclude} snippet/entry_tables/entry_table.cpp
  :language: c++
  :start-at: // The cells of one level
  :end-before: auto du
  :dedent:
```

## Run a kernel on a table

Call `samurai::for_each_entry(mesh, table(parameters...), kernel)`.
The parameters are given to the set function after the mesh, here the level.
A parameter keeps the type you give it, and the type is part of the name of the table: give a level always with the same type, such as `std::size_t`, or the same table is recorded once per type.
The kernel is called once per cell of the set, with the cells of its stencil: `s[0]`, `s[1]`, ... in the order of the stencil.
Read and write any field of the mesh with `field[s[k]]`.
The fields need not share the mesh of the table: a field is read through the storage indices of the table, so give the kernel only fields whose mesh has the same cells as the mesh of the table, such as fields built on that mesh or on a copy of it.
An entry `s` is valid only during the call of the kernel that receives it: copy what you need, never a reference to `s` or to its cells.
Here the kernel computes, for each cell, the difference with its next cell, three times in a row:

```{literalinclude} snippet/entry_tables/entry_table.cpp
  :language: c++
  :start-at: // the kernel: the difference
  :end-at: differences per step
  :dedent:
```

The first call for a level records its table.
The next calls read the table: the set expression is not traversed again.
The cells come in the order of the set traversal.

For a vector field, `field[s[k]]` gives the `n_comp` values of the cell.
They take part in `+`, `-`, `*` and `/`, with another cell or with a number, component by component and in the type the same expression has on numbers.
An assignment, or a compound assignment such as `+=`, writes each component, and a number assigned to a cell goes to each of its components.
So a kernel written with these operations works on scalar and vector fields alike.

`field[s[k]]` refers to the values in the field, and is only usable in the expression where it appears: with `auto v = field[s[k]];`, no operation accepts `v` for a vector field, not even through `std::move(v)`.
To keep a copy, give its type: `samurai::cell_value_t<decltype(field)> v = field[s[k]];` is a number for a scalar field and a `samurai::CellValue` of `n_comp` numbers for a vector field, so the same kernel works on both.
To start a sum, use `samurai::zero_value(field)`: a number for a scalar field, `n_comp` numbers for a vector field.
Comparisons and functions such as `std::abs` take one component at a time: `field[s[k]][c]`.

A fixed-size array of integers can be a parameter too, such as a direction: declare it as `samurai::DirectionVector<dim>` (or `std::array<int, n>`) in the set function, and pass it to the table.
An xtensor expression such as `-dir` is evaluated first, and names the same table as its value.

If the set function needs a temporary level cell array, return the level cell array built from the set expression, `lca_type(expression)`: an expression must not refer to a level cell array that dies with the function.

## Pass values as parameters, not as captures

The mesh finds a table by its set function and its parameters.
A value the set function captured would be hidden from that name: the table recorded for one value would be read back for another, without any error.
This is why the set function and the stencil function of a table must not capture anything.

```c++
int layer = 1;
auto t    = samurai::stencil_table( // does not compile: the set function captures layer
    [&](const auto& mesh, std::size_t level)
    {
        // ... uses layer
    },
    stencil);
```

Pass the value as a parameter instead, and capture it, if you need to, in a lambda around the table: that lambda only builds the name of the table, so it can capture what it wants.

```c++
auto t = samurai::stencil_table(
    [](const auto& mesh, std::size_t level, int layer)
    {
        // ... uses layer
    },
    stencil);

int layer     = 1;
auto at_layer = [&](std::size_t level)
{
    return t(level, layer);
};
samurai::for_each_entry(mesh, at_layer(level), kernel); // the table of layer 1
layer = 2;
samurai::for_each_entry(mesh, at_layer(level), kernel); // the table of layer 2
```

## Reach cells at other levels

A `samurai::LevelStencil<N, dim>` gives each cell of the stencil a level shift: `level_shift[k]` levels finer (positive) or coarser (negative).
Its offsets start from the position of the cell at that level: $2^{shift} x$ for a finer level, $x / 2^{-shift}$ rounded down for a coarser one.
For instance, the cell and its parent:

```c++
samurai::LevelStencil<2, dim> cell_and_parent{{0, -1}, {}};
cell_and_parent.offsets.fill(0);
```

`s.coords` gives the coordinates of the cell of the set, to tell the children of a parent apart.

The set function must select cells whose stencil cells are all in the reference mesh: the table throws `std::out_of_range`, naming the cell, otherwise.
When a cell of the stencil may be missing, pass `samurai::MissingCells::skip` as last argument of `stencil_table`: the cells whose stencil is not complete get no entry.

## Compute the stencil from the parameters

When the stencil depends on the parameters of the table, give a function in place of the stencil: a lambda without captures that takes the parameters, without the mesh, and returns a `Stencil` or a `LevelStencil`.

```c++
auto layered = samurai::stencil_table(set_function,
                                      [](std::size_t level, std::size_t layer)
                                      {
                                          samurai::Stencil<2, dim> stencil{};
                                          stencil(1, 0) = static_cast<int>(layer);
                                          return stencil;
                                      });
```

The parameters alone then name the table.
The function runs when the table is recorded; a function that returns a `LevelStencil` also runs at each call, for the level shifts of the kernel, so keep it cheap.

## Give each cell with its children

`samurai::children_table(set_function, max_depth)` gives each cell of the set with its children in the reference mesh, one level down.
The cells of the set must be cells of the reference mesh: the table throws `std::out_of_range` otherwise.
When a cell has no children there and `max_depth` is 2 or more, it gets its children up to `max_depth` levels down instead.
The kernel receives `e.cell` and `e.children`, a range of cells:

```{literalinclude} snippet/entry_tables/entry_table.cpp
  :language: c++
  :start-at: // The cells of the reference mesh
  :end-at: means of children
  :dedent:
```

The children come in the order of a set traversal: $x$ fastest.
Like a stencil entry, `e` and its range of children are valid only during the call of the kernel.

## Write another family

`stencil_table` and `children_table` are shorthands for `samurai::table(set_function, family)`, with the stencil and children families of `samurai/tables/stencil.hpp` and `samurai/tables/children.hpp`.
When neither fits, write your own family: a trivially copyable struct whose data members are 8-byte integers, with three member functions or types.
The table only copies the family into its keys: it needs no default constructor, and its members may be `const`.

- `row_type` is what the table keeps, a trivially copyable struct.
- `record` traverses the set with `samurai::for_each_table_interval(mesh, set, f)` and emits the rows with `emit(row)`.
- `visitor` returns what calls the kernel on a row, `visit(row, pool, kernel)`.

The following family gives the kernel each cell of the set, one at a time.
A row is an interval of the set, kept as the storage index of its first cell and its length:

```{literalinclude} snippet/entry_tables/entry_table.cpp
  :language: c++
  :start-at: // A family
  :end-before: int main
```

A table of this family selects its cells with a set function, as any other table, here without parameters:

```{literalinclude} snippet/entry_tables/entry_table.cpp
  :language: c++
  :start-at: // A table of the family above
  :end-at: cells at the finest level
  :dedent:
```

A row with a variable number of cells keeps a `samurai::PoolRange`: `record` fills it with `emit.new_range()` and `emit.add(range, index)`, one range at a time, and the visitor reads it with `samurai::cells_of(pool, range)`.
The {doc}`entry tables reference <../reference/entry_tables>` details this contract, and the two families of the library are examples of it.

## Run a kernel on a table by several threads

With OpenMP, `samurai::for_each_entry_parallel(mesh, table(parameters...), kernel)` shares the entries of a table out between the threads: the kernel is then called by several threads at once.
Use it only when the entries are independent: no entry reads or writes a cell that another entry of the table writes.
The kernel must not throw.
The result is then the one of `for_each_entry`, whatever the number of threads.

It runs `for_each_entry`, one entry after the other, with one thread, inside a parallel region, when the tables are disabled, and for a table smaller than a few hundred entries, where opening a parallel region costs more than it saves.

A family can also let the mesh record its tables by several threads: give it `static constexpr bool row_separable = true;` when `record` makes a single traversal of `set` with `samurai::for_each_table_interval`, emits its rows in the order of that traversal, without `emit.new_range()` nor `emit.add()`, and uses `set` for nothing else.
The library then records such a table by chunks of rows of the traversal and puts the chunks end to end: the table is the same, row for row.
The stencil family is row separable; a family that uses the pool is not, and does not compile when the library records it this way.

## Run without tables

Set the environment variable `SAMURAI_ENTRY_TABLES` to `0` to make every `for_each_entry` traverse its set expression at each call:

```bash
SAMURAI_ENTRY_TABLES=0 ./my_program
```

The kernel and the results are the same; only the time changes.
The one exception is a table that throws, for an incomplete stencil or a cell outside the reference mesh: with tables, no kernel has run when the exception comes out, while without tables the kernel has already run on the cells before the one that throws.
This is the way to compare both paths, or to save the memory of the tables.
In a program, `samurai::set_entry_tables_enabled(false);` does the same for the calls that follow, from any thread: the tables already recorded stay in their mesh until it rebuilds its cells.

## Know when a table is dropped

The tables of a mesh leave with its cells: after a mesh adaptation or a load balancing, which give the mesh new cells, the next call records the table again.
A copy of a mesh starts without tables, and a swap of two meshes swaps their tables.

A table does not follow a change made to the mesh through its non-const accessors, such as `mesh.cfg()` or `mesh[mesh_id_t::cells]`.
After such a change, call `mesh.clear_entry_tables()`: the next calls record the tables again from the new cells.

## Next steps

- {doc}`Loop over cells <loop>`: the loops to use when the computation runs once.
- {doc}`Set algebra reference <../reference/subset>`: the set expressions a table can select.
- {doc}`Entry tables reference <../reference/entry_tables>`: how the tables are recorded, stored and read, for contributors.
- {doc}`Measure execution time <timers>`: find the computations worth a table.
