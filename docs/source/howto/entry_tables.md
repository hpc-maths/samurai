# How-to: run a kernel on the cells of a set expression with an entry table

This guide shows how to run a computation again and again on the cells a set expression selects, without traversing the set expression each time.
You describe the cells once, in a table, and write a kernel that is called once per cell.
The mesh keeps what the traversal gives and hands it back at each call.
The ghost update of {{ project }} fills its ghosts this way.

## Before you start

- You have a mesh and a field. See the {doc}`mesh how-to <mesh>` and the {doc}`field how-to <field>`.
- You know how to build a set expression. See the {doc}`set algebra reference <../reference/subset>`.
- Your computation runs many times between two changes of the mesh. A table is recorded the first time it is asked for, and dropped when the mesh rebuilds its cells: it pays off when it is read more than once.
- Your set expression depends on the mesh and on a few parameters only: integers (a level, a number of layers) or directions.

The examples come from one program, `docs/source/howto/snippet/entry_tables/entry_table.cpp`, built with `-DBUILD_SNIPPETS=ON`.
Include `samurai/stencil_table.hpp` to use entry tables.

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
The kernel is called once per cell of the set, with the cells of its stencil: `s[0]`, `s[1]`, ... in the order of the stencil.
Read and write any field of the mesh with `field[s[k]]`.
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
They take part in sums, differences and products by a number component by component, and an assignment copies them, so the same kernel works on scalar and vector fields.
To start a sum, use `samurai::zero_value(field)`: a number for a scalar field, `n_comp` numbers for a vector field.

A direction can be a parameter of a table too: declare it as `samurai::DirectionVector<dim>` in the set function, and pass it to the table.

## Give each cell with its children

`samurai::children_table<dim>(set_function, max_depth)` gives each cell of the set with its children in the reference mesh, one level down.
When a cell has no children there and `max_depth` is 2 or more, it gets its children up to `max_depth` levels down instead.
The kernel receives `e.cell` and `e.children`, a range of cells:

```{literalinclude} snippet/entry_tables/entry_table.cpp
  :language: c++
  :start-at: // The cells of the reference mesh
  :end-at: means of children
  :dedent:
```

The children come in the order of a set traversal: $x$ fastest.

## Run without tables

Set the environment variable `SAMURAI_ENTRY_TABLES` to `0` to make every `for_each_entry` traverse its set expression at each call:

```bash
SAMURAI_ENTRY_TABLES=0 ./my_program
```

The kernel and the results are the same; only the time changes.
This is the way to compare both paths, or to save the memory of the tables.
In a program, `samurai::entry_tables_enabled() = false;` does the same for the calls that follow: the tables already recorded stay in their mesh until it rebuilds its cells.
Set it before any thread calls `for_each_entry`.

## Know when a table is dropped

A mesh empties its tables each time it rebuilds its cells or the meshes of its neighbours: after a mesh adaptation or a load balancing, the next call records the table again.
A copy of a mesh starts without tables, and a swap of two meshes swaps their tables.

A table does not follow a change made to the mesh through its non-const accessors, such as `mesh.cfg()`.
Change the configuration of a mesh before the first call to `for_each_entry`.

## Next steps

- {doc}`Loop over cells <loop>`: the loops to use when the computation runs once.
- {doc}`Set algebra reference <../reference/subset>`: the set expressions a table can select.
- {doc}`Measure execution time <timers>`: find the computations worth a table.
