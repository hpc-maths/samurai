# Solveurs PETSc

Cette page documente les solveurs PETSc de {{ project }}, qui résolvent l'équation implicite $D(x) = b$ pour un opérateur discret $D$ construit comme dans {doc}`schemes`.
`samurai::petsc::solve(D, x, b)` construit un solveur et effectue une seule résolution ; `samurai::petsc::make_solver(D)` renvoie le solveur, ce qui vous permet de le configurer puis de résoudre plusieurs fois avec une matrice assemblée une seule fois.
`make_solver` choisit la classe du solveur selon le type du schéma : `samurai::petsc::LinearSolver` pour un schéma linéaire, `samurai::petsc::NonLinearSolver` (un solveur de Newton SNES de PETSc) pour un schéma non linéaire, `samurai::petsc::NonLinearLocalSolvers` pour un schéma non linéaire par cellule dont le stencil se réduit à une cellule, et les solveurs par blocs pour un opérateur par blocs.
Les solveurs sont disponibles lorsque le programme est compilé avec `SAMURAI_WITH_PETSC` défini ; incluez `samurai/schemes/fv.hpp`.
Pour des exemples, consultez la {doc}`référence des schémas volumes finis <../reference/finite_volume_schemes>` et la {doc}`référence des schémas locaux <../reference/local_schemes>`.

## Résoudre et créer un solveur

`solve(D, x, b)` lève `std::runtime_error` lorsque le solveur diverge.
Un schéma fondé sur des flux exige des conditions aux limites attachées à l'inconnue `x`.
Pour un opérateur par blocs, `make_solver<BlockAssemblyType::NestedMatrices>(block_operator)` assemble une matrice PETSc par bloc au lieu d'une matrice monolithique ; `make_nonlinear_solver` utilise le solveur non linéaire par blocs pour un opérateur par blocs linéaire.

```{doxygenfile} solver_helpers.hpp
:sections: innernamespace func
```

```{doxygenenum} samurai::petsc::BlockAssemblyType
```

## Solveurs linéaires

`LinearSolver` assemble la matrice du schéma au premier appel à `solve` (ou à `setup`) et résout avec un KSP de PETSc.
Les fonctions de rappel `configure`, `after_matrix_assembly` et `after_setup` donnent accès au KSP, à son préconditionneur et à la matrice ; `configure` s'exécute avant `KSPSetFromOptions`, si bien que les options PETSc passées en ligne de commande l'emportent.

```{doxygenclass} samurai::petsc::LinearSolver
:members: LinearSolver, set_unknown, solve
:undoc-members:
```

```{doxygenclass} samurai::petsc::LinearSolverBase
:members: configure, after_matrix_assembly, after_setup, Ksp, setup, iterations, reset, set_scheme
:undoc-members:
```

## Solveurs non linéaires

`NonLinearSolver` résout avec un SNES de PETSc, à partir de l'estimation initiale contenue dans l'inconnue.
Lorsque le SNES diverge, il lève `std::runtime_error`, sauf si `stop_program_on_divergence(false)` a été appelé.
`monitor`, s'il est défini, est appelé à chaque itération de Newton avec le numéro d'itération, la norme du résidu et le champ résidu.

```{doxygenclass} samurai::petsc::NonLinearSolver
:members: NonLinearSolver, set_unknown, solve
:undoc-members:
```

```{doxygenclass} samurai::petsc::NonLinearSolverBase
:members: configure, after_matrix_assembly, monitor, Snes, stop_program_on_divergence, setup, iterations, reset, set_scheme
:undoc-members:
```

`NonLinearLocalSolvers` résout un schéma local non linéaire avec un SNES indépendant par cellule, de taille égale au nombre de composantes du champ.

```{doxygenclass} samurai::petsc::NonLinearLocalSolvers
:members: NonLinearLocalSolvers, configure, set_unknown, solve, setup, reset
:undoc-members:
```

## Solveurs par blocs

Les solveurs par blocs résolvent un système construit par `samurai::make_block_operator`.
`set_unknowns(u_1, ..., u_n)` prend un champ inconnu par colonne de blocs, et `solve(b_1, ..., b_n)` un champ second membre par ligne de blocs.

```{doxygenclass} samurai::petsc::LinearBlockSolver
:members: LinearBlockSolver, set_unknowns, set_unknown, solve, set_pc_fieldsplit
:undoc-members:
```

```{doxygenclass} samurai::petsc::NonLinearBlockSolver
:members: NonLinearBlockSolver, set_unknowns, set_unknown, solve
:undoc-members:
```
