# Guide pratique : résoudre un schéma implicite avec PETSc

Ce guide montre comment résoudre le système d'un schéma implicite avec [PETSc](https://petsc.org), en séquentiel ou avec MPI.
Vous construisez un solveur à partir d'un opérateur discret avec `samurai::petsc::make_solver`, vous le configurez dans le code ou en ligne de commande, vous résolvez, puis vous vérifiez que la résolution a convergé.
Les mêmes étapes s'appliquent aux schémas linéaires, aux schémas non linéaires (méthode de Newton) et aux systèmes par blocs à plusieurs champs inconnus.

## Avant de commencer

- PETSc et `pkg-config` sont installés, comme l'explique le {doc}`guide d'installation <installation>`.
- Votre programme est compilé avec la prise en charge de PETSc :
  - dans votre propre projet CMake, mettez `SAMURAI_WITH_PETSC` à `ON` avant `find_package(samurai)`, comme l'explique le {doc}`guide CMake <cmake>`. Cette option définit la macro `SAMURAI_WITH_PETSC` et lie PETSc, trouvé par `pkg-config` ;
  - dans l'arborescence des sources de samurai, `-DWITH_PETSC=ON` compile les démos et les tests qui utilisent PETSc.

  Lancez votre programme avec `--info` : la section `Build configuration` doit afficher `PETSc : ON`.
  Sans la prise en charge de PETSc, l'espace de noms `samurai::petsc` n'existe pas et les appels au solveur ne compilent pas.
- Vous incluez `samurai/schemes/fv.hpp` et disposez d'un opérateur discret à inverser : un opérateur fourni, tiré de la {doc}`référence des schémas volumes finis <../reference/finite_volume_schemes>` ou de la {doc}`référence des schémas locaux <../reference/local_schemes>`, ou un opérateur que vous avez écrit comme dans le {doc}`guide pratique sur les schémas volumes finis <fv_scheme>`.

Les exemples de ce guide se trouvent dans `docs/source/howto/snippet/petsc/`.
Chacun résout trois pas d'Euler implicite d'une équation de la chaleur sur un maillage 2D uniforme du carré unité, et affiche les itérations et le résidu de chaque résolution.
Dans l'arborescence des sources de samurai, `-DBUILD_SNIPPETS=ON` les compile si `-DWITH_PETSC=ON` est aussi défini.

## Transmettre la ligne de commande à PETSc

Appelez `samurai::initialize` avec `argc` et `argv`, puis `SAMURAI_PARSE`, au début de `main`, et `samurai::finalize` à la fin :

```{literalinclude} snippet/petsc/petsc_linear_heat.cpp
  :language: c++
  :start-at: int main
```

Dans une compilation avec PETSc, `samurai::initialize` appelle `PetscInitialize` avec `argc` et `argv`, ce qui initialise aussi MPI, et `samurai::finalize` appelle `PetscFinalize`.
samurai ignore les options qu'il ne connaît pas : les options PETSc (un seul tiret, comme `-ksp_type`) parviennent donc à PETSc et les options samurai (deux tirets, comme `--max-level`) à samurai.
La surcharge `samurai::initialize()` sans argument n'initialise pas PETSc : ne l'utilisez pas avec PETSc.

Créez les solveurs dans une fonction ou un bloc qui se termine avant `samurai::finalize`, comme le fait `solve_heat` ci-dessus.
Un solveur libère ses objets PETSc à sa destruction, et les libérer après `samurai::finalize` interrompt le programme, avec Open MPI sur le message `The MPI_Comm_get_attr() function was called after MPI_FINALIZE was invoked.`

Si le solveur doit vivre dans la même portée que `samurai::finalize`, appelez `solver.destroy_petsc_objects()` avant `samurai::finalize`, comme le font les démos de `demos/FiniteVolume/`.

## Résoudre un schéma linéaire

La fonction `solve_heat` résout $u_{n+1} + \Delta t\, \mathcal{D}(u_{n+1}) = u_n$ à chaque pas, où $\mathcal{D}$ est l'opérateur de diffusion :

```{literalinclude} snippet/petsc/petsc_linear_heat.cpp
  :language: c++
  :start-at: void solve_heat
  :end-before: int main
```

1. Associez des conditions aux limites au champ inconnu, ici `unp1`, comme l'explique le {doc}`guide pratique sur les conditions aux limites <bc>`.
   Le solveur les lit pour écrire les équations des cellules fantômes situées hors du domaine ; il ne gère que `samurai::Dirichlet` et `samurai::Neumann`.
   Le second membre `u` n'en a pas besoin.
2. Construisez l'opérateur discret à inverser, ici `A = id + dt * diff`.
   Ce n'est pas une matrice : le solveur en assemble la matrice PETSc.
3. Créez le solveur avec `samurai::petsc::make_solver(A)`.
   Pour un opérateur linéaire, il renvoie un `samurai::petsc::LinearSolver`, qui résout avec un KSP PETSc.
4. Donnez au solveur le champ inconnu avec `set_unknown`.
   Le solveur en garde une référence et y écrit la solution.
5. Appelez `solve(rhs)`.
   Le premier appel assemble la matrice et met en place le KSP ; les appels suivants les réutilisent.
   `solve(unp1, u)` définit l'inconnue et résout en un seul appel.

Pour une résolution unique, `samurai::petsc::solve(A, unp1, u)` crée un solveur, résout puis détruit le solveur.
Cette fonction assemble la matrice à chaque appel : gardez donc un objet solveur si vous résolvez plusieurs fois le même système.

## Configurer le solveur

Définissez le solveur par défaut de votre programme dans la fonction de rappel `configure`, comme le fait `solve_heat` avec une résolution directe par LU :

```{literalinclude} snippet/petsc/petsc_linear_heat.cpp
  :language: c++
  :start-at: solver.configure
  :end-at: };
  :dedent:
```

La fonction de rappel reçoit le KSP et son préconditionneur (PC), et s'exécute avant `KSPSetFromOptions`.
Les options de la ligne de commande remplacent donc les choix faits dans `configure`.
Sans `configure` ni option, les valeurs par défaut de PETSc s'appliquent : GMRES avec un préconditionneur ILU sur un processus, et Jacobi par blocs sur plusieurs (voir le [manuel KSP de PETSc](https://petsc.org/release/manual/ksp/)).

Pour passer à GMRES avec un préconditionneur de Jacobi sans recompiler, lancez :

```bash
./petsc_linear_heat -ksp_type gmres -pc_type jacobi \
                    -ksp_converged_reason
```

```{literalinclude} snippet/petsc/petsc_linear_heat_gmres_output.txt
  :language: text
```

Les chiffres du résidu dépendent de la bibliothèque BLAS qu'utilise PETSc ; la sortie les affiche donc sous la forme `x`.

Les options les plus courantes :

| Option | Effet |
| --- | --- |
| `-ksp_type <type>` | Méthode de Krylov : `gmres`, `cg` (matrices symétriques définies positives), `preonly` (applique le préconditionneur une fois, pour une résolution directe). |
| `-pc_type <type>` | Préconditionneur : `lu`, `ilu`, `jacobi`, `bjacobi`, `fieldsplit`... |
| `-ksp_rtol <tol>` | Tolérance relative de la méthode de Krylov, `1e-5` par défaut. |
| `-ksp_max_it <n>` | Nombre maximal d'itérations. |
| `-ksp_monitor` | Affiche la norme du résidu préconditionné à chaque itération. |
| `-ksp_monitor_true_residual` | Affiche les normes du résidu préconditionné et non préconditionné à chaque itération. |
| `-ksp_converged_reason` | Affiche pourquoi chaque résolution s'est arrêtée et après combien d'itérations. |
| `-ksp_view` | Affiche la configuration complète du solveur et de sa matrice. |
| `-help` | Affiche les options PETSc des objets créés par le programme. |

Le solveur non linéaire accepte les mêmes options pour la résolution linéaire de chaque itération de Newton, ainsi que les options `-snes_` présentées dans la [section suivante](#solve-a-non-linear-scheme).
Le [manuel de PETSc](https://petsc.org/release/manual/) les décrit toutes.

samurai désactive la vérification `-options_left` de PETSc : PETSc ne signale donc pas une option mal orthographiée, et `-ksp_tpye gmres` est ignorée sans message.
Lancez une fois le programme avec `-ksp_view` (ou `-snes_view`) pour vérifier que le solveur utilise la configuration demandée.

Le solveur donne aussi accès aux objets PETSc depuis le code :

- `solver.Ksp()` renvoie le KSP (`solver.Snes()` renvoie le SNES d'un solveur non linéaire) ;
- `after_matrix_assembly` est appelée avec le KSP, le PC et la matrice une fois la matrice assemblée ;
- `after_setup` est appelée une fois le KSP mis en place, pour les réglages qui demandent un préconditionneur déjà construit, comme les sous-solveurs d'un complément de Schur dans `demos/FiniteVolume/stokes_2d.cpp`.

## Résoudre un schéma non linéaire

Pour un opérateur discret construit à partir d'un schéma `SchemeType::NonLinear`, `samurai::petsc::make_solver` renvoie un `samurai::petsc::NonLinearSolver`, qui applique la méthode de Newton avec un SNES PETSc.
L'exemple `petsc_nonlinear_heat.cpp` remplace la diffusion par le flux non linéaire $u \nabla u$ de `demos/FiniteVolume/heat_nonlinear.cpp` :

```{literalinclude} snippet/petsc/petsc_nonlinear_heat.cpp
  :language: c++
  :start-at: auto u    =
  :end-at: // end of the time loop
  :dedent:
```

Les différences avec le cas linéaire sont les suivantes :

- La méthode de Newton part des valeurs du champ inconnu : définissez-les avant chaque `solve`, ici avec `unp1 = u`.
- L'affectation de champ `unp1 = u` copie les conditions aux limites de `u` avec ses valeurs, et remplace celles de `unp1`.
  Associez les mêmes conditions aux limites aux deux champs, comme le fait l'exemple, ou définissez l'itéré initial cellule par cellule.
- La fonction de rappel `configure` reçoit le SNES, le KSP des itérations de Newton et son PC.
- Le schéma a besoin d'une fonction jacobienne.
  Sans elle, l'assemblage lève `std::runtime_error` ; les options `-snes_mf` et `-snes_fd` calculent alors la jacobienne à sa place, comme l'explique la {doc}`référence des schémas volumes finis <../reference/finite_volume_schemes>`.
- `solve(rhs)` renvoie le `SNESConvergedReason` de PETSc, négatif lorsque la méthode de Newton a divergé.

Suivez les itérations de Newton avec `-snes_monitor` :

```bash
./petsc_nonlinear_heat -snes_monitor
```

```{literalinclude} snippet/petsc/petsc_nonlinear_heat_monitor_output.txt
  :language: text
```

PETSc affiche les normes avec 13 chiffres ; la sortie ci-dessus n'en garde que 6, ceux qui ne dépendent pas du processeur.

La norme du résidu décroît quadratiquement, signe d'une jacobienne correcte.
Les options SNES les plus courantes sont `-snes_type` (`newtonls` par défaut), `-snes_rtol`, `-snes_atol`, `-snes_max_it`, `-snes_monitor`, `-snes_converged_reason` et `-snes_view`.
Pour recevoir plutôt le résidu sous forme de champ samurai, définissez la fonction de rappel `monitor` du solveur : elle est appelée à chaque itération de Newton avec le numéro de l'itération, la norme du résidu et le champ du résidu.

Pour un schéma local non linéaire (un schéma `LocalCellSchemeConfig`), `make_solver` renvoie un `samurai::petsc::NonLinearLocalSolvers`, qui effectue une petite résolution de Newton par cellule, comme l'explique la {doc}`référence des schémas locaux <../reference/local_schemes>`.
Sur un champ scalaire, cette résolution ne compile pas ([#581](https://github.com/hpc-maths/samurai/issues/581)) : utilisez un champ vectoriel à une composante, comme le fait `demos/FiniteVolume/nagumo.cpp`.

## Résoudre un système par blocs

Lorsque le schéma couple plusieurs champs inconnus, construisez un opérateur par blocs avec `samurai::make_block_operator<rows, cols>`, en donnant les opérateurs discrets ligne par ligne.
L'exemple `petsc_block_system.cpp` couple deux équations de la chaleur par un terme d'échange linéaire :

```{literalinclude} snippet/petsc/petsc_block_system.cpp
  :language: c++
  :start-at: // u' = lap(u)
  :end-at: // end of the time loop
  :dedent:
```

- `set_unknowns` prend un champ inconnu par colonne de blocs, dans l'ordre.
- `solve` prend un champ de second membre par ligne de blocs.
- `samurai::petsc::make_solver(op)` assemble une seule matrice PETSc monolithique.
  `make_solver<NestedMatrices>(op)`, avec `NestedMatrices` issu de `samurai::petsc::BlockAssemblyType`, assemble à la place une matrice PETSc par bloc.
- `set_pc_fieldsplit(pc)` transforme le préconditionneur en field split PETSc, avec un split par champ inconnu.
  Appelez-la dans `after_matrix_assembly`, car une matrice imbriquée doit d'abord être assemblée.
  Chaque split prend le nom de son champ inconnu, ici `u` et `v`, ce qui donne les préfixes d'options `-fieldsplit_u_` et `-fieldsplit_v_` :

```bash
./petsc_block_system -ksp_converged_reason \
                     -fieldsplit_u_pc_type lu -fieldsplit_v_pc_type lu
```

```{literalinclude} snippet/petsc/petsc_block_system_output.txt
  :language: text
```

Avec les sous-solveurs par défaut (ILU sur chaque split), chaque pas demande 7 ou 8 itérations.
`demos/FiniteVolume/stokes_2d.cpp` configure un field split par complément de Schur pour le système de Stokes.

Si l'un des blocs est non linéaire, `make_solver` renvoie un `samurai::petsc::NonLinearBlockSolver`, qui applique la méthode de Newton au système entier, comme dans `demos/FiniteVolume/diff_heated_cavity.cpp`.
`samurai::petsc::make_nonlinear_solver(op)` utilise le solveur par blocs non linéaire pour un opérateur par blocs linéaire.

## Réutiliser le solveur dans une boucle en temps

Un solveur garde la matrice qu'il a assemblée, ce qui est correct tant que l'opérateur discret et le maillage ne changent pas.
Lorsque l'un d'eux change, signalez-le au solveur, comme le fait `demos/FiniteVolume/heat.cpp` :

- Lorsque l'opérateur discret change, par exemple parce que le dernier pas de temps est raccourci et que l'opérateur contient `dt`, transmettez le nouvel opérateur avec `set_scheme` :

  ```{literalinclude} ../../../demos/FiniteVolume/heat.cpp
    :language: c++
    :start-at: if (t > Tf)
    :end-before: std::cout << fmt::format("iteration
    :dedent:
  ```

- Lorsque le maillage change après une adaptation, appelez `reset` pour que le solveur assemble une nouvelle matrice sur le nouveau maillage :

  ```{literalinclude} ../../../demos/FiniteVolume/heat.cpp
    :language: c++
    :start-after: // Mesh adaptation
    :end-before: if (explicit_scheme)
    :dedent:
  ```

  Le champ inconnu doit lui aussi être redimensionné au nouveau maillage, ici avec `unp1.resize()`.

## Vérifier le résultat

Une résolution qui échoue lève `std::runtime_error` depuis `solve`, avec la raison donnée par PETSc :

```text
terminate called after throwing an instance of 'std::runtime_error'
  what():  Divergence of the solver (DIVERGED_ITS)
```

Les solveurs non linéaires lèvent de la même façon `Divergence of the non-linear solver (...)`.
Pour traiter vous-même l'échec, par exemple pour recommencer avec un pas de temps plus petit, appelez `solver.stop_program_on_divergence(false)` sur un solveur non linéaire et testez la raison que renvoie `solve`, comme le fait `petsc_nonlinear_heat.cpp` :

```bash
./petsc_nonlinear_heat -snes_max_it 1
```

```{literalinclude} snippet/petsc/petsc_nonlinear_heat_diverged_output.txt
  :language: text
```

Une résolution qui ne lève pas d'exception a satisfait le critère d'arrêt de PETSc, mais ce critère n'est pas forcément celui dont vous avez besoin.
Par défaut, les méthodes de Krylov s'arrêtent lorsque la norme du résidu préconditionné du système entier, lignes des cellules fantômes comprises, a diminué d'un facteur `1e-5`.
Pour vérifier la solution de votre schéma, calculez le résidu $b - A(x)$ sur les cellules, par application explicite de l'opérateur discret :

```{literalinclude} snippet/petsc/petsc_linear_heat.cpp
  :language: c++
  :start-at: auto Au
  :end-at: double r
  :dedent:
```

`max_diff` renvoie le plus grand $|b - A(x)|$ sur les cellules de tous les rangs MPI :

```{literalinclude} snippet/petsc/petsc_linear_heat.cpp
  :language: c++
  :start-at: template <class Field>
  :end-before: void solve_heat
```

Pour `petsc_linear_heat`, avec $u_n$ d'ordre 1 :

| Options | Itérations par pas | Résidu sur les cellules |
| --- | --- | --- |
| aucune (`configure` choisit LU) | 1 | $1.5 \times 10^{-14}$ à $1.9 \times 10^{-14}$ |
| `-ksp_type gmres -pc_type jacobi` | 14 à 22 | $2.6 \times 10^{-6}$ à $3.7 \times 10^{-6}$ |
| `-ksp_type gmres -pc_type jacobi -ksp_rtol 1e-10` | 48 à 56 | $2.6 \times 10^{-11}$ à $3.4 \times 10^{-11}$ |

Si le résidu dépasse la précision dont vous avez besoin, abaissez `-ksp_rtol` ou utilisez un préconditionneur plus efficace.
`solver.iterations()` renvoie le nombre d'itérations de la dernière résolution (itérations de Newton pour un solveur non linéaire).

## Si vous utilisez MPI

Compilez avec `SAMURAI_WITH_MPI` et `SAMURAI_WITH_PETSC`, avec un PETSc compilé sur la même bibliothèque MPI que samurai.
Le code ne change pas : chaque rang crée le solveur et appelle `solve`, qui sont collectifs.
PETSc répartit les lignes de la matrice selon les cellules que possède chaque rang.

```bash
mpiexec -n 2 ./petsc_linear_heat -ksp_converged_reason
```

```{literalinclude} snippet/petsc/petsc_linear_heat_np2_output.txt
  :language: text
```

Sur plusieurs processus :

- Seul le rang 0 affiche : samurai redirige la sortie standard des autres rangs vers `/dev/null`, sauf si vous passez `--dont-redirect-output`.
- La factorisation LU propre à PETSc ne s'exécute que sur un seul processus.
  Sur plusieurs processus, `-pc_type lu` utilise un paquet externe : avec le PETSc de conda-forge, `-ksp_view` affiche `package used to perform factorization: mumps`.
  Choisissez le paquet avec `-pc_factor_mat_solver_type`.
- Les préconditionneurs comme Jacobi par blocs dépendent de la partition : le nombre d'itérations change donc avec le nombre de processus, et `-ksp_type gmres -pc_type bjacobi` demande 12 itérations par pas sur 2 processus.
- Pour `set_pc_fieldsplit`, utilisez `NestedMatrices`, comme dans `petsc_block_system.cpp`.
  Avec une matrice par blocs monolithique sur 2 processus, le préconditionneur field split échoue avec `Matrix is missing diagonal entries`.

Pour voir comment les inconnues sont réparties, passez `--print-petsc-numbering`.
Cette option n'a d'effet que dans les compilations avec MPI.
Chaque rang affiche, pour chaque cellule qu'il détient (cellules fantômes comprises), le rang qui possède la cellule ainsi que ses indices PETSc local et global, et le programme écrit les champs `owner_rank`, `samurai_cell_index` et `petsc_cell_index` dans `petsc_indices.h5` et `petsc_indices.xdmf`, dans le répertoire courant.
Avant d'afficher, chaque rang attend un nombre de secondes égal à son rang, pour que les sorties ne se mélangent pas.
Sur un maillage de 4 par 4 :

```bash
mpiexec -n 2 ./petsc_linear_heat --min-level 2 --max-level 2 \
             --print-petsc-numbering --dont-redirect-output
```

```text
[0]: Cell ownership: owned: 32, total: 48
...
[0]: n_owned_unknowns = 32, n_ghost_unknowns = 16
[0]: OWNED local_index = [0,31], global_index = [0,31]
rank 0: GHOSTS local_index = [32,47]
[1]: n_owned_unknowns = 32, n_ghost_unknowns = 16
[1]: OWNED local_index = [0,31], global_index = [32,63]
rank 1: GHOSTS local_index = [32,47]
...
```

Le rang 0 possède les lignes globales [0, 32) et le rang 1 les lignes [32, 64) ; chaque rang détient en outre 16 inconnues possédées par l'autre.

Le maillage de 4 par 4 compte 16 cellules, mais le système a 64 inconnues, car les cellules fantômes de bord sont aussi des inconnues.
Le maillage garde deux couches de cellules fantômes autour du domaine, et le solveur donne une équation à chacune d'elles : la condition aux limites pour les cellules fantômes qui touchent une face du domaine, et $x = 0$ (1 sur la diagonale, 0 au second membre) pour les autres, dans la couche extérieure et dans les coins.
Les 8 par 8 cellules et cellules fantômes sont numérotées ligne par ligne, et chaque rang en possède la moitié, comme le montre {ref}`plate-petsc-numbering`.

```{plate} La numérotation PETSc sur deux rangs
:figure: petsc_numbering
:label: plate-petsc-numbering
:columns: 1

Chaque carré est une inconnue du système, avec son indice PETSc global, lu dans `petsc_indices.h5`.
Le carré intérieur en trait épais est le domaine, 4 par 4 cellules de niveau 2 ; les deux couches qui l'entourent sont les cellules fantômes de bord.

Le rang 0 possède les lignes hachurées et le rang 1 les lignes pointillées, de part et d'autre du trait épais.
Chaque rang possède 8 cellules du domaine et les 24 cellules fantômes qui les bordent, soit 32 inconnues.
```

## Voir aussi

- Le {doc}`tutoriel réaction-diffusion <../tutorial/reaction_diffusion>`, qui résout pas à pas des schémas implicites linéaires et non linéaires.
- La {doc}`référence des schémas volumes finis <../reference/finite_volume_schemes>` et la {doc}`référence des schémas locaux <../reference/local_schemes>`, pour construire les opérateurs discrets à résoudre, et {doc}`fv_scheme`, pour écrire les vôtres.
- La {doc}`référence de l'API PETSc <../api/petsc>`, pour les classes de solveurs et leurs membres.
- {doc}`cmake`, pour activer PETSc et MPI dans votre projet, et {doc}`options`, pour les options de ligne de commande de samurai.
- Les démos `demos/FiniteVolume/heat.cpp`, `heat_nonlinear.cpp`, `nagumo.cpp`, `stokes_2d.cpp` et `lid_driven_cavity.cpp`.
