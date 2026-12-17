# Démos

Le dossier `demos/` du dépôt {{ project }} contient des programmes complets : des solveurs volumes finis et Boltzmann sur réseau, les programmes des tutoriels, des tests MPI et d'équilibrage de charge, et des comparaisons avec d'autres bibliothèques de maillages adaptatifs.
Cette page les présente par famille, avec la cible CMake de chaque programme et une commande pour le lancer.
Pour voir à quoi ressemblent des simulations {{ project }}, avec des vidéos de la solution et du maillage, consultez la {doc}`galerie samurai <gallery>`.

## Compiler et lancer une démo

Les démos se compilent à partir d'un clone du dépôt, comme dans {ref}`build-from-source`.

1. Configurez {{ project }} avec les options dont la démo a besoin (voir [Options de compilation](#build-options)) :

   ```bash
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_DEMOS=ON
   ```

   `BUILD_DEMOS=ON` ajoute toutes les démos à la compilation par défaut.
   Sans cette option, les démos sont tout de même configurées, mais chacune n'est compilée que si vous nommez sa cible.

2. Compilez la cible de la démo :

   ```bash
   cmake --build build --target finite-volume-advection-2d
   ```

3. Lancez le programme depuis son dossier dans l'arborescence de compilation, qui reproduit celle de `demos/` :

   ```bash
   cd build/demos/FiniteVolume
   ./finite-volume-advection-2d --Tf 0.05 --nfiles 20
   ```

   Dans chacune des familles ci-dessous, les commandes de lancement partent du dossier de la famille dans l'arborescence de compilation.

Toutes les démos sauf `mesh-from-obj` acceptent les options de ligne de commande prédéfinies de {{ project }}, comme `--min-level`, `--max-level` et `--mr-eps` (voir {doc}`howto/options`).
La plupart des démos lisent aussi `--Tf` (temps final), `--nfiles` (nombre de fichiers de sortie), `--path` et `--filename` (emplacement des sorties HDF5 et XDMF).
`--help` affiche les options de chaque programme.
Ouvrez les sorties comme indiqué dans {doc}`howto/plot`.

(build-options)=

### Options de compilation

La plupart des démos n'ont besoin que des dépendances de {{ project }}.
Les autres ne sont configurées que si une option est activée ; sinon, leur cible n'existe pas.

| Option CMake | Démos activées | Dépendance supplémentaire |
| --- | --- | --- |
| `WITH_PETSC=ON` | les démos volumes finis implicites, `multigrid` et `highorder` | PETSc, trouvé avec pkg-config |
| `WITH_MPI=ON` | `finite-volume-burgers-os-2d-mpi` et la famille `demos/mpi` | MPI et HDF5 compilé avec MPI |
| `SAMURAI_WITH_PARMETIS=ON` | la stratégie `metis` dans les démos d'équilibrage de charge | ParMETIS, avec `WITH_MPI=ON` |
| `SAMURAI_WITH_PTSCOTCH=ON` | la stratégie `scotch` dans les démos d'équilibrage de charge | PT-Scotch, avec `WITH_MPI=ON` |
| `WITH_CGAL=ON` | `mesh-from-obj` | CGAL et Eigen 3.1 ou plus récent |

## Programmes des tutoriels

Dossier `demos/tutorial`.
Ces programmes accompagnent les {doc}`tutoriels <tutorial/index>`.

| Cible | Ce qu'elle fait | Expliqué dans |
| --- | --- | --- |
| `tutorial-getting-started` | Advecte un disque sur un maillage de multirésolution 2D. | {doc}`tutorial/getting_started` |
| `tutorial-interval` | Construit un `CellArray` 2D à partir d'une liste d'intervalles et à partir d'une boîte, et affiche les deux. | {doc}`tutorial/interval` |
| `tutorial-2d-mesh` | Construit un maillage 2D à partir d'une `CellList` et le sauvegarde. | {doc}`tutorial/interval` |
| `tutorial-set-operator` | Trouve, avec l'algèbre d'ensembles, où deux niveaux d'un maillage 1D se recouvrent, et calcule la projection de champ sur cet ensemble. | {doc}`tutorial/operator_on_subset` |
| `tutorial-graduation-case-1` | Raffine un maillage 2D formé de cellules de plusieurs niveaux, sans recouvrement, jusqu'à ce qu'il soit gradué. | {doc}`tutorial/graduation_case_1` |
| `tutorial-graduation-case-2` | Supprime les recouvrements d'un maillage 2D formé de cellules de plusieurs niveaux, puis le gradue. | {doc}`tutorial/graduation_case_2` |
| `tutorial-graduation-case-3` | Raffine un maillage gradué selon un critère et le maintient gradué (`--with-graduation`). | {doc}`tutorial/graduation_case_3` |
| `tutorial-reconstruction-1d`, `-2d`, `-3d` | Adapte une fonction par multirésolution, la reconstruit sur le niveau le plus fin et écrit l'erreur. `--case` vaut `abs`, `exp` ou `tanh`. | |
| `tutorial-proj-on-mesh` | Transfère un champ 3D d'un maillage adapté à un autre avec `samurai::transfer`. | |
| `tutorial-use-config-file` | Lit `--min-level` et `--max-level` dans un fichier TOML et vérifie leurs valeurs. | {ref}`howto-options-config` |

Commandes de lancement, depuis `build/demos/tutorial` :

```bash
./tutorial-getting-started
./tutorial-interval
./tutorial-2d-mesh
./tutorial-set-operator
./tutorial-graduation-case-1
./tutorial-graduation-case-2
./tutorial-graduation-case-3 --with-graduation
./tutorial-reconstruction-2d --case tanh --mr-reg 10
./tutorial-proj-on-mesh
./tutorial-use-config-file --config ../../../demos/tutorial/test_config.toml
```

### Burgers 1D, pas à pas

Dossier `demos/tutorial/AMR_1D_Burgers`, avec un sous-dossier par étape.
Chaque étape ajoute un élément d'un solveur AMR pour l'équation de Burgers 1D, écrit à la main avec des intervalles : le maillage, le champ, le critère de raffinement, la graduation, la mise à jour du maillage et la mise à jour des cellules fantômes.
Le {doc}`tutoriel sur les algorithmes <tutorial/algorithm>` commente les étapes 1 et 2.
Le {doc}`tutoriel Burgers 1D <tutorial/1d_burgers_amr>` résout le même problème avec les fonctions de {{ project }} qui remplacent ce code.

Les cibles vont de `tutorial-burgers1d-step-0` à `tutorial-burgers1d-step-6`.
Lancez l'étape `<n>` depuis `build/demos/tutorial/AMR_1D_Burgers/step_<n>` :

```bash
./tutorial-burgers1d-step-<n>
```

## Volumes finis

Dossier `demos/FiniteVolume`.
Ces solveurs utilisent les schémas volumes finis de {{ project }} (voir {doc}`reference/finite_volume_schemes`) sur des maillages de multirésolution, sauf `finite-volume-amr-burgers-hat`, qui utilise l'AMR.

### Schémas explicites

Ces démos ne demandent aucune option CMake supplémentaire.

| Cible | Problème |
| --- | --- |
| `finite-volume-advection-1d` | Advection 1D, schéma décentré amont, avec un fichier de reprise. |
| `finite-volume-advection-2d` | Advection 2D d'un disque, avec un fichier de reprise et l'équilibrage de charge sous MPI. Voir {doc}`howto/adapt` et {doc}`howto/restart`. |
| `finite-volume-advection-2d-user-bc` | Advection 2D avec une condition aux limites écrite par l'utilisateur. Voir {ref}`reference-bc-custom`. |
| `finite-volume-advection-3d` | Advection 3D d'une sphère. |
| `finite-volume-scalar-burgers-2d` | Équation de Burgers scalaire 2D. |
| `finite-volume-burgers` | Équation de Burgers 2D avec un schéma WENO5 ; `--init-sol` vaut `hat`, `linear` ou `bands`. |
| `finite-volume-burgers-mra` | Équation de Burgers 1D à partir d'un chapeau ou d'une gaussienne, sur un maillage de multirésolution. |
| `finite-volume-burgers-os` | Équation de Burgers 1D avec un schéma d'ordre élevé à un pas (`convection_nonlin_os.hpp`). |
| `finite-volume-amr-burgers-hat` | Équation de Burgers 1D à partir d'un chapeau, sur un maillage AMR gradué avec `samurai::graduation`. Voir {doc}`philosophy`. |
| `finite-volume-level-set-amr` | Transport d'une level-set 2D dans un tourbillon, sur un maillage AMR. Voir {doc}`tutorial/level_set`. |
| `finite-volume-level-set-mra` | Le même problème sur un maillage de multirésolution. Voir {doc}`tutorial/level_set`. |
| `finite-volume-level-set-from-scratch` | Le même problème, avec les schémas écrits dans le programme. |
| `finite-volume-linear-convection-obstacle` | Convection 2D dans un domaine troué. Voir {doc}`howto/geometry`. |
| `finite-volume-obstacle-check` | Le même problème, avec des valeurs globales affichées à la fin, pour vérifier qu'un calcul MPI reproduit le calcul séquentiel sur un domaine troué ; `--no-hole` supprime le trou. |

Commandes de lancement, depuis `build/demos/FiniteVolume` :

```bash
./finite-volume-advection-1d --Tf 0.1
./finite-volume-advection-2d --Tf 0.05 --nfiles 20
./finite-volume-advection-2d-user-bc --Tf 0.05
./finite-volume-advection-3d --Tf 0.05
./finite-volume-scalar-burgers-2d --Tf 0.001
./finite-volume-burgers --init-sol hat --min-level 3 --max-level 6 --Tf 0.1 --nfiles 1
./finite-volume-burgers-mra --init-sol hat --min-level 2 --max-level 9 --mr-eps 1e-5 --nfiles 1
./finite-volume-burgers-os --Tf 0.6 --min-level 3 --max-level 10 --mr-eps 1e-3 --nfiles 1
./finite-volume-amr-burgers-hat --Tf 1
./finite-volume-level-set-amr --Tf 0.1
./finite-volume-level-set-mra --Tf 0.1
./finite-volume-level-set-from-scratch --Tf 0.1
./finite-volume-linear-convection-obstacle --Tf 0.3 --nfiles 1
./finite-volume-obstacle-check --Tf 0.3
```

### Schémas implicites (PETSc)

Ces démos demandent `WITH_PETSC=ON`.
Les options qui commencent par un seul tiret, comme `-pc_type lu`, sont transmises au solveur PETSc.

| Cible | Problème |
| --- | --- |
| `finite-volume-heat` | Équation de la chaleur 2D, implicite ou explicite (`--explicit`). |
| `finite-volume-heat-3d` | La même équation de la chaleur en 3D. |
| `finite-volume-heat-heterogeneous` | Équation de la chaleur 2D avec un coefficient de diffusion qui dépend de la cellule. Voir {ref}`lin_heter_operators`. |
| `finite-volume-heat-nonlinear` | Équation de la chaleur non linéaire 2D, avec un flux écrit par l'utilisateur. L'erreur L2 qu'elle affiche est fausse ([#610](https://github.com/hpc-maths/samurai/issues/610)). |
| `finite-volume-nagumo` | Équation de réaction-diffusion de Nagumo 1D, implicite ou IMEX. Voir {doc}`tutorial/reaction_diffusion`. |
| `finite-volume-linear-convection` | Convection 2D périodique avec WENO5, explicite ou Euler implicite (`--implicit`). |
| `finite-volume-linear-convection-3d` | La même convection en 3D. |
| `finite-volume-stokes-2d` | Problème de Stokes 2D, stationnaire (`s`) ou non (`ns`), résolu comme un système par blocs. |
| `finite-volume-lid-driven-cavity` | Cavité entraînée, Navier-Stokes incompressible. |
| `finite-volume-diff-heated-cavity` | Cavité chauffée différentiellement, Navier-Stokes avec un terme de flottabilité de Boussinesq. |
| `manual_block_matrix_assembly` | Assemble une matrice par blocs avec des blocs PETSc écrits à la main (`samurai::petsc::ManualAssembly`). |

Commandes de lancement, depuis `build/demos/FiniteVolume` :

```bash
./finite-volume-heat --init-sol crenel --Tf 0.1 --min-level 3 --max-level 8 -pc_type lu
./finite-volume-heat-3d --explicit --init-sol crenel --Tf 0.1 --min-level 3 --max-level 6
./finite-volume-heat-heterogeneous --Tf 0.1 --min-level 3 --max-level 6 -ksp_type preonly -pc_type lu
./finite-volume-heat-nonlinear --Tf 0.1 --min-level 3 --max-level 6
./finite-volume-nagumo --min-level 4 --max-level 8 --Tf 0.1 --dt 0.02
./finite-volume-linear-convection --min-level 1 --max-level 6 --Tf 0.1 --nfiles 1
./finite-volume-linear-convection-3d --min-level 3 --max-level 6 --Tf 0.1 --nfiles 1
./finite-volume-stokes-2d --test-case s --min-level 5 --max-level 5
./finite-volume-lid-driven-cavity --min-level 3 --max-level 6 --Tf 0.03 --nfiles 1 -pc_type lu
./finite-volume-diff-heated-cavity --Tf 0.7 --nfiles 1
./manual_block_matrix_assembly
```

### MPI

Cette démo demande `WITH_MPI=ON`.

| Cible | Problème |
| --- | --- |
| `finite-volume-burgers-os-2d-mpi` | Équation de Burgers 2D avec un schéma d'ordre élevé à un pas, sur une grille de `--npx` par `--npy` processus. |

Commandes de lancement, depuis `build/demos/FiniteVolume` :

```bash
mpiexec -n 4 ./finite-volume-burgers-os-2d-mpi --npx=2 --npy=2 --min-level=0 --max-level=8 --Tf=6 --nfiles 1
```

`finite-volume-advection-2d`, `finite-volume-burgers` et `finite-volume-heat` se lancent aussi avec `mpiexec` quand {{ project }} est compilé avec `WITH_MPI=ON`, et la CI compare leurs résultats parallèles et séquentiels.
Avec `--load-balancing-at N`, ils rééquilibrent le maillage le long d'une courbe de Hilbert toutes les `N` adaptations du maillage :

```bash
mpiexec -n 4 ./finite-volume-advection-2d --Tf 0.05 --nfiles 20 --load-balancing-at 10
```

## Boltzmann sur réseau

Dossier `demos/LBM`.
Ces programmes utilisent l'en-tête `schemes/lbm` et ne demandent aucune option CMake supplémentaire.
{doc}`LBM/test_cases` décrit chaque problème, ses paramètres et les articles dont il est tiré.

| Cible | Problème |
| --- | --- |
| `lbm-new-D1Q2-advection` | D1Q2, advection 1D ou Burgers (`--burgers`). |
| `lbm-new-D2Q4-advection` | D2Q4, advection 2D. |
| `lbm-new-D2Q4diag-advection` | D2Q4 à vitesses diagonales, advection 2D. |
| `lbm-new-D1Q3-shallow-waters-dam` | D1Q3, rupture de barrage en eau peu profonde avec des parois aux bords. |
| `lbm-new-D1Q5-shallow-waters-dam` | D1Q5, rupture de barrage en eau peu profonde. |
| `lbm-new-D1Q222-euler-sod` | D1Q222, équations d'Euler, tube à choc de Sod. |
| `lbm-new-D2Q4444-euler-lax-liu` | D2Q4444, équations d'Euler, problèmes de Riemann de Lax-Liu (`--riemann`). |
| `lbm-new-D2Q4444-euler-implosion` | D2Q4444, équations d'Euler, implosion dans une boîte fermée. |
| `lbm-new-D2Q5444-euler-rayleigh-taylor` | D2Q5444, équations d'Euler avec gravité, instabilité de Rayleigh-Taylor. |
| `lbm-new-D2Q9-taylor-green` | D2Q9 MRT, tourbillon de Taylor-Green. |
| `lbm-new-D2Q9-von-karman` | D2Q9 MRT, écoulement autour d'un cylindre (allée de von Kármán). |

Commandes de lancement, depuis `build/demos/LBM` :

```bash
./lbm-new-D1Q2-advection --adapt --level 8 --min-lvl 3 --eps 1e-4 --Tf 0.2
./lbm-new-D2Q4-advection --level 5 --Tf 0.2
./lbm-new-D2Q4diag-advection --adapt --level 7 --min-lvl 2 --eps 1e-4 --Tf 0.2
./lbm-new-D1Q3-shallow-waters-dam --bc bounceback --level 7 --hL 2 --hR 1 --Tf 0.5
./lbm-new-D1Q5-shallow-waters-dam --min-level 3 --max-level 8 --mr-eps 1e-4 --Tf 0.2 --nfiles 1
./lbm-new-D1Q222-euler-sod --min-level 3 --max-level 9 --mr-eps 1e-3 --Tf 0.2 --nfiles 1
./lbm-new-D2Q4444-euler-lax-liu --min-level 2 --max-level 6 --mr-eps 1e-3 --Tf 0.1 --nfiles 1
./lbm-new-D2Q4444-euler-implosion --min-level 2 --max-level 6 --mr-eps 1e-3 --Tf 0.3 --nfiles 1
./lbm-new-D2Q5444-euler-rayleigh-taylor --min-level 2 --max-level 7 --mr-eps 1e-3 --Tf 0.5 --nfiles 1
./lbm-new-D2Q9-taylor-green --level 5 --U0 0.05 --nu 0.02 --Tf 2
./lbm-new-D2Q9-von-karman --min-level 4 --max-level 6 --mr-eps 1e-3 --Tf 1 --nfiles 1
```

## MPI et équilibrage de charge

Dossier `demos/mpi`.
Ces programmes demandent `WITH_MPI=ON` et ne sont pas configurés sans cette option.
{ref}`reference-load-balancing-tools` décrit les options des démos d'équilibrage de charge.

| Cible | Ce qu'elle fait |
| --- | --- |
| `mpi-load-balancing-2d` | Advecte un disque sur un maillage adaptatif périodique et le rééquilibre avec la stratégie donnée par `--lb-strategy`. |
| `mpi-load-balancing-3d` | Le même problème en 3D, avec une sphère. |
| `mpi-load-balancing-tube` | Équilibre un maillage 2D raffiné autour de cercles dans un tube de longueur `--length`. |
| `mpi-ghost-cases` | Écrit les maillages et les décompositions vérifiés par le test parallèle de mise à jour des cellules fantômes. |

Commandes de lancement, depuis `build/demos/mpi` :

```bash
mpiexec -n 4 ./mpi-load-balancing-2d --lb-strategy sfc-hilbert --Tf 0.02 --nt-loadbalance 5
mpiexec -n 4 ./mpi-load-balancing-3d --lb-strategy diffusion --Tf 0.06 --nt-loadbalance 2
mpiexec -n 4 ./mpi-load-balancing-tube --lb-strategy sfc-hilbert
mpiexec -n 4 ./mpi-ghost-cases --path ghost_cases
```

## Solveurs et multigrille

Dossiers `demos/multigrid` et `demos/highorder`.
Les deux demandent `WITH_PETSC=ON`.

| Cible | Ce qu'elle fait |
| --- | --- |
| `multigrid` | Résout avec PETSc un problème de Poisson sur $[0, 1]^d$ sur un maillage uniforme au niveau `--level`, et affiche l'erreur $L^2$ ; `--tc` vaut `poly` ou `exp`, et `-pc_type mg` sélectionne la multigrille géométrique de {{ project }}. |
| `highorder` | Résout un problème de Poisson 2D avec une condition aux limites d'ordre élevé sur des maillages raffinés, et affiche l'erreur $L^2$ et l'ordre de convergence. |

Commandes de lancement, depuis `build/demos/multigrid` et `build/demos/highorder` :

```bash
./multigrid --level 5
./highorder
```

```{warning}
Deux de ces commandes échouent avec le code actuel :

- `./highorder` s'arrête dès le démarrage ([#607](https://github.com/hpc-maths/samurai/issues/607)) ;
- `./multigrid --level 5 -pc_type mg` ne converge pas vers la bonne solution ([#609](https://github.com/hpc-maths/samurai/issues/609)).
```

## Maillage à partir d'une géométrie

Dossier `demos/from_obj`, compilé avec `WITH_CGAL=ON`.

| Cible | Ce qu'elle fait |
| --- | --- |
| `mesh-from-obj` | Construit avec `samurai::from_geometry` un maillage adaptatif 3D gradué autour de la surface d'un fichier OBJ, et le sauvegarde. `--keep-inside` et `--keep-outside` conservent les cellules à l'intérieur ou à l'extérieur de l'objet. |

Commandes de lancement, depuis `build/demos/from_obj` :

```bash
./mesh-from-obj --input ../../../demos/from_obj/apple.obj --max-level 7
```

{doc}`howto/geometry` montre comment la démo est construite.

## Comparaisons avec d'autres bibliothèques AMR

Dossiers `demos/p4est` et `demos/pablo`.
Ces programmes reproduisent avec {{ project }} un exemple d'une autre bibliothèque de maillages adaptatifs.

| Cible | Ce qu'elle fait |
| --- | --- |
| `p4est-simple-2d` | Reproduit le maillage de l'[exemple `simple2`](https://github.com/cburstedde/p4est/blob/master/example/simple/simple2.c) de p4est et affiche la mémoire occupée par le maillage. |
| `pablo-bubble-2d` | Déplace des bulles sur un maillage AMR, comme l'[exemple de bulles de PABLO](https://github.com/optimad/bitpit/blob/master/examples/PABLO_bubbles_2D.cpp) de bitpit. |

Commandes de lancement, depuis `build/demos/p4est` et `build/demos/pablo` :

```bash
./p4est-simple-2d
./pablo-bubble-2d --Tf 3
```

{doc}`philosophy` discute la comparaison avec p4est.
