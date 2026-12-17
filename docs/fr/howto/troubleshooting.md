# Guide pratique : corriger les messages d'erreur courants

Cette page recense les messages d'erreur que les programmes {{ project }} affichent souvent, avec leur cause et la façon de les corriger.
Cherchez dans la page le texte de votre message.
Les messages de la configuration et de la compilation viennent d'abord, puis ceux qu'affiche le programme à l'exécution.

Les nombres, les noms et les boîtes des messages ci-dessous viennent de l'exemple qui les a produits ; les vôtres seront différents.
Les erreurs d'exécution levées sous forme d'exceptions C++ terminent le programme avec `terminate called after throwing an instance of '<exception type>'` suivi du message après `what():`, sauf si votre code les intercepte.

## CMake ne trouve pas samurai

```text
CMake Error at CMakeLists.txt:4 (find_package):
  By not providing "Findsamurai.cmake" in CMAKE_MODULE_PATH this project has
  asked CMake to find a package configuration file provided by "samurai", but
  CMake did not find one.

  Could not find a package configuration file provided by "samurai" with any
  of the following names:

    samurai.cps
    samuraiConfig.cmake
    samurai-config.cmake

  Add the installation prefix of "samurai" to CMAKE_PREFIX_PATH or set
  "samurai_DIR" to a directory containing one of the above files.  If
  "samurai" provides a separate development package or SDK, be sure it has
  been installed.
```

**Cause** : `find_package(samurai)` cherche dans les préfixes standard et dans les préfixes des répertoires de `PATH`.
samurai est installé ailleurs, ou bien dans un environnement conda qui n'est pas activé dans ce shell.

**Correction** : si vous avez installé samurai avec conda, activez l'environnement (`conda activate <env>`) avant de lancer `cmake` : son répertoire `bin` se trouve alors dans `PATH` et CMake trouve le paquet.
Sinon, indiquez le préfixe d'installation : `-DCMAKE_PREFIX_PATH=<samurai-install-prefix>`.
Voir le [guide pratique CMake](cmake.md).

## HDF5 parallèle est absent

```text
CMake Error at .../share/samurai/samuraiConfig.cmake:64 (message):
  HDF5 is not parallel.  Please install a parallel version.
```

Si vous compilez samurai depuis les sources avec `-DWITH_MPI=ON`, le même message provient de `CMakeLists.txt:211`.

**Cause** : vous avez activé MPI (`SAMURAI_WITH_MPI=ON` dans votre projet, `WITH_MPI=ON` pour samurai lui-même), mais le HDF5 trouvé par CMake ne prend pas en charge MPI.
Dans une compilation MPI, samurai écrit ses fichiers avec HDF5 parallèle.

**Correction** : installez un HDF5 compilé avec MPI.
Avec conda, utilisez `conda install -c conda-forge 'hdf5=*=mpi_*'`, avec une implémentation MPI et Boost.MPI.
Si CMake trouve toujours le HDF5 séquentiel, faites pointer `CMAKE_PREFIX_PATH` vers la version parallèle.
Voir {ref}`install-with-conda` dans le guide d'installation.

## xtensor est trop ancien

```text
CMake Error at CMakeLists.txt:173 (message):
  xtensor version 0.25.0 is too old.  Minimum allowed version is 0.26.
```

**Cause** : vous compilez samurai depuis les sources (ses démos, ses tests ou les extraits de code de la documentation), et le xtensor trouvé par CMake est en version 0.25 ou antérieure.
La vérification se trouve dans le `CMakeLists.txt` de samurai.

**Correction** : installez une version plus récente de xtensor, par exemple avec `conda install -c conda-forge 'xtensor>=0.26'`, ou faites pointer `CMAKE_PREFIX_PATH` vers une telle version.
Voir les {ref}`prérequis <install-requirements>` dans le guide d'installation.

## L'en-tête samurai/petsc.hpp

```text
.../include/samurai/petsc.hpp:7:2: error: #error "Please replace '#include <samurai/petsc.hpp>' with '#include <samurai/schemes/fv.hpp>' and activate the cmake option SAMURAI_WITH_PETSC by adding the line 'set(SAMURAI_WITH_PETSC On)' before the line 'find_package(samurai)' in your CMakeLists.txt file."
```

**Cause** : l'en-tête `samurai/petsc.hpp` n'existe que pour arrêter la compilation avec ce message.
Les solveurs PETSc sont déclarés par `samurai/schemes/fv.hpp` lorsque samurai est configuré avec `SAMURAI_WITH_PETSC`.

**Correction** : incluez `<samurai/schemes/fv.hpp>` et configurez votre projet avec `-DSAMURAI_WITH_PETSC=ON`, ou définissez l'option avant `find_package(samurai)`.
Voir [Activer les fonctionnalités optionnelles](cmake.md#turn-on-optional-features) dans le guide CMake.

## Niveaux du maillage dans le désordre

```text
terminate called after throwing an instance of 'std::invalid_argument'
  what():  Max level must be greater than min level.
```

ou

```text
terminate called after throwing an instance of 'std::invalid_argument'
  what():  Start level 6 must lie between min level 3 and max level 5.
```

**Cause** : lors de la construction du maillage, le niveau maximal est inférieur au niveau minimal, ou le niveau initial n'est pas compris entre le niveau minimal et le niveau maximal.
Les options de ligne de commande `--min-level`, `--max-level` et `--start-level` remplacent les valeurs fixées dans le code : les valeurs fautives peuvent donc venir de la ligne de commande.

**Correction** : passez des niveaux ordonnés sur la ligne de commande, ou fixez-les dans le bon ordre dans `samurai::mesh_config`.
Pour ignorer la ligne de commande, appelez `disable_args_parse()` sur la configuration.
Voir [Les options de maillage remplacent la configuration du maillage](options.md#mesh-options-override-the-mesh-configuration) dans le guide des options.

## Une boîte impossible à représenter exactement

```text
The box Box({ 0.,  0.}, { 1.      ,  1.414214}) cannot be exactly represented with a reasonable cell length. You can modify the box's dimensions or you can set a tolerance so it can be approximately represented.
```

Le programme se termine avec le code de retour 1.

**Cause** : la configuration du maillage appelle `approx_box_tol(0)`, qui exige des cellules s'ajustant exactement à la boîte.
Les longueurs des côtés de la boîte n'ont aucun diviseur commun supérieur à $10^{-5}$ fois un côté, par exemple 1 et $\sqrt{2}$.

**Correction** : donnez à la boîte des longueurs de côtés dans un rapport simple, ou supprimez `approx_box_tol(0)`.
Avec la tolérance par défaut de 0.05, samurai construit le maillage sur une boîte proche de la vôtre.
Voir le [guide pratique sur les boîtes](box.md).

## Un trou trop petit pour les conditions aux limites

```text
The hole Box({ 0.,  0.}, { 0.4,  0.4}) is too small to apply the BC at level 2 with the given scaling factor. We need to be able to construct 4 ghosts in each direction inside the hole.
Please choose a smaller scaling factor or enlarge the hole.
```

Le programme se termine avec le code de retour 1.

**Cause** : la configuration du maillage fixe `scaling_factor`, et au niveau minimal un trou du `DomainBuilder` est trop petit pour contenir les cellules fantômes des conditions aux limites des deux côtés.

**Correction** : diminuez `scaling_factor`, augmentez le niveau minimal ou agrandissez le trou.
Sans `scaling_factor`, samurai choisit lui-même un facteur d'échelle adapté.
Voir la [section de dépannage du guide sur les boîtes](box.md#troubleshooting).

## Un DomainBuilder avec périodicité ou MPI

```text
terminate called after throwing an instance of 'std::runtime_error'
  what():  Periodicity is not implemented with DomainBuilder.
```

ou, dans une compilation MPI :

```text
terminate called after throwing an instance of 'std::runtime_error'
  what():  MPI is not implemented with DomainBuilder.
```

**Cause** : `samurai::mra::make_mesh` a reçu un `DomainBuilder` (un domaine formé de plusieurs boîtes ou percé de trous) avec soit une configuration de maillage périodique, soit une compilation avec `SAMURAI_WITH_MPI`.
Aucun de ces deux cas n'est pris en charge avec un `DomainBuilder`.

**Correction** : construisez le maillage à partir d'une seule `samurai::Box` si vous avez besoin de la périodicité ou de MPI, ou exécutez le programme avec une compilation séquentielle.
Voir [Construire le maillage](box.md#build-the-mesh) dans le guide sur les boîtes.

## Stencil de condition aux limites plus grand que ne le permet le maillage

```text
terminate called after throwing an instance of 'std::invalid_argument'
  what():  The stencil size required by this boundary condition (6) is larger than the max_stencil_size parameter of the mesh (4).
You can set it with mesh_config.max_stencil_radius(3) or mesh_config.max_stencil_size(6).
```

**Cause** : `samurai::make_bc` a attaché une condition qui remplit plus de couches de cellules fantômes que le maillage n'en possède, ici `samurai::Dirichlet<3>` sur un maillage dont le rayon du stencil maximal vaut 2 par défaut.

**Correction** : dans la configuration du maillage, fixez le rayon du stencil maximal à la valeur indiquée par le message, `max_stencil_radius(3)`, ou passez `--max-stencil-radius 3` sur la ligne de commande.
Voir [Valeur de retour et erreurs](../reference/bc.md#return-value-and-errors) dans la référence des conditions aux limites.

## Stencil de schéma plus grand que ne le permet le maillage

```text
terminate called after throwing an instance of 'std::invalid_argument'
  what():  The stencil size required by the scheme 'convection' (6) is larger than the max_stencil_size parameter of the mesh (4).
You can set it with mesh_config.max_stencil_radius(3) or mesh_config.max_stencil_size(6).
```

**Cause** : un schéma volumes finis explicite lit plus loin que ne s'étendent les cellules fantômes du maillage, ici le schéma de convection WENO5 (rayon du stencil 3) sur un maillage dont le rayon du stencil maximal vaut 2 par défaut.

**Correction** : dans la configuration du maillage, fixez le rayon du stencil maximal au rayon du stencil de votre schéma le plus large, `max_stencil_radius(3)` pour WENO5, ou passez `--max-stencil-radius 3` sur la ligne de commande.
Voir [Erreurs](../reference/finite_volume_schemes.md#errors) dans la référence des schémas volumes finis.

## Trop de couches de cellules fantômes pour l'extrapolation polynomiale

```text
terminate called after throwing an instance of 'std::runtime_error'
  what():  The outer ghosts are filled by polynomial extrapolation, which reaches 5 ghost layers at most, but the mesh has a ghost width of 6.
To fix this issue, lower the ghost width (it is half of mesh_config.max_stencil_size()), or raise max_stencil_size_implemented_PE in bc/polynomial_extrapolation.hpp and add the extrapolation coefficients that go with it.
```

**Cause** : les cellules fantômes d'un champ ont été mises à jour sur un maillage dont le rayon du stencil maximal dépasse 5.
Les cellules fantômes situées au-delà de celles remplies par la condition aux limites sont remplies par extrapolation polynomiale, qui atteint au plus 5 couches.

**Correction** : fixez le rayon du stencil maximal à 5 ou moins, dans la configuration du maillage ou avec `--max-stencil-radius`.
Voir [Cellules fantômes au-delà de la condition](../reference/bc.md#ghosts-beyond-the-condition) dans la référence des conditions aux limites.

## Reconstruction ou transfert avec trop peu de cellules fantômes

```text
terminate called after throwing an instance of 'std::runtime_error'
  what():  The reconstruction function requires at least 2 ghosts on the boundary.
To fix this issue, remove mesh_config.disable_minimal_ghost_width().
```

`samurai::transfer` affiche le même message avec `The transfer function`.

**Cause** : la configuration du maillage appelle `disable_minimal_ghost_width()` et conserve un rayon du stencil maximal de 1.
`samurai::reconstruction` et `samurai::transfer` prédisent des valeurs à partir de deux cellules grossières et ont besoin de deux cellules fantômes au bord.

**Correction** : supprimez `disable_minimal_ghost_width()`, ou fixez `max_stencil_radius(2)` ou plus.
Voir [Définir les cellules fantômes et la graduation](mesh.md#set-the-ghost-cells-and-the-graduation) dans le guide sur le maillage.

## Un intervalle de champ absent du maillage

```text
terminate called after throwing an instance of 'std::out_of_range'
  what():  Field 'u' interval query failed on level 4: requested interval [10, 20)@0:1 could not be found for indices []; available interval: [-2, 18)@18:1
```

ou, lorsqu'aucun intervalle du niveau ne contient le début de l'intervalle demandé :

```text
terminate called after throwing an instance of 'std::out_of_range'
  what():  LevelCellArray::get_interval: interval not found at level 4, i = [30,40)@0:1, index =
```

**Cause** : une expression `u(level, i)` (ou `u(level, i, j)` en 2D) a demandé les valeurs de `u` sur un intervalle que le maillage ne contient pas à ce niveau, cellules fantômes comprises.
Dans le premier message, le maillage contient `[-2, 18)` au niveau 4, qui ne contient pas entièrement `[10, 20)`.
Cela se produit lorsqu'une boucle sur un ensemble lit des cellules voisines ou filles qui n'existent pas, par exemple `u(1, 2 * i)` sur un intervalle grossier dont les filles ne sont pas toutes dans le maillage.

**Correction** : construisez l'ensemble que vous parcourez de sorte que chaque intervalle lu existe : intersectez-le avec les cellules du niveau que vous lisez, ou contractez-le.
Le tutoriel [Appliquer un opérateur sur sous-ensemble à une expression ensembliste](../tutorial/operator_on_subset.md#field-projection-on-the-intersection) reproduit cette erreur et la corrige avec `samurai::contract`.

## Un champ de reprise absent du fichier de reprise

```text
terminate called after throwing an instance of 'std::runtime_error'
  what():  The field rho does not exist in the file.
```

**Cause** : `samurai::load` retrouve les champs du fichier par leur nom, et aucun champ du fichier de reprise ne porte le nom du champ que vous avez passé.

**Correction** : créez le champ à charger avec le nom qu'il avait lors de l'appel à `samurai::dump`.
Voir [Charger le fichier de reprise](restart.md#load-the-checkpoint) dans le guide sur la reprise.

## Un champ de reprise sans nom

```text
terminate called after throwing an instance of 'std::runtime_error'
  what():  The field has no name.
```

**Cause** : un champ passé à `samurai::load` a un nom vide, il est donc impossible de le retrouver dans le fichier.

**Correction** : donnez au champ le nom qu'il avait lors de l'appel à `samurai::dump`, par exemple `samurai::make_scalar_field<double>("u", mesh)`.
Voir [Charger le fichier de reprise](restart.md#load-the-checkpoint) dans le guide sur la reprise.

## Un champ de reprise avec un autre nombre de composantes

```text
terminate called after throwing an instance of 'std::runtime_error'
  what():  The number of components of the field (2) does not match the expected number of components (1).
```

**Cause** : le champ du fichier de reprise (premier nombre) et le champ passé à `samurai::load` (second nombre) n'ont pas le même nombre de composantes, par exemple un champ vectoriel sauvegardé puis un champ scalaire chargé sous le même nom.

**Correction** : créez le champ à charger avec le type et le nombre de composantes du champ sauvegardé.
Voir [Charger le fichier de reprise](restart.md#load-the-checkpoint) dans le guide sur la reprise.

## Un solveur sans inconnue

```text
terminate called after throwing an instance of 'std::runtime_error'
  what():  Undefined unknown(s) for this linear system. Please set the unknowns using the instruction '[solver].set_unknown(u);' or '[solver].set_unknowns(u1, u2...);'.
```

**Cause** : `solve` a été appelé sur un solveur créé par `samurai::petsc::make_solver` avant que le solveur ne sache pour quel champ résoudre.

**Correction** : appelez `solver.set_unknown(u)` (ou `set_unknowns(u1, u2, ...)` pour un système par blocs) avant `solver.solve(rhs)`, ou passez l'inconnue avec `solver.solve(u, rhs)`.
`samurai::petsc::solve(D, u, rhs)` définit l'inconnue lui-même.

## Un schéma non linéaire sans jacobienne

```text
terminate called after throwing an instance of 'std::runtime_error'
  what():  The jacobian function of operator 'burgers' has not been implemented.
Use option -snes_mf or -snes_fd for an automatic computation of the jacobian matrix.
```

**Cause** : une résolution implicite assemble la matrice jacobienne d'un schéma non linéaire qui n'a pas de fonction jacobienne.
Le nom entre apostrophes est celui donné avec `set_name`.

**Correction** : définissez `cons_jacobian_function` à côté de `cons_flux_function` (ou `jacobian_function` pour un schéma non conservatif), ou exécutez le programme avec `-snes_mf`, qui résout sans assembler la matrice.
Le message mentionne aussi `-snes_fd` ; si le solveur s'arrête alors avec `Divergence of the non-linear solver (DIVERGED_LINEAR_SOLVE)`, utilisez plutôt `-snes_mf`.
Voir [Fonction jacobienne](../reference/finite_volume_schemes.md#jacobian-function) dans la référence des schémas volumes finis.

## Le solveur diverge

```text
terminate called after throwing an instance of 'std::runtime_error'
  what():  Divergence of the solver (DIVERGED_ITS)
```

ou, pour un solveur non linéaire :

```text
terminate called after throwing an instance of 'std::runtime_error'
  what():  Divergence of the non-linear solver (DIVERGED_LINE_SEARCH)
```

**Cause** : le solveur linéaire (KSP) ou non linéaire (SNES) de PETSc s'est arrêté sans converger.
Le texte entre parenthèses est la raison de convergence de PETSc, par exemple `DIVERGED_ITS` (trop d'itérations) ou `DIVERGED_LINE_SEARCH` (le pas de Newton ne parvient pas à réduire le résidu).

**Correction** : exécutez le programme avec `-ksp_converged_reason` et `-snes_converged_reason` (ajoutez `-ksp_monitor` ou `-snes_monitor` pour suivre les itérations) afin de voir où la résolution échoue.
Vérifiez les conditions aux limites attachées à l'inconnue, le pas de temps et, pour un schéma non linéaire, la fonction jacobienne et la valeur initiale contenue dans le champ inconnu.
Sur un petit système, essayez un solveur direct (`-ksp_type preonly -pc_type lu`) : s'il échoue aussi, c'est le système lui-même qui est singulier ou mal posé.
Pour poursuivre l'exécution après la divergence d'une résolution non linéaire, appelez `stop_program_on_divergence(false)` sur le solveur non linéaire.

## Un solveur PETSc détruit après samurai::finalize

Avec Open MPI :

```text
*** The MPI_Comm_get_attr() function was called after MPI_FINALIZE was invoked.
*** This is disallowed by the MPI standard.
*** Your MPI job will now abort.
```

Avec MPICH :

```text
Attempting to use an MPI routine (MPII_Comm_get_attr) before initializing or after finalizing MPICH
```

Le programme s'interrompt après sa dernière ligne de sortie, même lorsqu'il s'exécute sur un seul processus.

**Cause** : un solveur créé par `samurai::petsc::make_solver` vit jusqu'à la fin de `main`, après que `samurai::finalize()` a finalisé PETSc et MPI.
Son destructeur libère des objets PETSc, ce qui appelle MPI.

**Correction** : détruisez les solveurs avant `samurai::finalize()`.
Créez-les dans un bloc `{ ... }` qui se ferme avant l'appel, ou dans une fonction qui se termine avant lui.
