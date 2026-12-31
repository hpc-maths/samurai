# Guide pratique : créer un projet CMake pour samurai

Ce guide explique comment compiler votre propre programme avec CMake en l'appuyant sur une installation de samurai, comment activer les fonctionnalités optionnelles (MPI, PETSc, OpenMP, partitionneurs de graphe, détection des NaN, statistiques) et comment vérifier que la compilation les prend bien en compte.

## Avant de commencer

Il vous faut :

- samurai installé, avec conda, avec spack ou depuis les sources (voir le [guide d'installation](installation.md)) ;
- CMake 3.16 ou une version plus récente ;
- un compilateur C++20.

samurai est une bibliothèque header-only : votre projet compile les en-têtes de samurai, et les options que vous passez à la configuration CMake de votre projet déterminent les fonctionnalités compilées.

## Écrire le projet CMake

1. Créez un fichier `CMakeLists.txt` dans le répertoire de votre projet :

   ```{literalinclude} snippet/cmake/CMakeLists.txt
     :language: cmake
   ```

   `find_package(samurai REQUIRED)` trouve l'installation de samurai et ses dépendances.
   Lier `my_executable` à la cible `samurai::samurai` ajoute les répertoires d'en-têtes, les dépendances et les définitions de compilation de samurai.

2. Créez à côté un fichier `main.cpp` :

   ```{literalinclude} snippet/cmake/main.cpp
     :language: c++
   ```

   `samurai::initialize` lit les options de ligne de commande de samurai et, si samurai est compilé avec MPI ou PETSc, initialise MPI ou PETSc.
   `samurai::finalize` les finalise.

## Configurer et compiler

1. Configurez le projet :

   ```bash
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
   ```

   Si samurai n'est pas installé dans un emplacement standard, indiquez à CMake où le trouver avec `CMAKE_PREFIX_PATH`.
   Donnez le répertoire que vous avez passé à `CMAKE_INSTALL_PREFIX` lors de l'installation de samurai, ou `$CONDA_PREFIX` pour une installation avec conda :

   ```bash
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=<samurai-install-prefix>
   ```

   Si CMake s'arrête avec le message `Could not find a package configuration file provided by "samurai"`, c'est que `CMAKE_PREFIX_PATH` ne pointe pas vers l'installation de samurai.

2. Compilez le programme :

   ```bash
   cmake --build build
   ```

## Activer les fonctionnalités optionnelles

Le paquet samurai définit les options suivantes.
Passez-les avec `-D` lors de la configuration de votre projet, par exemple `-DSAMURAI_WITH_MPI=ON`.
Elles valent toutes `OFF` par défaut.

| Option | Effet | Prérequis |
| --- | --- | --- |
| `SAMURAI_WITH_MPI` | Parallélisme en mémoire distribuée avec MPI. | Boost.MPI et Boost.Serialization, ainsi qu'un HDF5 compilé avec le support de MPI. |
| `SAMURAI_WITH_PETSC` | Solveurs PETSc pour les schémas implicites. | PETSc, trouvé par `pkg-config` : le répertoire qui contient `PETSc.pc` doit figurer dans `PKG_CONFIG_PATH`. |
| `SAMURAI_WITH_OPENMP` | Parallélisme en mémoire partagée avec OpenMP. | Un compilateur qui prend en charge OpenMP. |
| `SAMURAI_WITH_PARMETIS` | La stratégie d'équilibrage de charge `Metis`. | ParMETIS et METIS, ainsi que `SAMURAI_WITH_MPI=ON`. Définissez `PARMETIS_ROOT` si CMake ne les trouve pas. |
| `SAMURAI_WITH_PTSCOTCH` | La stratégie d'équilibrage de charge `Scotch`. | PT-Scotch, ainsi que `SAMURAI_WITH_MPI=ON`. Définissez `PTSCOTCH_ROOT` si CMake ne le trouve pas. |
| `SAMURAI_WITH_STATS` | Les statistiques de maillage de `samurai/statistics.hpp`. | nlohmann_json. |
| `SAMURAI_CHECK_NAN` | Mode débogage : les champs à valeurs flottantes sont remplis de NaN à leur création, et samurai affiche `NaN detected in ...` sur la sortie d'erreur dès qu'il lit une valeur NaN. | Rien. Désactivez-la pour les calculs de production : les vérifications ralentissent le programme. |

Par exemple, pour compiler avec MPI et PETSc :

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSAMURAI_WITH_MPI=ON -DSAMURAI_WITH_PETSC=ON
cmake --build build
```

CMake affiche une ligne telle que `SAMURAI_WITH_MPI = ON` pour chaque option activée.
Avec `SAMURAI_WITH_MPI=ON`, la configuration échoue avec le message `SAMURAI_WITH_MPI=ON needs a parallel HDF5, but the HDF5 found (...) is serial.` si le HDF5 trouvé par CMake ne prend pas en charge MPI.
Le [guide d'installation](installation.md) donne la liste des paquets à installer pour le calcul parallèle.

Pour fixer une option dans `CMakeLists.txt` plutôt que sur la ligne de commande, définissez-la avant `find_package` :

```cmake
set(SAMURAI_WITH_MPI ON CACHE BOOL "Enable MPI")
find_package(samurai REQUIRED)
```

Le paquet définit aussi `SAMURAI_FLUX_CONTAINER`, le conteneur qui stocke les flux des schémas volumes finis : `xtensor` (par défaut) ou `array`.

`SAMURAI_MAX_LEVEL` fixe le niveau maximal par défaut des maillages, `default_config::max_level` : `20` par défaut.
Un maillage qui ne donne pas son propre niveau maximal dans sa configuration ne peut pas contenir de cellules plus fines que ce niveau.
Augmentez-le quand votre simulation demande un maillage plus fin, par exemple `-DSAMURAI_MAX_LEVEL=24`.
Tout type de maillage qui utilise la valeur par défaut a alors une entrée par niveau jusqu'à cette valeur, même quand les niveaux les plus fins restent vides.
Pour donner plus de niveaux à un seul type de maillage, utilisez plutôt `samurai::mesh_config<dim, prediction_stencil_radius, max_level>`.

Fixez la valeur avec cette option, ou comme définition de compilation de tout le programme : tous les fichiers qui incluent samurai doivent voir la même valeur, donc n'écrivez pas `#define SAMURAI_MAX_LEVEL` avant un seul `#include`.

La valeur est un entier décimal de `0` à `30` ; CMake s'arrête sur toute autre valeur.
`30` est la borne pour un domaine large d'une cellule de niveau 0 et qui commence à l'origine.
La coordonnée entière d'une cellule est sa distance à l'origine divisée par sa longueur : avec `N` cellules de niveau 0 entre l'origine et l'extrémité du domaine, le dernier indice de cellule à un niveau donné est `N * 2^level - 1`, et la borne exclue de l'intervalle qui le contient est `N * 2^level`.
Les indices de cellules et les bornes d'intervalles sont tous deux stockés dans un `int`, et doivent donc tous deux y tenir : au niveau 31 sur le domaine unité, le dernier indice `2^31 - 1` tient mais la borne `2^31` ne tient pas.
La borne réelle dépend donc de l'étendue du domaine rapportée au facteur d'échelle, et de l'origine, pas de `SAMURAI_MAX_LEVEL` seul.
samurai la vérifie à la construction du maillage, et lève `std::overflow_error` en donnant le niveau, le facteur d'échelle et l'indice qui ne tient pas.
Les clés de la stratégie d'équilibrage de charge SFC ne gardent par ailleurs que 21 bits par direction en 3D : au-delà, la stratégie lève `std::runtime_error`.

## Exécuter le programme

Lancez le programme avec `--info` :

```bash
./build/my_executable --info
```

Il affiche la version de samurai, les versions de ses dépendances et la configuration de compilation, puis se termine.
Vérifiez que la section `Build configuration` correspond aux options que vous avez passées :

```text
Build configuration
  field container     : xtensor
  flux container      : xtensor
  cell list container : flat_map
  MPI                 : ON
  PETSc               : ON
  OpenMP              : OFF
  ...
  max level           : 20
```

Si vous avez compilé avec MPI, lancez le programme avec votre lanceur MPI :

```bash
mpiexec -n 4 ./build/my_executable
```

## Pour aller plus loin

- [Créez une boîte](box.md) et un [maillage](mesh.md) pour votre simulation.
- [Définissez les options de ligne de commande](options.md) de samurai et ajoutez les vôtres.
- [Mesurez le temps passé dans votre programme](timers.md) avec les chronomètres de samurai.
