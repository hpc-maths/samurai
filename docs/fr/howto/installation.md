# Guide pratique : installer samurai

Ce guide explique comment installer samurai pour le calcul séquentiel ou parallèle (MPI), soit avec un gestionnaire de paquets, soit à partir du code source.

Choisissez l'une des méthodes suivantes :

- [Installer avec conda](#install-with-conda) si vous voulez utiliser samurai dans votre propre projet.
- [Installer avec spack](#install-with-spack) si votre cluster utilise spack.
- [Compiler à partir des sources](#build-from-source) si vous voulez lancer les démos, utiliser la version de développement ou contribuer.

samurai est une bibliothèque C++ header-only. Quelle que soit la méthode choisie, il vous faut aussi un compilateur C++ et CMake pour compiler les programmes qui l'utilisent.

(install-requirements)=

## Prérequis

samurai a besoin de :

- un compilateur C++20 (la CI compile samurai avec GCC 13 à 15 et Clang 20 à 22) ;
- CMake 3.16 ou plus récent ;
- xtensor dans une version postérieure à 0.25 (la configuration s'arrête sur une erreur avec la 0.25 ou une version antérieure) ;
- HighFive 3.0 ou plus récent, avec HDF5 ;
- CLI11 dans une version antérieure à 2.5 ;
- fmt ;
- pugixml.

Certaines fonctionnalités optionnelles demandent en plus :

- PETSc, avec `pkg-config` pour le trouver, pour assembler et résoudre des systèmes linéaires ;
- MPI pour le calcul parallèle, avec une implémentation de MPI (par exemple MPICH), Boost avec ses composantes `serialization` et `mpi`, et un HDF5 compilé avec le support de MPI ;
- un compilateur qui prend en charge OpenMP pour le parallélisme en mémoire partagée.

Les fichiers `conda/environment.yml` et `conda/mpi-environment.yml` du dépôt donnent les versions exactes des paquets utilisés par la CI.

(install-with-conda)=

## Installer avec conda

samurai est distribué sur le canal `conda-forge`. Les commandes suivantes fonctionnent avec `conda`, `mamba` et `micromamba`.

1. Installez samurai :

   ```bash
   conda install -c conda-forge samurai
   ```

2. Installez un compilateur C++, CMake et un outil de compilation :

   ```bash
   conda install -c conda-forge cxx-compiler cmake make
   ```

   Si vous préférez Ninja à Make, installez `ninja` à la place de `make`.
   Vous pouvez aussi utiliser un compilateur déjà présent sur votre système, à condition qu'il prenne en charge C++20.

3. Si vous avez besoin de PETSc, installez-le avec `pkg-config` :

   ```bash
   conda install -c conda-forge petsc pkg-config
   ```

4. Si vous avez besoin du calcul parallèle, installez une implémentation de MPI, Boost.MPI et une version de HDF5 compilée avec le support de MPI :

   ```bash
   conda install -c conda-forge mpich libboost-mpi libboost-devel libboost-headers 'hdf5=*=mpi_*'
   ```

   Les guillemets autour de `hdf5=*=mpi_*` empêchent votre shell de développer le `*`.
   La chaîne de build `mpi_*` sélectionne une version de HDF5 liée à MPI : si HDF5 est séquentiel, samurai s'arrête à la configuration avec le message `HDF5 is not parallel. Please install a parallel version.`.

Pour utiliser dans votre propre code le samurai installé, passez à [Vérifier l'installation](#check-the-installation).

(install-with-spack)=

## Installer avec spack

1. Installez samurai et chargez-le dans votre environnement :

   ```bash
   spack install samurai
   spack load samurai
   ```

2. Pour activer des fonctionnalités optionnelles, ajoutez le variant correspondant :

   ```bash
   spack install samurai +mpi
   ```

   | Variant | Effet |
   | --- | --- |
   | `+mpi` | Support de MPI, avec HDF5 parallèle et Boost.MPI |
   | `+openmp` | Support d'OpenMP |
   | `+check_nan` | Détecte les valeurs NaN dans les calculs |

   PETSc est toujours installé comme dépendance : aucun variant n'est nécessaire pour lui. `spack info samurai` donne la liste des versions et des variants disponibles.

(build-from-source)=

## Compiler à partir des sources

Cette méthode utilise un environnement conda pour les dépendances. Si vous les installez autrement, vérifiez qu'elles satisfont les {ref}`prérequis <install-requirements>` et sautez l'étape 2.

1. Clonez le dépôt :

   ```bash
   git clone https://github.com/hpc-maths/samurai
   cd samurai
   ```

2. Créez et activez l'environnement conda adapté à votre cas.

   Pour le calcul séquentiel :

   ```bash
   conda env create --file conda/environment.yml
   conda activate samurai-env
   ```

   Pour le calcul parallèle (MPICH, Boost.MPI, HDF5 avec MPI et ParMETIS) :

   ```bash
   conda env create --file conda/mpi-environment.yml
   conda activate samurai-mpi-env
   ```

3. Installez un compilateur C++, sauf si votre système dispose déjà d'un compilateur C++20.
   Les fichiers d'environnement n'en contiennent pas :

   ```bash
   conda install -c conda-forge cxx-compiler
   ```

4. Si vous avez besoin de PETSc, installez-le dans le même environnement :

   ```bash
   conda install -c conda-forge petsc pkg-config
   ```

5. Configurez la compilation.
   Remplacez `<install-dir>` par le répertoire où vous voulez installer samurai :

   ```bash
   cmake . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=<install-dir>
   ```

   Ajoutez à cette commande les options des fonctionnalités dont vous avez besoin :

   | Option | Effet |
   | --- | --- |
   | `-DWITH_MPI=ON` | Compile avec MPI. Nécessite Boost.MPI et un HDF5 parallèle. |
   | `-DWITH_PETSC=ON` | Compile les démos et les tests qui utilisent PETSc. Nécessite PETSc et `pkg-config`. |
   | `-DWITH_OPENMP=ON` | Compile avec OpenMP. |
   | `-DSAMURAI_WITH_PARMETIS=ON` | Active la stratégie d'équilibrage de charge ParMETIS. Nécessite `-DWITH_MPI=ON`. |
   | `-DBUILD_DEMOS=ON` | Compile toutes les démos avec la cible `all`. |
   | `-DBUILD_TESTS=ON` | Compile la suite de tests. |
   | `-DSAMURAI_CELL_LIST_CONTAINER=list_of_intervals` | Stocke les lignes d'une `LevelCellList` dans des `std::map` et des listes simplement chaînées au lieu de vecteurs triés (`flat_map`, le choix par défaut). |

   Par exemple, pour une compilation parallèle avec PETSc :

   ```bash
   cmake . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=<install-dir> -DWITH_MPI=ON -DWITH_PETSC=ON
   ```

   ```{important}
   L'étape de configuration nécessite un accès au réseau.
   À chaque nouvelle configuration, CMake télécharge depuis GitHub les utilitaires CMake [project_options](https://github.com/aminya/project_options), et `-DBUILD_TESTS=ON` télécharge en plus GoogleTest.
   Sur une machine sans accès au réseau, faites la configuration sur une machine qui en a un, ou fournissez le téléchargement par `FETCHCONTENT_SOURCE_DIR__PROJECT_OPTIONS`.
   ```

6. Installez samurai :

   ```bash
   cmake --build build --target install
   ```

   samurai étant header-only, cette étape copie les en-têtes et les fichiers du paquet CMake dans `<install-dir>`.

`WITH_MPI`, `WITH_PETSC` et `WITH_OPENMP` s'appliquent aux démos et aux tests de ce répertoire de compilation.
Un projet qui utilise le samurai installé active ces fonctionnalités avec `SAMURAI_WITH_MPI`, `SAMURAI_WITH_PETSC` et `SAMURAI_WITH_OPENMP` avant `find_package(samurai)`.

### Conan et vcpkg

Conan et vcpkg ne sont pas pris en charge.
Le dépôt contient un `conanfile.py` et un `vcpkg.json`, et CMake propose les options `ENABLE_CONAN_OPTION` et `ENABLE_VCPKG`, mais aucun job de CI ne les teste, et `conanfile.py` demande xtensor 0.24.7, que la configuration refuse.

(check-the-installation)=

## Vérifier l'installation

Si vous avez compilé à partir des sources, compilez et lancez une démo depuis le répertoire de compilation que vous avez configuré.
Cette commande compile puis exécute un schéma volumes finis d'advection sur un maillage adaptatif :

```bash
cmake --build build --target finite-volume-advection-2d
./build/demos/FiniteVolume/finite-volume-advection-2d --Tf 0.05
```

La démo exécute le schéma deux fois, avec des stencils de prédiction de taille 0 puis 1, et affiche une ligne par pas de temps :

```text
iteration 0: t = ..., dt = ...
iteration 1: t = ..., dt = ...
...
```

À la fin, le répertoire courant contient les fichiers de solution `FV_advection_2d_pred_0.xdmf` et `FV_advection_2d_pred_1.xdmf`, chacun avec son fichier de données `.h5`.
Avec `-DWITH_MPI=ON`, les noms contiennent le nombre de processus, par exemple `FV_advection_2d_pred_0_size_1.xdmf`.
Vous pouvez ouvrir les fichiers `.xdmf` dans ParaView.

Si vous avez compilé avec `-DWITH_MPI=ON`, lancez aussi la démo sur deux processus :

```bash
mpiexec -n 2 ./build/demos/FiniteVolume/finite-volume-advection-2d --Tf 0.05
```

Elle écrit `FV_advection_2d_pred_0_size_2.xdmf` et `FV_advection_2d_pred_1_size_2.xdmf`, avec leurs fichiers de données `.h5`.

Si vous avez installé samurai avec conda ou spack, vérifiez l'installation en compilant un premier programme à l'aide du [guide pratique sur le projet CMake](cmake.md).

## Voir aussi

- [Créer un projet CMake pour samurai](cmake.md)
- [Créer un maillage samurai](mesh.md)
