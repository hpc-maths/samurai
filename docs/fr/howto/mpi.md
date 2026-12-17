# Guide pratique : exécuter un programme samurai avec MPI

Ce guide vous montre comment compiler un programme samurai avec MPI, l'exécuter sur plusieurs processus et vérifier qu'il calcule le même résultat que sur un seul processus.
L'exemple adapte un maillage, affiche le nombre de cellules de chaque processus et deux valeurs globales, puis sauvegarde le maillage avec son champ.

## Avant de commencer

- Vous savez compiler un programme samurai avec CMake. Sinon, consultez le [guide pratique sur les projets CMake](cmake.md).
- Le programme appelle `samurai::initialize(argc, argv)` au début de `main` et `samurai::finalize()` à la fin.
  Dans une compilation MPI, `initialize` appelle `MPI_Init` et `finalize` appelle `MPI_Finalize`.
  Avec PETSc, ce sont `PetscInitialize` et `PetscFinalize` qui s'en chargent.
- Le maillage est un maillage de multirésolution, construit à partir d'une `samurai::Box` ou d'un `samurai::DomainBuilder` non périodique.
  Les solveurs PETSc ne s'exécutent sur plusieurs processus que sur un domaine qui est une boîte : sur un domaine troué, ils lèvent une `std::runtime_error`.

## Installer les dépendances parallèles

Une compilation MPI de samurai requiert une implémentation de MPI, Boost.MPI avec Boost.Serialization, et une bibliothèque HDF5 compilée avec le support de MPI.

- Avec conda, installez `mpich`, `libboost-mpi`, `libboost-devel`, `libboost-headers` et `'hdf5=*=mpi_*'`.
- Pour une compilation depuis les sources, créez l'environnement du dépôt, qui contient aussi ParMETIS :

  ```bash
  conda env create --file conda/mpi-environment.yml
  conda activate samurai-mpi-env
  ```

- Avec spack, installez la variante `+mpi`.

Le [guide d'installation](installation.md) donne les commandes complètes pour chaque méthode.

## Compiler avec MPI

La façon d'activer MPI dépend de l'endroit où vous compilez :

- Dans votre propre projet CMake, définissez `SAMURAI_WITH_MPI` avant `find_package(samurai)`, ou passez-la en ligne de commande :

  ```bash
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSAMURAI_WITH_MPI=ON
  cmake --build build
  ```

- Dans l'arborescence des sources de samurai, pour les démos, les tests et les extraits de la documentation, passez `WITH_MPI` :

  ```bash
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DWITH_MPI=ON
  ```

  Ajoutez `-DSAMURAI_WITH_PARMETIS=ON` pour la stratégie d'équilibrage de charge ParMETIS.

Les deux options ajoutent la définition de compilation `SAMURAI_WITH_MPI` et lient Boost.MPI et Boost.Serialization.
La configuration s'arrête avec `HDF5 is not parallel. Please install a parallel version.` lorsque la bibliothèque HDF5 trouvée par CMake ne prend pas en charge MPI.
Pour vérifier la compilation, lancez votre programme avec `--info` : la section `Build configuration` affiche `MPI : ON`.

Le code qui appelle directement MPI ou Boost.MPI doit se trouver dans un bloc `#ifdef SAMURAI_WITH_MPI`, afin que le même source compile encore sans MPI.
L'exemple ci-dessous procède ainsi pour ses réductions.

## Écrire le programme

Le programme adapte un maillage à un pic situé près du coin inférieur gauche du carré unité.
Chaque processus compte ensuite ses propres cellules et calcule l'intégrale de `u` sur ses propres cellules.
Le rang 0 rassemble les nombres de cellules avec `boost::mpi::gather`, et `boost::mpi::all_reduce` somme les nombres de cellules et les intégrales sur tous les processus.

```{literalinclude} snippet/mpi/mpi_adapt.cpp
  :language: c++
```

Tout le reste se passe de code MPI : `samurai::mra::make_mesh` répartit le maillage entre les processus, l'adaptation échange avec les processus voisins les cellules dont elle a besoin, et `samurai::save` écrit tous les processus dans un seul fichier.
Tous les processus doivent appeler les fonctions collectives (le constructeur du maillage, l'adaptation, `samurai::update_ghost_mr`, `samurai::save`) dans le même ordre.

## Exécuter sur plusieurs processus

Lancez le programme avec votre lanceur MPI en précisant le nombre de processus :

```bash
mpiexec -n 4 ./mpi_adapt
```

Sur 1, 2 et 4 processus, le programme affiche :

```{literalinclude} snippet/mpi/mpi_adapt_np1_output.txt
  :language: text
```

```{literalinclude} snippet/mpi/mpi_adapt_np2_output.txt
  :language: text
```

```{literalinclude} snippet/mpi/mpi_adapt_np4_output.txt
  :language: text
```

Le nombre total de cellules ne dépend pas du nombre de processus.
L'intégrale diffère au dernier chiffre sur 4 processus : chaque processus somme d'abord ses propres cellules, si bien que les additions se font dans un autre ordre.

Les cellules ne sont pas réparties équitablement.
Avant toute adaptation, le constructeur du maillage découpe le domaine à son niveau initial en blocs contigus de lignes, un bloc par processus.
L'adaptation raffine ensuite près du pic, dans les lignes des rangs 0 et 1, et déraffine le reste.
La figure 1 de {ref}`plate-mpi-subdomains` montre les quatre bandes.

```{plate} Les sous-domaines de quatre processus
:figure: mpi_subdomains
:label: plate-mpi-subdomains

**Fig. 1.** Les rangs après `mpiexec -n 4 ./mpi_adapt`.
Le constructeur du maillage attribue à chaque rang 32 lignes de niveau 7, soit un quart du carré.
L'adaptation garde chaque cellule sur son rang : le rang 1, qui contient le pic, finit avec la plupart des cellules et le rang 3 avec 16.

**Fig. 2.** Les rangs du même programme exécuté avec `--load-balancing-at 1`.
L'équilibreur de charge trie les cellules le long de la courbe de Hilbert, comme l'explique la {doc}`référence sur l'équilibrage de charge <../reference/load_balancing>`, et découpe cet ordre en quatre morceaux de 395, 395, 395 et 394 cellules.
Le rang 1 reçoit une petite région autour du pic, là où les cellules sont les plus fines.

*Chaque rang a sa propre teinte et son propre motif, et des traits épais séparent les rangs.
Les cellules des niveaux 6 et 7 ont un contour plus pâle, pour que leur rang reste visible.
Les deux figures sont tracées à partir du fichier `mpi_adapt_size_4.h5` de chaque exécution.*
```

### Voir la sortie de chaque processus

`samurai::initialize` redirige la sortie standard de tous les rangs autres que 0 vers `/dev/null`, pour qu'une exécution sur 100 processus n'affiche pas chaque ligne 100 fois.
La sortie d'erreur n'est pas redirigée.
Passez `--dont-redirect-output` pour conserver la sortie standard de chaque rang, par exemple pendant le débogage :

```bash
mpiexec -n 4 ./mpi_adapt --dont-redirect-output
```

La dernière ligne du programme provient désormais de chaque processus.
Les processus écrivent en même temps, si bien que l'ordre de ces lignes change d'une exécution à l'autre :

```text
rank 0: 490 cells
rank 1: 955 cells
rank 2: 118 cells
rank 3: 16 cells
total: 1579 cells
integral of u: 1.570796323809258e-02
rank 0 saved 490 cells
rank 1 saved 955 cells
rank 2 saved 118 cells
rank 3 saved 16 cells
```

L'option n'est définie que dans une compilation MPI.

## Équilibrer la charge

Pour redistribuer les cellules après l'adaptation, passez `--load-balancing-at N`.
L'adaptation construite par `samurai::make_MRAdapt` rééquilibre alors le maillage tous les `N` appels, à partir du premier, et déplace avec les cellules les champs qu'elle adapte.
La valeur par défaut est 0, qui ne rééquilibre jamais.

```bash
mpiexec -n 4 ./mpi_adapt --load-balancing-at 1
```

```{literalinclude} snippet/mpi/mpi_adapt_load_balancing_output.txt
  :language: text
```

Chaque rang contient maintenant un quart des cellules, et chaque sous-domaine est un morceau de la courbe de Hilbert, comme le montre la figure 2 de {ref}`plate-mpi-subdomains`.

Chaque rééquilibrage déplace des cellules et des valeurs de champs entre les processus. Dans une boucle en temps, choisissez `N` assez grand pour que ce coût reste faible, et assez petit pour que la charge ne dérive pas trop entre deux rééquilibrages.
L'option utilise toujours la courbe de Hilbert, avec le même poids pour chaque cellule.
Pour une autre stratégie, un poids par niveau ou des statistiques sur la migration, appelez vous-même un `LoadBalancer`, comme l'explique la {doc}`référence sur l'équilibrage de charge <../reference/load_balancing>`.

## Sauvegarder les résultats

`samurai::save` est collective : chaque processus l'appelle avec le même répertoire et le même nom de fichier, et tous les processus écrivent dans un seul fichier HDF5.
L'exemple inclut le nombre de processus dans le nom du fichier, afin que des exécutions sur des nombres de processus différents ne s'écrasent pas mutuellement.

Sur plusieurs processus, les cellules du rang `r` sont stockées sous `/mesh/rank_<r>/` dans le fichier HDF5.
`h5ls -r mpi_adapt_size_4.h5` affiche :

```text
/mesh/rank_0/connectivity Dataset {490, 4}
/mesh/rank_0/fields/u    Dataset {490}
/mesh/rank_0/points      Dataset {583, 3}
/mesh/rank_1/connectivity Dataset {955, 4}
...
```

Sur un seul processus, les jeux de données se trouvent directement sous `/mesh`, comme dans une compilation sans MPI.
Le rang 0 écrit seul le fichier XDMF.
Celui-ci contient une collection spatiale avec un élément Grid par processus possédant des cellules, nommé `mesh_rank_<r>`, de sorte que ParaView ouvre tout le maillage d'un coup et peut le colorer par processus.
Le [guide pratique sur la sauvegarde](save.md) décrit les autres arguments de `save`, ainsi que `samurai::local_save`, qui écrit un fichier par processus.

## Comparer le résultat à celui d'un seul processus

Quel que soit le nombre de processus, le maillage doit avoir les mêmes cellules et les champs les mêmes valeurs que sur un seul processus, aux erreurs d'arrondi près.
`python/compare.py` le vérifie : il apparie les cellules de deux fichiers par leurs coordonnées, quel que soit le processus qui les possède, et compare chaque champ.
Donnez-lui les deux noms de fichiers sans l'extension `.h5` :

```bash
mpiexec -n 1 ./mpi_adapt
mpiexec -n 4 ./mpi_adapt
python python/compare.py mpi_adapt_size_1 mpi_adapt_size_4
```

```text
files mpi_adapt_size_1.h5 and mpi_adapt_size_4.h5 are the same
```

Le script requiert `h5py` et `numpy`.
Il compare les champs avec une tolérance absolue de `1e-12` par défaut ; modifiez-la avec `--tol`, et ajoutez une tolérance relative avec `--rtol`.
Lorsque les fichiers diffèrent, il affiche le nombre de cellules qui diffèrent et le plus grand écart, puis se termine avec un code de retour non nul, ce qui permet de l'utiliser dans un test.
Le test `tests/test_load_balancing.py` l'utilise ainsi pour comparer chaque stratégie d'équilibrage de charge à une exécution sur un seul processus.

## Ce qui dépend du nombre de processus

- Le maillage et les champs coïncident avec ceux de l'exécution sur un seul processus, aux erreurs d'arrondi près.
  Les sommes globales, comme l'intégrale ci-dessus, peuvent différer dans les derniers chiffres, car l'ordre des additions dépend de la répartition des cellules.
- Les cellules que possède chaque processus dépendent du nombre de processus et de l'équilibrage de charge.
  Ne supposez pas qu'une cellule se trouve sur un rang donné.
- L'organisation des fichiers de sortie dépend du nombre de processus, mais `compare.py` et ParaView lisent toutes les organisations.
- Un point de reprise écrit par `samurai::dump` sur un certain nombre de processus peut être lu par `samurai::load` sur un autre : `load` rééquilibre les cellules.
  Consultez le [guide pratique sur la reprise](restart.md#restart-on-another-number-of-mpi-processes).

## Voir aussi

- [Guide pratique : installer samurai](installation.md), pour les paquets MPI de chaque méthode d'installation.
- [Guide pratique : créer un projet CMake pour samurai](cmake.md), pour `SAMURAI_WITH_MPI` et les autres options d'un projet utilisateur.
- [Guide pratique : adapter un maillage par multirésolution](adapt.md), pour l'adaptation qu'exécute l'exemple.
- [Guide pratique : sauvegarder votre maillage et vos champs samurai](save.md), pour les fichiers de sortie.
- [Guide pratique : reprendre une simulation à partir d'un point de reprise](restart.md), pour les points de reprise sur plusieurs processus.
- La {doc}`référence sur les sous-domaines MPI <../reference/mpi_subdomains>`, pour la partition, ce que chaque processus détient des autres et les messages d'un pas de temps.
- La {doc}`référence sur l'équilibrage de charge <../reference/load_balancing>`, pour les stratégies, les poids et les options de l'équilibreur de charge.
