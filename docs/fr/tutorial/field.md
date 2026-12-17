# Stockage et accès aux champs

Dans ce tutoriel, nous voyons comment {{ project }} stocke les valeurs d'un champ sur le maillage du {doc}`tutoriel sur les intervalles <interval>`.
Nous créons ensuite un champ et écrivons ses valeurs, d'abord cellule par cellule, puis intervalle de cellules par intervalle de cellules.

## Avant de commencer

Ce tutoriel s'appuie sur la structure de données décrite dans le {doc}`tutoriel sur les intervalles <interval>` : les intervalles, les niveaux, l'indice `@` et les y-offsets.
Les exemples de code utilisent un maillage samurai ; le [guide pratique sur les maillages](../howto/mesh.md) montre comment en créer un.
Ils nécessitent l'en-tête `<samurai/field.hpp>`.

(field-storage)=

## Stockage d'un champ

Un champ est une valeur (champ scalaire) ou un nombre fixe de valeurs (champ vectoriel) associé à chaque cellule d'un maillage.
Nous voulons accéder à ces valeurs avec une syntaxe du type `field(level, i, j, k)`, où `i` est un intervalle de cellules selon $x$ au niveau `level` et `j`, `k` sont les indices selon $y$ et $z$, comme sur un maillage cartésien uniforme.
Pour cela, il faut relier le tableau où sont stockées les valeurs du champ au maillage représenté par un `samurai::CellArray`.

### Un exemple en 1D

Nous reprenons le maillage 1D du tutoriel sur les intervalles, avec ses cinq intervalles : $[0, 2)$ et $[5, 6)$ au niveau 0, $[4, 7)$ et $[8, 10)$ au niveau 1, $[14, 16)$ au niveau 2.

Les valeurs d'un champ sont stockées dans un unique tableau contigu, avec une entrée par cellule.
Sa taille est la somme des tailles de tous les intervalles selon $x$, soit 10 ici.
Les cellules sont numérotées du niveau le plus grossier au niveau le plus fin et, à chaque niveau, de gauche à droite.
Cet ordre diffère de l'ordre des cellules selon $x$ : la cellule 5 du niveau 0, à l'extrémité droite du maillage, est l'entrée 2, avant toutes les cellules du niveau 1.

```{plate} Le tableau d'un champ sur un maillage 1D
:figure: field_storage_1d
:label: plate-field-1d

**Fig. 1.** En haut, les 10 entrées d'un champ $u$ sur le maillage, regroupées par niveau.
En dessous, les cellules du maillage, une ligne par niveau, chacune avec son indice selon $x$.
Un connecteur relie chaque cellule à l'entrée qui stocke sa valeur.
Les cellules du niveau 2 et leurs entrées sont en [rouge]{.sm-red}.

**Fig. 2.** L'intervalle $[14, 16)$ du niveau 2 tel que {{ project }} l'affiche.
Son indice, $-6$, ajouté à l'indice selon $x$ de chaque cellule, donne son entrée : 8 et 9.
```

Par exemple :

- `field(0, 0)` est l'entrée 0 et appartient à l'intervalle $[0, 2)$ au niveau 0 ;
- `field(2, 14)` est l'entrée 8 et appartient à l'intervalle $[14, 16)$ au niveau 2.

Les cellules d'un intervalle sont contiguës dans le tableau, si bien qu'un entier par intervalle suffit pour les retrouver : l'indice donné par l'opérateur `@`.
L'entrée d'une cellule est son indice selon $x$ augmenté de l'indice de son intervalle.
{ref}`plate-field-1d` suit l'intervalle $[14, 16)@-6$ du niveau 2 : ses cellules 14 et 15 sont les entrées $14 - 6 = 8$ et $15 - 6 = 9$.

Selon la même règle, l'indice de chaque intervalle est :

- niveau 0 : $[0, 2)@0$, $[5, 6)@-3$ ;
- niveau 1 : $[4, 7)@-1$, $[8, 10)@-2$ ;
- niveau 2 : $[14, 16)@-6$.

### Un exemple en 2D

Nous reprenons le maillage 2D du tutoriel sur les intervalles.
Les cellules sont numérotées de la même façon : du niveau le plus grossier au niveau le plus fin et, à chaque niveau, ligne par ligne, de la ligne du bas à la ligne du haut et de gauche à droite selon $x$ :

```{diagram}
:figure: field_storage_2d

L'entrée de chaque cellule du maillage 2D.
La ligne $y = 15$ du niveau 2, en [rouge]{.sm-red}, est l'intervalle $[14, 16)@21$ : son indice donne les entrées 35 et 36.
```

Par exemple :

- `field(0, 0, 0)` est l'entrée 0 et appartient à l'intervalle $[0, 4)$ pour $y = 0$ au niveau 0 ;
- `field(2, 14, 15)` est l'entrée 35 et appartient à l'intervalle $[14, 16)$ pour $y = 15$ au niveau 2.

Comme en 1D, l'indice d'un intervalle selon $x$ donne les entrées de ses cellules.
L'intervalle $[14, 16)$ pour $y = 15$ au niveau 2 contient les entrées 35 et 36, son indice vaut donc 21 : $14 + 21 = 35$ et $15 + 21 = 36$.

Avec ces indices, le `samurai::CellArray` complet s'écrit :

```text
level 0:
    x: [0, 4)@0, [0, 1)@4, [3, 4)@2, [0, 1)@6, [3, 4)@4, [0, 3)@8
    y: [0, 4)@0
    y-offset: [0, 1, 3, 5, 6]

level 1:
    x: [2, 6)@9, [2, 6)@13, [2, 4)@17, [5, 6)@16, [2, 6)@20, [6, 8)@20, [6, 7)@22
    y: [2, 8)@-2
    y-offset: [0, 1, 2, 4, 5, 6, 7]

level 2:
    x: [8, 10)@21, [8, 10)@23, [14, 16)@19, [14, 16)@21
    y: [8, 10)@-8, [14, 16)@-12
    y-offset: [0, 1, 2, 3, 4]
```

Les intervalles selon `y` et les y-offsets sont ceux construits dans le tutoriel sur les intervalles ; seuls les indices des intervalles selon `x` sont nouveaux.

Un maillage samurai (uniforme, multirésolution ou adaptatif) contient plusieurs tableaux de cellules (cell arrays) : les cellules de la solution, leurs cellules fantômes, etc.
Il numérote les cellules de son tableau de cellules de référence, qui les contient toutes, et donne le même indice à un intervalle dans chacun des autres tableaux de cellules.
Un champ sur un tel maillage a donc une entrée par cellule du tableau de cellules de référence, cellules fantômes comprises.

## Création d'un champ

Un champ se crée sur un maillage : un `samurai::CellArray`, un `samurai::LevelCellArray` ou un maillage samurai comme celui que renvoie `samurai::mra::make_mesh`.
Nous créons un champ scalaire de type `double` nommé `u` avec `samurai::make_scalar_field`, et un champ vectoriel de type `double` à 2 composantes nommé `v` avec `samurai::make_vector_field` :

```c++
auto u = samurai::make_scalar_field<double>("u", mesh);
auto v = samurai::make_vector_field<double, 2>("v", mesh);
```

Le nom du champ est le nom de son jeu de données (dataset) lorsque nous l'enregistrons au format HDF5.
Ces deux appels allouent les valeurs mais ne les initialisent pas.
Le [guide pratique sur les champs](../howto/field.md) présente les autres formes de ces fonctions, qui affectent une constante ou évaluent une fonction sur chaque cellule.

## Accès aux valeurs d'un champ

{{ project }} offre deux manières d'accéder aux valeurs d'un champ : cellule par cellule, ou intervalle de cellules par intervalle de cellules.

### Accès par cellule

La première manière utilise une {cpp:class}`samurai::Cell` et l'opérateur `[]`.
Une cellule contient son niveau, ses coordonnées entières (`indices`) et sa position dans le tableau du champ (`index`), ainsi que sa longueur et le point d'origine du maillage.
Pour en savoir plus sur les cellules, consultez les {ref}`propriétés des cellules <cell>` dans le tutoriel sur les intervalles.

Nous construisons rarement une cellule nous-mêmes.
Pour une cellule isolée, le maillage la fournit à partir de son niveau et de ses coordonnées entières :

```c++
auto cell = mesh.get_cell(level, i, j); // i, j: integer coordinates of the cell

u[cell]    = 1.;
v[cell][1] = 2.;
```

Sur le champ scalaire, `u[cell]` est la valeur de la cellule.
Sur le champ vectoriel, `v[cell]` contient les 2 composantes de la cellule, et le second `[]` sélectionne l'une d'elles.
Le constructeur de {cpp:class}`samurai::Cell` existe aussi : `samurai::Cell<dim, TInterval>{origin_point, scaling_factor, level, indices, index}`.

La plupart du temps, les cellules proviennent d'une boucle sur les cellules du maillage, comme nous le verrons dans le {doc}`tutoriel suivant <algorithm>`.

### Accès par intervalle

La seconde manière accède aux valeurs comme sur un maillage cartésien uniforme : `u(level, i, j)` en 2D, `u(level, i, j, k)` en 3D.
Le niveau est nécessaire pour savoir à quoi se rapportent les indices : `i = 1` au niveau 0 et `i = 1` au niveau 10 sont des cellules différentes.
L'autre différence avec un maillage uniforme est que `i` n'est pas un indice unique mais un intervalle selon $x$, tandis que `j` et `k` sont des entiers.
`i` doit être contenu dans un intervalle du maillage à ce niveau.
`u(level, i, j)` donne d'un coup les valeurs de toutes les cellules de `i`.

Le programme suivant, tiré du [guide pratique sur les boucles](../howto/loop.md), crée un maillage multirésolution 2D sur $[0, 1]^2$ et affecte à un champ scalaire la fonction $u(x, y) = e^{-20\left((x - 0.5)^2 + (y - 0.5)^2\right)}$, un intervalle à la fois :

```{literalinclude} ../howto/snippet/loop/for_each_interval_field.cpp
:language: c++
:start-at: samurai::Box<double, dim> box
:end-at: samurai::for_each_interval(mesh, init);
:dedent:
```

`samurai::for_each_interval` appelle la fonction une fois par intervalle du maillage, avec le niveau, l'intervalle `i` et l'indice selon $y$ `j = index[0]`.
`x` contient les coordonnées selon $x$ des centres des cellules de l'intervalle et `y` la coordonnée selon $y$ de la ligne, un nombre unique, toutes deux mesurées depuis le centre $(0.5, 0.5)$ de la boîte.

Les valeurs du champ sont stockées par défaut dans un conteneur xtensor, si bien que `u(level, i, j)` est une [vue xtensor](https://xtensor.readthedocs.io/en/latest/view.html) sur le tableau du champ.
Nous pouvons lui affecter une expression xtensor, évaluée au moment de l'affectation, comme le fait l'exemple avec `xt::arange` et `xt::exp`.
L'API de xtensor est proche de celle de NumPy, voir [From NumPy to xtensor](https://xtensor.readthedocs.io/en/latest/numpy.html).
Lorsque samurai est compilé avec le conteneur de champ Eigen (option CMake `SAMURAI_FIELD_CONTAINER=eigen3` des sources de samurai, qui définit `SAMURAI_FIELD_CONTAINER_EIGEN3`), `u(level, i, j)` est à la place une vue indexée Eigen, et les fonctions xtensor ne s'y appliquent pas.

Sur un champ vectoriel, `v(level, i, j)` contient toutes les composantes des cellules de `i` : une ligne par cellule et une colonne par composante.
Pour écrire une seule composante, placez son indice en premier.
La ligne suivante, qui suppose `x` et `y` définis comme dans la boucle ci-dessus, affecte la deuxième composante de `v` :

```c++
v(1, level, i, j) = xt::cos(x) * xt::sin(y);
```

Un champ vectoriel à une seule composante conserve cette disposition : `v(level, i, j)` a une colonne, et non une valeur par cellule, et ne se combine donc pas avec un champ scalaire.
Sélectionnez explicitement la composante pour copier un champ scalaire `u` dans un champ vectoriel `v1` à une composante :

```c++
auto v1 = samurai::make_vector_field<double, 1>("v1", mesh);

v1(0, level, i, j) = u(level, i, j); // v1(level, i, j) has shape (cells, 1)
```

```{warning}
`v1(level, i, j) * u(level, i, j)` compile : xtensor diffuse (broadcast) les formes (cells, 1) et (cells) en un tableau de forme (cells, cells).
Écrivez plutôt `v1(0, level, i, j) * u(level, i, j)`.
```

## Ce que nous avons vu

Nous avons vu comment {{ project }} numérote les cellules d'un maillage pour stocker un champ dans un seul tableau, et comment l'indice `@` de chaque intervalle donne la position de ses cellules.
Nous avons créé un champ scalaire et un champ vectoriel, et écrit leurs valeurs avec `u[cell]` et `u(level, i, j)`.

## Pour aller plus loin

- Le {doc}`tutoriel sur les boucles <algorithm>` montre comment parcourir les cellules et les intervalles d'un maillage.
- Le [guide pratique sur les champs](../howto/field.md) recense les manières de créer et d'initialiser un champ.
- Le [guide pratique sur les boucles](../howto/loop.md) montre comment affecter des valeurs de champ sur les cellules de votre choix.
