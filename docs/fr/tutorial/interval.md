# Représentation par intervalles d'une grille cartésienne

Dans ce tutoriel, nous voyons comment {{ project }} stocke un maillage cartésien à l'aide d'intervalles d'entiers.
Nous construisons un maillage 1D et un maillage 2D niveau par niveau, nous les affichons, puis nous lisons ligne par ligne la structure affichée.
Pour finir, nous construisons aussi un maillage uniforme à partir d'une boîte.

## Avant de commencer

- {{ project }} est installé : voir le [guide d'installation](../howto/installation.md).
- Vous savez compiler un programme avec {{ project }} : voir le [guide CMake](../howto/cmake.md).
- Pour lancer l'exemple 2D tel quel, il vous faut une compilation de {{ project }} depuis les sources : c'est l'une des démos.

## Introduction

Une grille cartésienne est formée de cellules dont les arêtes ont une longueur donnée.
Sur une grille uniforme, toutes les cellules ont la même longueur.
L'idée centrale de {{ project }} est qu'une grille cartésienne peut être représentée par des intervalles.
Pour l'illustrer, nous partons d'un exemple 1D :

```{diagram}
:figure: cells_of_a_line

Un segment découpé en cinq cellules de bornes réelles.
```

Le domaine entier est l'intervalle $[0, 13)$.
Il est formé de cinq cellules, qui sont elles aussi des intervalles (de gauche à droite) :

- cellule 1 : $[0, 4)$
- cellule 2 : $[4, 5)$
- cellule 3 : $[5, 7)$
- cellule 4 : $[7, 9)$
- cellule 5 : $[9, 13)$

Plusieurs cellules ont la même largeur : on peut donc les regrouper en familles de même largeur (ou de même résolution) :

- largeur 1 : $[4, 5)$
- largeur 2 : $[5, 9)$
- largeur 4 : $[0, 4)$, $[9, 13)$

Comme la résolution de chaque famille est connue, on peut fusionner des cellules contiguës en un seul intervalle et retrouver ensuite les cellules en le redécoupant.
Dans la famille de largeur 2, les deux cellules contiguës $[5, 7)$ et $[7, 9)$ forment l'intervalle $[5, 9)$.
Comme les cellules de $[5, 9)$ ont une largeur de 2, on peut reconstruire les deux cellules.

Si l'on dessine chaque famille sur sa propre ligne, une ligne par résolution, on obtient :

```{diagram}
:figure: cells_by_width

Les mêmes cellules, une ligne par largeur.
Les deux cellules de largeur 2 fusionnent en l'intervalle $[5, 9)$, en [rouge]{.sm-red}.
```

Dans cet exemple, les cellules de largeurs différentes ne se chevauchent pas.
Ce n'est pas obligatoire : un maillage peut comporter des zones de recouvrement, comme celui-ci :

```{diagram}
:figure: overlapping_widths

Des cellules de trois largeurs qui couvrent les mêmes parties du segment.
Les parties couvertes deux fois sont en [rouge]{.sm-red}.
```

:::{remark}
{{ project }} impose certaines contraintes aux cellules : il ne peut donc pas construire exactement les domaines dessinés ci-dessus.
Les sections suivantes expliquent ces contraintes.
:::

## Définition d'un intervalle

L'intervalle est la structure de données principale de {{ project }}.
L'[exemple 1D](#1d-mesh-example) ci-dessous affiche son intervalle de niveau 2 de la façon suivante :

```{diagram}
:figure: printed_interval

L'intervalle $[14, 16)$ tel que {{ project }} l'affiche, partie par partie.
```

```{definition} intervalle
:label: def-interval

Un intervalle est défini par ses valeurs de début et de fin.
Il possède deux autres attributs :

- l'index, en rouge ci-dessus, un décalage qui relie l'intervalle au tableau où sont stockées les données (voir [Lire le maillage affiché](#read-the-printed-mesh)),
- le pas, utilisé pour se déplacer à l'intérieur de l'intervalle.

La position affichée avant la flèche ne fait pas partie de l'intervalle : c'est la place de l'intervalle dans son tableau.
```

:::{warning}

- Dans {{ project }}, le début et la fin d'un intervalle sont des entiers, contrairement aux valeurs réelles de l'introduction.
- La valeur de fin n'est pas incluse : les intervalles sont fermés à gauche et ouverts à droite.

:::

Comme dans l'introduction, un maillage comporte plusieurs résolutions, c'est-à-dire plusieurs tailles de cellules.
Chaque résolution est identifiée par un entier, le niveau.
La longueur d'arête d'une cellule est fixée par son niveau :

```{math}
:label: dx

\Delta x = \frac{1}{2^{level}}.
```

Cette formule utilise le facteur d'échelle par défaut, égal à 1.
Pour un facteur d'échelle $s$, la longueur vaut $\Delta x = s / 2^{level}$ : la [section sur les boîtes](#build-a-grid-from-a-box) montre un maillage où $s = 2$.
Une cellule a la même longueur dans toutes les directions : les cellules sont donc des carrés en 2D et des cubes en 3D.

Les intervalles contiennent des entiers, et non des réels comme dans l'introduction.
Cela fonctionne parce qu'un intervalle appartient à un niveau, et que le niveau donne la taille réelle de ses cellules par {eq}`dx`.
La figure ci-dessous illustre cette idée :

```{diagram}
:figure: interval_on_two_levels

Le même segment à deux niveaux, dessiné en vraie grandeur.
```

Nous avons deux cellules $0$ et $1$ au niveau $l$ : l'intervalle $[0, 2)$ décrit donc ce domaine au niveau $l$.
Au niveau $l + 1$, les cellules sont deux fois plus courtes et le même domaine est l'intervalle $[0, 4)$.

:::{remark}
On pourrait décrire des intervalles fermés comme $[0, 1]$.
Exclure la fin de l'intervalle est important pour l'algèbre des intervalles (voir {ref}`AlgebraOfSet`).
:::

(cell)=

## Propriétés des cellules

À partir d'un intervalle et d'un niveau, on peut reconstruire les cellules correspondantes :

- Le nombre de cellules d'un intervalle est la taille de l'intervalle :

  $$
  size = end - start.
  $$

- Le coin « minimal » d'une cellule (gauche en 1D, inférieur gauche en 2D, inférieur gauche arrière en 3D) de coordonnées entières $(i, j, ...)$ se trouve en

  $$
  corner = (i \Delta x, j \Delta x, ...),
  $$

  où $\Delta x$ est donné par {eq}`dx`.

- Le centre de cette cellule se trouve en

  $$
  center = \left(\left(i + \frac{1}{2}\right) \Delta x, \left(j + \frac{1}{2}\right) \Delta x, ...\right).
  $$

Ces formules valent pour l'origine par défaut, en $0$.
Lorsque le maillage a un autre point d'origine, celui-ci est ajouté au coin et au centre.

## Contraintes de la représentation de la grille

Le début et la fin de chaque intervalle (et donc de chaque cellule) sont des entiers, et les coordonnées réelles en sont déduites à l'aide de $\Delta x$.
Le bord d'une cellule ne peut donc se trouver qu'en certaines coordonnées réelles, et toutes les coordonnées réelles ne sont pas représentables.

Considérons le niveau 1 en 1D, où $\Delta x = 0.5$.
Aucune cellule de ce niveau ne peut avoir son centre en $\frac{1}{3}$.

L'autre contrainte est qu'une cellule de niveau $l$ est incluse dans une cellule de tout niveau inférieur :

```{diagram}
:figure: nested_levels

À gauche, la cellule $[3, 4)$ de niveau $l + 2$ est contenue dans la cellule $[0, 1)$ de niveau $l$.
À droite, une cellule décalée de la moitié de sa longueur franchit le bord de la cellule de niveau $l$ : elle ne peut pas exister.
```

:::{remark}
Cette propriété est nécessaire à l'adaptation du maillage.
:::

## Exemple de maillage 1D

Prenons maintenant un maillage 1D à plusieurs niveaux et regardons comment {{ project }} le stocke :

```{diagram}
:figure: three_levels_1d

Le maillage, puis ses cellules niveau par niveau avec leurs numéros et le crochet de chaque intervalle.
```

Pour chaque niveau, les intervalles sont :

- niveau 0 : $[0, 2)$, $[5, 6)$
- niveau 1 : $[4, 7)$, $[8, 10)$
- niveau 2 : $[14, 16)$

Le niveau et le $\Delta x$ donné par {eq}`dx` fournissent les intervalles réels :

- niveau 0 : $[0, 2)$, $[5, 6)$
- niveau 1 : $[2, 3.5)$, $[4, 5)$
- niveau 2 : $[3.5, 4)$

:::{remark}
Pour que l'exemple reste lisible, il ne comporte pas de zones de recouvrement.
Les tutoriels suivants montrent des maillages avec recouvrements.
Les recouvrements apparaissent souvent lorsque le maillage est adapté et que des cellules fantômes sont nécessaires pour mettre à jour la solution avec un opérateur à stencil (comme les flux d'un schéma volumes finis).
:::

Le programme suivant construit ce maillage :

```{literalinclude} snippet/interval/interval_1d.cpp
:language: c++
```

Il affiche :

```{literalinclude} snippet/interval/interval_1d_output.txt
:language: text
:class: wrap-output
```

Chaque intervalle est affiché sous la forme `position->[start,end)@index:step`, où `position` est la place de l'intervalle dans son tableau.
L'[exemple 2D](#read-the-printed-mesh) explique comment les valeurs d'index sont calculées.

Cet exemple utilise deux structures de données, {cpp:class}`samurai::CellList` et {cpp:class}`samurai::CellArray`.
Toutes deux stockent une entrée par niveau, de 0 jusqu'à un niveau maximal donné en paramètre template.
Le niveau maximal par défaut est `default_config::max_level` (20) : les tableaux par défaut ont donc 21 entrées.

{cpp:class}`samurai::CellList` est conçue pour ajouter de nouveaux intervalles pendant la construction du maillage.
Pour chaque niveau, elle stocke des listes d'intervalles selon la direction x.
En 2D et en 3D, ces listes se trouvent dans une `std::map` imbriquée dont les clés sont les indices dans les autres directions (y, z).

:::{remark}
L'[exemple 2D](#2d-mesh-example) montre comment les clés sont construites.
En 1D, il n'y a pas d'autre direction : la clé est donc vide.
C'est pourquoi nous écrivons `{}` lorsque nous remplissons la {cpp:class}`samurai::CellList`, comme dans `cl[0][{}].add_interval({0, 2});`.
:::

Ajouter des éléments à une {cpp:class}`samurai::CellList` est efficace : la recherche, la suppression et l'insertion dans une `std::map` ont une complexité logarithmique.
Les schémas numériques, en revanche, doivent parcourir les cellules sans avoir à les rechercher.
Nous voulons aussi effectuer des opérations algébriques sur des ensembles d'intervalles, ce qui exige une représentation compacte par intervalles dans chaque direction.

{cpp:class}`samurai::CellArray` fournit cette représentation compressée : chaque direction a sa propre liste d'intervalles, stockée dans un tableau.

Dans notre exemple 1D, la {cpp:class}`samurai::CellList` de ce maillage est :

```text
level 0:
    x: [0, 2), [5, 6)

level 1:
    x: [4, 7), [8, 10)

level 2:
    x: [14, 16)
```

Le {cpp:class}`samurai::CellArray` contient les mêmes intervalles.
La seule différence est que `x` est une `std::forward_list` de {cpp:class}`samurai::Interval` dans {cpp:class}`samurai::CellList` et un `std::vector` de {cpp:class}`samurai::Interval` dans {cpp:class}`samurai::CellArray`.

Un exemple 2D fait mieux ressortir la différence entre les deux structures.

## Exemple de maillage 2D

Considérons le maillage suivant :

```{diagram}
:figure: mesh_2d

Le maillage de la démo `tutorial-2d-mesh`, avec les indices des cellules de chaque niveau selon $x$ et $y$.
Les cellules de niveau 2 sont hachurées en [rouge]{.sm-red}.
```

La {cpp:class}`samurai::CellList` de ce maillage est :

```text
level 0:
    y: 0
        x: [0, 4)
    y: 1
        x: [0, 1), [3, 4)
    y: 2
        x: [0, 1), [3, 4)
    y: 3
        x: [0, 3)

level 1:
    y: 2
        x: [2, 6)
    y: 3
        x: [2, 6)
    y: 4
        x: [2, 4), [5, 6)
    y: 5
        x: [2, 6)
    y: 6
        x: [6, 8)
    y: 7
        x: [6, 7)

level 2:
    y: 8
        x: [8, 10)
    y: 9
        x: [8, 10)
    y: 14
        x: [14, 16)
    y: 15
        x: [14, 16)
```

Les clés de la map de {cpp:class}`samurai::CellList` sont les indices en y, et la valeur associée à chaque clé est la liste des intervalles selon la direction x pour cet indice.

Le {cpp:class}`samurai::CellArray` du même maillage est :

```text
level 0:
    x: [0, 4), [0, 1), [3, 4), [0, 1), [3, 4), [0, 3)
    y: [0, 4)@0
    y-offset: [0, 1, 3, 5, 6]

level 1:
    x: [2, 6), [2, 6), [2, 4), [5, 6), [2, 6), [6, 8), [6, 7)
    y: [2, 8)@-2
    y-offset: [0, 1, 2, 4, 5, 6, 7]

level 2:
    x: [8, 10), [8, 10), [14, 16), [14, 16)
    y: [8, 10)@-8, [14, 16)@-12
    y-offset: [0, 1, 2, 3, 4]
```

Comment construire ce {cpp:class}`samurai::CellArray` à partir de la {cpp:class}`samurai::CellList` ?
Suivons le niveau 2.

D'abord, nous concaténons les intervalles selon la direction x de chaque indice `y`, par ordre croissant de `y`.
Au niveau 2, le tableau x est :

```text
x: [8, 10), [8, 10), [14, 16), [14, 16)
```

Ensuite, nous construisons des intervalles selon la direction y à partir des clés.
Au niveau 2, les clés sont `y = 8, 9, 14, 15`, ce qui donne deux intervalles de valeurs consécutives : $[8, 10)$ et $[14, 16)$.

La forme compressée de la {cpp:class}`samurai::CellList` au niveau 2 est :

```text
x: [8, 10), [8, 10), [14, 16), [14, 16)
y: [8, 10), [14, 16)
```

### Lire le maillage affiché

Il reste à relier chaque valeur de `y` à ses intervalles selon la direction x.
Pour cela, nous utilisons un tableau appelé `y-offset` et l'index de chaque intervalle en `y`, écrit après le signe `@`.

Le tableau `y-offset` indique, pour chaque `y`, où se trouvent ses intervalles selon la direction x dans le tableau x.
Au niveau 2, chaque `y` a un seul intervalle selon la direction x :

- `y = 8` a un intervalle selon la direction x,
- `y = 9` a un intervalle selon la direction x,
- `y = 14` a un intervalle selon la direction x,
- `y = 15` a un intervalle selon la direction x.

Le `y-offset` est donc le tableau `[0, 1, 2, 3, 4]`.
Sa taille est le nombre de valeurs de `y` plus un : les intervalles selon la direction x de la i-ème valeur de `y` sont les entrées du tableau x de `y-offset[i]` à `y-offset[i+1]` (exclu).

Une question demeure : pour un `y` donné, quelle entrée de `y-offset` faut-il lire ?
C'est le rôle de l'index.
Pour `y = 14`, l'entrée est `y-offset[2]`, car `y = 14` est la troisième valeur de `y`.
L'index d'un intervalle en `y` est choisi de sorte que `y + index` soit la position de `y` dans `y-offset`.
Pour l'intervalle $[14, 16)$, l'index vaut `-12`, et `y-offset[y + index] = y-offset[14 - 12] = y-offset[2]`.
Ensuite, `y-offset[2] = 2` et `y-offset[3] = 3` : la ligne `y = 14` a pour seul intervalle `x[2]`, $[14, 16)$.

Au niveau 1, une ligne peut contenir plusieurs intervalles.
L'intervalle en `y` est $[2, 8)$ avec l'index `-2` : la ligne `y = 4` se lit donc en `y-offset[4 - 2] = y-offset[2]`.
Comme `y-offset[2] = 2` et `y-offset[3] = 4`, ses intervalles sont `x[2]` et `x[3]`, $[2, 4)$ et $[5, 6)$ : le trou en $x = 4$ est comblé par des cellules de niveau 2.
La {ref}`plate-lookup` suit ces deux lectures.

```{plate} Lire une ligne dans un tableau de cellules d'un niveau (level cell array)
:figure: level_lookup
:label: plate-lookup

**Fig. 1.** Le maillage de `tutorial-2d-mesh`.
*a*, la ligne $y = 4$ du niveau 1, en [rouge]{.sm-red} : les cellules 2, 3 et 5.
*b*, la ligne $y = 14$ du niveau 2 : les cellules 14 et 15.

**Fig. 2.** Les tableaux du niveau 1.
L'index $-2$ de l'intervalle en `y` envoie la ligne $y = 4$ vers `y-offset[2]` ; `y-offset[2]` et `y-offset[3]` délimitent ses entrées dans `x`, de 2 à 4 exclu.

**Fig. 3.** Les tableaux du niveau 2.
Le second intervalle en `y` contient $y = 14$ ; son index $-12$ l'envoie vers `y-offset[2]`, et la ligne a la seule entrée 2 de `x`.
```

Le même calcul du `y-offset` et des index aux niveaux 0 et 1 donne le {cpp:class}`samurai::CellArray` complet présenté plus haut.

Les intervalles selon la direction x portent eux aussi un index.
Il donne la position de chaque cellule dans le stockage d'un champ défini sur le maillage : la cellule `x` d'un intervalle est stockée en `x + index`.
Les cellules sont numérotées les unes à la suite des autres, niveau par niveau.
Au niveau 0, le premier intervalle $[0, 4)$ contient les cellules 0 à 3 : son index vaut donc 0.
L'intervalle suivant, $[0, 1)$, contient la cellule 4 : son index vaut donc $4 - 0 = 4$, et $[3, 4)$ contient la cellule 5 : son index vaut donc $5 - 3 = 2$.

:::{remark}
La compression d'une {cpp:class}`samurai::CellList` en {cpp:class}`samurai::CellArray` est récursive sur les directions.
Le même algorithme fonctionne en 3D et en dimension supérieure.
:::

### Lancer l'exemple 2D

La démo `tutorial-2d-mesh` construit ce maillage.
Elle initialise {{ project }} avec `samurai::initialize`, ajoute les intervalles niveau par niveau, affiche le {cpp:class}`samurai::CellArray` et enregistre le maillage :

```{literalinclude} ../../../demos/tutorial/2D_mesh.cpp
:language: c++
:start-after: SPDX-License-Identifier
```

Compilez-la et lancez-la depuis le répertoire de compilation de votre build de {{ project }} depuis les sources :

```bash
cmake --build build --target tutorial-2d-mesh
./build/demos/tutorial/tutorial-2d-mesh
```

Elle affiche le {cpp:class}`samurai::CellArray` :

```{literalinclude} snippet/interval/2d_mesh_representation_output.txt
:language: text
:class: wrap-output
```

Les lignes `cells` de `dim 0` sont les tableaux x, les lignes `cells` de `dim 1` sont les intervalles en y, et les lignes `offsets` sont les tableaux `y-offset`, affichés sous forme de paires `(position: value)`.
Le programme écrit aussi le maillage dans `2d_mesh_construction.h5` et `2d_mesh_construction.xdmf`, dans le répertoire courant.
Utilisez les options `--path` et `--filename` pour les modifier.

## Construire une grille à partir d'une boîte

Jusqu'ici, nous avons construit chaque {cpp:class}`samurai::CellArray` à partir d'une {cpp:class}`samurai::CellList`.
Un {cpp:class}`samurai::CellArray` peut aussi contenir, à un niveau donné, une grille cartésienne uniforme définie par une boîte :

- la boîte peut être 1D, 2D ou 3D,
- ses coins peuvent être donnés en entiers (indices de cellules) ou en coordonnées réelles.

L'exemple suivant utilise une boîte en coordonnées réelles :

```{literalinclude} snippet/interval/2d_mesh_box.cpp
:language: c++
```

La boîte est définie par ses coins « minimal » (inférieur gauche en 2D) et « maximal » (supérieur droit en 2D).
Dans cet exemple, la boîte est $[-1, 1] \times [-1, 1]$.
L'origine du maillage est le coin minimal de la boîte, $(-1, -1)$ : les coordonnées entières commencent donc à 0.
Comme aucun facteur d'échelle n'est donné, {{ project }} en calcule un à partir des longueurs des côtés de la boîte.
Ici, les deux côtés ont une longueur de 2 et le facteur d'échelle vaut $s = 2$.
Au niveau 3, la longueur d'une cellule vaut $\Delta x = 2 / 2^3 = 0.25$ : la boîte contient donc $8 \times 8$ cellules :

```{literalinclude} snippet/interval/2d_mesh_box_output.txt
:language: text
:class: wrap-output
```

:::{warning}
La taille des cellules à un niveau donné est fixe, et les bords des cellules tombent sur des coordonnées entières.
Pour certaines boîtes en coordonnées réelles, aucun bord de cellule ne tombe exactement sur les bornes de la boîte.
{{ project }} étend alors la boîte de sorte que chaque côté soit un multiple du facteur d'échelle, avec une erreur d'au plus 5 % de la longueur de chaque côté par défaut.
:::

## Ce que nous avons construit

Nous avons construit un maillage 1D et un maillage 2D avec {cpp:class}`samurai::CellList`, nous les avons compressés en {cpp:class}`samurai::CellArray`, et nous avons lu les intervalles, les index et les décalages qu'affiche {{ project }}.
Nous avons aussi construit un maillage uniforme à partir d'une boîte.

## Pour aller plus loin

- Le {doc}`tutoriel sur les champs <field>` associe des données aux cellules d'un maillage.
- Le [guide CMake](../howto/cmake.md) met en place votre propre projet utilisant {{ project }}.
- Le [guide sur les boîtes](../howto/box.md) construit des domaines à partir de plusieurs boîtes.
