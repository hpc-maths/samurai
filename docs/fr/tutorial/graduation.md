# Graduation d'un maillage

```{toctree}
:hidden:

graduation_case_1
graduation_case_2
graduation_case_3
```

```{definition} maillage gradué
:label: def-graded-mesh

Un maillage est gradué lorsque deux cellules voisines diffèrent d'au plus un niveau : une cellule de niveau $l$ ne touche, par une face ou par un coin, que des cellules de niveaux $l - 1$, $l$ et $l + 1$.
```

Deux cellules sont en contact par une face lorsqu'elles partagent une partie d'un côté, et en contact par un coin lorsqu'elles ne partagent qu'un sommet.

```{diagram}
:figure: graduation_allowed

Trois maillages du carré unité, où chaque cellule porte son niveau.
À gauche, les cellules qui se touchent diffèrent d'au plus un niveau : le maillage est gradué.
Au milieu, deux cellules de niveau 3 partagent une partie d'un côté avec la cellule de niveau 1.
À droite, une cellule de niveau 3 ne partage qu'un sommet avec la cellule de niveau 1.
Les cellules de chaque saut de deux niveaux sont hachurées en [rouge]{.sm-red}, et le côté ou le sommet qu'elles partagent est tracé en rouge.
`samurai::make_graduation` laisse le maillage de gauche tel quel et raffine la cellule de niveau 1 dans les deux autres.
```

Le raffinement adaptatif de maillage a besoin de cette propriété, car les valeurs des cellules fantômes de niveau $l$ sont reconstruites à partir du niveau immédiatement plus grossier ou immédiatement plus fin.

Dans cette série de tutoriels, nous écrivons nous-mêmes la graduation avec l'algèbre d'ensembles de {{ project }}, sur trois maillages 2D construits aléatoirement ou à partir d'un critère.
Chaque cas s'accompagne d'une démo dans `demos/tutorial/`, que nous compilons et exécutons.

## Les trois cas

- {doc}`Cas 1 <graduation_case_1>` : le maillage comporte des cellules de plusieurs niveaux qui ne se chevauchent pas, et nous le rendons gradué.
- {doc}`Cas 2 <graduation_case_2>` : le maillage comporte des cellules de plusieurs niveaux qui se chevauchent. Nous supprimons d'abord les chevauchements, puis nous rendons le maillage gradué.
- {doc}`Cas 3 <graduation_case_3>` : le maillage est gradué et un critère de raffinement marque les cellules à raffiner. Nous modifions les marqueurs pour que le maillage raffiné reste gradué.

Le cas 2 reprend l'algorithme du cas 1 : lisez donc d'abord le cas 1.

## Avant de commencer

- Vous disposez d'un répertoire de compilation de {{ project }} configuré à partir des sources, comme décrit dans {ref}`build-from-source`.
  Les commandes de chaque cas s'exécutent depuis la racine du dépôt et utilisent le répertoire de compilation `build`.
- Vous savez construire un {cpp:class}`samurai::CellArray` à partir d'une {cpp:class}`samurai::CellList` et écrire un sous-ensemble avec {cpp:func}`samurai::intersection` et {cpp:func}`samurai::translate`.
- Pour examiner les maillages écrits par les démos, il vous faut un logiciel de visualisation des fichiers `.xdmf`, comme ParaView (voir le {doc}`guide pratique de visualisation <../howto/plot>`).

## Les fonctions de graduation de la bibliothèque

Ces tutoriels montrent le fonctionnement d'une graduation.
Dans votre propre code, utilisez les fonctions de `samurai/algorithm/graduation.hpp` :

- `samurai::make_graduation(ca)` gradue sur place un {cpp:class}`samurai::CellArray`. Son second argument est la largeur de graduation, 1 par défaut.
- `samurai::make_graduation(ca, mesh)` gradue `ca` sur le domaine d'un maillage, avec la largeur de graduation, la périodicité, le rayon du stencil et les voisins MPI de ce maillage. Utilisez-la de préférence lorsque vous disposez d'un maillage : elle lit l'étendue du domaine dans le maillage, alors que la surcharge qui prend la pyramide du domaine parcourt le niveau le plus fin du domaine lorsqu'une direction est périodique.
- {cpp:func}`samurai::graduation` prend un champ de marqueurs d'un maillage AMR, rempli de valeurs `samurai::CellFlag`, et un stencil de directions. Elle modifie les marqueurs pour que le maillage construit à partir d'eux soit gradué, comme dans le cas 3. Les démos AMR, comme `demos/FiniteVolume/AMR_Burgers_Hat.cpp`, l'appellent avant chaque mise à jour du maillage.
- {cpp:func}`samurai::is_graduated` renvoie `true` lorsqu'un maillage ou un tableau de cellules (cell array) est gradué selon les directions du stencil passé en argument. Le stencil par défaut ne contient que les directions des axes.
  Avec ce stencil, `is_graduated` ne détecte pas un contact par un coin entre des cellules distantes de deux niveaux.
  Un stencil formé des quatre directions diagonales détecte les sauts de deux niveaux ou plus, par un coin comme par une face.

L'adaptation multirésolution (`samurai::make_MRAdapt`) gradue le maillage à chaque étape d'adaptation, et {cpp:func}`samurai::graduation` fait de même pour les maillages AMR.
Toutes deux lisent la largeur de graduation dans la configuration du maillage (voir le {doc}`guide pratique sur les maillages <../howto/mesh>`).
