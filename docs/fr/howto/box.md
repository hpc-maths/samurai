# Guide pratique : créer un domaine samurai à partir de boîtes

Un domaine samurai est la région de l'espace que couvre votre maillage.
Ce guide montre comment le définir avec des boîtes : une seule boîte pour un rectangle ou un pavé, plusieurs boîtes réunies pour un domaine en L ou en T, et des boîtes retirées du domaine pour y percer des trous.

## Avant de commencer

- samurai est installé : consultez le [guide d'installation](installation.md).
- Votre programme se compile avec samurai : consultez le [guide CMake](cmake.md).
- Le domaine est formé de boîtes alignées sur les axes.
  Pour des obstacles décrits par une fonction level-set ou lus dans un fichier de surface (OBJ), consultez le {doc}`guide pratique sur la géométrie <geometry>`.

## Créer une seule boîte

Une `samurai::Box<double, dim>` se construit à partir de son coin inférieur et de son coin supérieur.
Cette boîte 3D va de $(0, 0, 0)$ à $(1, 1, 1)$ :

```{literalinclude} snippet/box/3d_box.cpp
  :language: c++
```

Une boîte 2D se construit de la même façon, avec deux coordonnées par coin.
Celle-ci va de $(-1, -1)$ à $(1, 1)$ :

```{literalinclude} snippet/box/2d_box.cpp
  :language: c++
```

Une seule boîte suffit pour construire n'importe quel maillage samurai : consultez le [guide des maillages](mesh.md).

## Réunir plusieurs boîtes

Pour construire un domaine qui est la réunion de plusieurs boîtes, utilisez un `samurai::DomainBuilder<dim>`.
Son constructeur prend la première boîte, et chaque appel à `add` en ajoute une autre.
Les boîtes peuvent se toucher ou se chevaucher.

Ce domaine en L est un rectangle $2 \times 1$ surmonté, sur sa moitié gauche, d'un carré $1 \times 1$ :

```{literalinclude} snippet/box/2d_union.cpp
  :language: c++
```

`add` et le constructeur acceptent soit deux coins, soit une `samurai::Box<double, dim>`.

## Percer des trous

Pour retirer une boîte du domaine, appelez `remove` sur le `DomainBuilder`.
Ce domaine est le carré de $(-1, -1)$ à $(1, 1)$ percé d'un trou de $(0, 0)$ à $(0.4, 0.4)$ :

```{literalinclude} snippet/box/2d_box_with_hole.cpp
  :language: c++
```

samurai applique tous les `remove` après tous les `add`, quel que soit l'ordre des appels.
Une boîte ajoutée à l'intérieur d'un trou reste donc retirée.

Vérifiez que vos appels décrivent bien la forme voulue.
Le schéma ci-dessous représente les domaines des deux derniers extraits, avec les coins passés à chaque appel.

```{diagram}
:figure: box_domains

À gauche, le domaine en L de `2d_union.cpp` : la boîte du constructeur et celle de `add`, chacune tracée en tirets, forment un seul domaine.
À droite, le domaine de `2d_box_with_hole.cpp` : le carré du constructeur, dont on a retiré la boîte de `remove`.
Le domaine est grisé et son bord, trous compris, est tracé en trait épais.
Un point marque chaque coin passé à un appel : le coin inférieur est annoté en dessous, le coin supérieur au-dessus.
```

## Construire le maillage

Passez le `DomainBuilder` à `samurai::mra::make_mesh`, qui construit un maillage multirésolution (`MRMesh`).
Cet extrait de la [démo de convection linéaire avec obstacle](https://github.com/hpc-maths/samurai/blob/main/demos/FiniteVolume/linear_convection_obstacle.cpp) construit le maillage du domaine percé d'un trou :

```{literalinclude} ../../../demos/FiniteVolume/linear_convection_obstacle.cpp
  :language: c++
  :start-at: samurai::DomainBuilder<dim> domain
  :end-at: make_mesh(domain, config);
  :dedent: 4
```

Pour compiler et exécuter la démo complète, consultez la section « Exécuter un schéma autour d'un obstacle » du {doc}`guide pratique sur la géométrie <geometry>`.

`max_stencil_size(6)` fixe la taille du stencil dont a besoin le schéma WENO5 de la démo.
Le stencil détermine aussi la taille minimale d'un trou : consultez la section de dépannage ci-dessous.

Un `DomainBuilder` a les limites suivantes :

- Seule `samurai::mra::make_mesh` l'accepte. `samurai::amr::make_mesh` et `samurai::UniformMesh` prennent une seule `samurai::Box`.
- Le maillage ne peut pas être périodique : `make_mesh` lève une `std::runtime_error` avec le message `Periodicity is not implemented with DomainBuilder.`
- Le maillage ne peut pas être créé lorsque samurai est compilé avec MPI (`SAMURAI_WITH_MPI`) : `make_mesh` lève une `std::runtime_error` avec le message `MPI is not implemented with DomainBuilder.`

## Vérifier le résultat

Construisez le maillage du domaine en L, affichez son nombre de cellules et sauvegardez-le :

```{literalinclude} snippet/box/check_domain.cpp
  :language: c++
```

Le programme affiche `768`.
`make_mesh` crée toutes les cellules au niveau maximal, ici 4 : les cellules ont donc un côté de $2^{-4}$, et le domaine, d'aire 3, en contient $3 \times 4^4 = 768$.

Ouvrez `l_shaped_domain.xdmf` dans ParaView ou VisIt : vous voyez la forme en L.
Le [guide de sauvegarde](save.md) décrit les fichiers de sortie.

## Dépannage

### Un trou trop petit pour les conditions aux limites

Le programme s'arrête avec ce message :

```text
The hole ... is too small to apply the BC at level ...
```

samurai place des cellules fantômes à l'intérieur de chaque trou pour appliquer les conditions aux limites.
Chaque côté d'un trou doit donc mesurer au moins $2 r$ cellules du niveau minimal, où $r$ est le rayon du stencil fixé dans la configuration du maillage (`max_stencil_radius`, ou la moitié de `max_stencil_size`, arrondie à l'entier supérieur).
samurai porte $r$ à 2 s'il est plus petit, sauf si la configuration appelle `disable_minimal_ghost_width()`.

```{diagram}
:figure: hole_ghost_bands

Une rangée de cellules du niveau minimal traversant un trou, pour $r = 2$, les cellules étant numérotées à partir du bord gauche du trou.
Les cellules du domaine sont grisées et les cellules fantômes du trou sont tracées en tirets.
Les conditions aux limites de chaque bord utilisent les $r$ cellules fantômes qui lui sont adjacentes : $[0, 2)$ pour le bord gauche, au-dessus de la rangée, et l'accolade sous la rangée pour le bord droit.
Un trou de $2 r = 4$ cellules contient les deux bandes ; avec 3 cellules, la cellule $[1, 2)$ appartient aux deux, en rouge.
`Mesh_base::compute_scaling_factor`, dans `include/samurai/mesh.hpp`, effectue cette vérification : il rejette toute boîte retirée dont le plus petit côté est inférieur à $2 r$ fois la longueur d'une cellule au niveau minimal.
```

Par défaut, samurai diminue le facteur d'échelle (la longueur d'une cellule au niveau 0) jusqu'à ce que chaque trou soit assez grand.
Si vous fixez `scaling_factor` dans la configuration du maillage, samurai conserve votre valeur et s'arrête alors avec ce message.
Diminuez `scaling_factor`, augmentez `min_level` ou agrandissez le trou.

## Voir aussi

- [Guide des maillages](mesh.md) : maillages uniformes, multirésolution et AMR.
- [Guide de sauvegarde](save.md) : écrire le maillage et ses champs au format HDF5.
- {doc}`Référence de la classe Box <../api/box>`.
- {doc}`Guide pratique sur la géométrie <geometry>` : obstacles décrits par une fonction level-set, maillage 3D construit à partir d'une surface OBJ avec `samurai::from_geometry`, et schéma de volumes finis exécuté sur un domaine percé d'un trou.
