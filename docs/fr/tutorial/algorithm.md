# Choisir entre boucle sur les cellules et boucle sur les intervalles

{{ project }} propose deux boucles pour parcourir les cellules d'un maillage : {cpp:func}`samurai::for_each_cell` appelle une fonction une fois par cellule, et {cpp:func}`samurai::for_each_interval` l'appelle une fois par intervalle de cellules.
Dans ce tutoriel, nous utilisons les deux sur un champ 1D : nous fixons la valeur initiale d'un champ cellule par cellule, puis nous lui appliquons un schéma décentré amont intervalle par intervalle.
Nous verrons au passage quelle boucle convient à quel type de travail.

Cette page traite des deux boucles appelées sur toutes les cellules d'un maillage.
Le {doc}`guide pratique sur les boucles <../howto/loop>` montre comment les restreindre aux cellules fantômes, à un seul niveau ou à un sous-ensemble, et comment exécuter la boucle sur les cellules en parallèle.
La {doc}`page d'API des algorithmes <../api/algorithm>` recense toutes les surcharges.

## Avant de commencer

Nous supposons que vous avez lu le {doc}`tutoriel sur les intervalles <interval>` et le {doc}`tutoriel sur les champs <field>` : vous savez que {{ project }} stocke les cellules de chaque niveau sous forme d'intervalles selon $x$, et qu'on accède à un champ soit avec une cellule, `u[cell]`, soit avec un niveau et un intervalle, `u(level, i)`.

Le code de ce tutoriel reprend les premières étapes du {doc}`tutoriel Burgers 1D <1d_burgers_amr>`, dans le répertoire `demos/tutorial/AMR_1D_Burgers/` du dépôt {{ project }}.
Pour l'exécuter, il vous faut un répertoire de compilation de {{ project }}, comme décrit dans le {doc}`guide pratique d'installation <../howto/installation>`.

## Le maillage

Les deux étapes utilisent le même maillage : le segment $[-3, 3]$, dont toutes les cellules sont au niveau 6.
C'est un {cpp:class}`samurai::CellArray` construit à partir d'une boîte :

```{literalinclude} ../../../demos/tutorial/AMR_1D_Burgers/step_1/main.cpp
  :language: c++
  :start-at: constexpr std::size_t dim
  :end-at: mesh[init_level]
  :dedent:
```

Toutes les cellules sont au même niveau et se touchent, si bien que ce maillage contient un seul intervalle, qui couvre tout le segment.

## Fixer la valeur initiale cellule par cellule

Nous partons d'une fonction chapeau : $\phi(x) = 1 - |x|$ pour $x \in [-1, 1]$ et $\phi(x) = 0$ ailleurs.
La fonction `init_sol` crée un champ scalaire `phi` sur le maillage et fixe sa valeur dans chaque cellule :

```{literalinclude} ../../../demos/tutorial/AMR_1D_Burgers/step_1/init_sol.hpp
  :language: c++
  :start-at: template <class Mesh>
```

{cpp:func}`samurai::for_each_cell` prend le maillage et une fonction à un paramètre, la cellule.
Elle appelle la fonction une fois pour chaque cellule du maillage, à tous les niveaux.
Dans la fonction :

- `cell.center(0)` est la coordonnée $x$ du centre de la cellule, un `double`.
- `phi[cell]` est la valeur de `phi` dans cette cellule. Ici, nous y écrivons ; on peut la lire de la même façon.

Le corps de la fonction est du C++ scalaire ordinaire : il traite un nombre à la fois et peut se brancher avec un `if` selon la valeur de `x`.
C'est la raison d'être de la boucle sur les cellules : la valeur de chaque cellule ne dépend que de cette cellule, et le code est plus lisible quand il est écrit pour une seule cellule.

Pour voir le résultat, compilez et exécutez l'étape 1 depuis le répertoire source de {{ project }} :

```bash
cmake --build build --target tutorial-burgers1d-step-1
./build/demos/tutorial/AMR_1D_Burgers/step_1/tutorial-burgers1d-step-1
```

Le programme affiche le maillage, puis écrit `amr_1d_burgers_step_1.h5` et `amr_1d_burgers_step_1.xdmf` dans le répertoire courant.
Pour tracer la fonction chapeau à partir de ces fichiers, suivez le {doc}`guide pratique de visualisation <../howto/plot>`.

## Appliquer un schéma intervalle par intervalle

Nous résolvons ensuite l'équation de Burgers $\partial_t \phi + \partial_x (\phi^2 / 2) = 0$ avec un schéma décentré amont.
La nouvelle valeur dans la cellule $i$ dépend de la valeur dans la cellule $i$ et dans sa voisine de gauche $i - 1$ :

$$
\phi_i^{n+1} = \phi_i^n - \frac{\Delta t}{2 \Delta x} \left( (\phi_i^n)^2 - (\phi_{i-1}^n)^2 \right)
$$ (tutorial-loop-upwind)

La fonction `update_sol` de l'étape 2 calcule {eq}`tutorial-loop-upwind` pour toutes les cellules :

```{literalinclude} ../../../demos/tutorial/AMR_1D_Burgers/step_2/update_sol.hpp
  :language: c++
  :start-at: template <class Field>
```

{cpp:func}`samurai::for_each_interval` prend le maillage et une fonction à trois paramètres :

- `level` : le niveau de l'intervalle.
- `interval` : l'intervalle, c'est-à-dire les indices $x$ d'une suite de cellules consécutives.
- les indices dans les autres directions ($y$, $z$). Le maillage est 1D, ce tableau est donc vide et la fonction ne le nomme pas.

Dans la fonction :

- `ii` est `interval` privé de sa première et de sa dernière cellule.
- `phi(level, ii)` est une vue xtensor sur les valeurs de `phi` pour toutes les cellules de `ii`.
- `ii - 1` est `ii` décalé d'une cellule vers la gauche, donc `phi(level, ii - 1)` contient la voisine de gauche de chaque cellule de `ii`.
- Le membre de droite est une expression xtensor portant sur tout l'intervalle. L'affecter à `phi_np1(level, ii)` calcule les nouvelles valeurs de toutes ces cellules en une seule instruction.
- `xt::noalias` indique à xtensor que les deux membres ne se recouvrent pas (ce sont deux champs différents), si bien qu'il écrit directement dans `phi_np1`, sans temporaire.

Sur le maillage de cette page, la boucle appelle la fonction une seule fois, sur l'intervalle $[0, 384)$ du niveau 6.
Sa cellule 0 commence au bord gauche de la boîte, $x = -3$, et sa cellule 383 se termine au bord droit, $x = 3$.
Le schéma montre les deux extrémités de cet intervalle et des intervalles que la fonction en dérive :

```{diagram}
:figure: shifted_interval

Seules la première et la dernière cellules de chaque rangée sont dessinées ; la marque de coupure remplace les cellules 6 à 377.
Chaque flèche va d'une cellule de `ii - 1` à sa voisine de droite dans `ii`.
La rangée du bas est `interval - 1` : sa première cellule, $-1$, barrée en rouge, se trouve à gauche de la boîte et n'appartient pas au maillage.
Les lignes rouges en pointillés marquent les bords de la boîte, là où le maillage s'arrête.
```

Le schéma lit une voisine, et la boucle sur les intervalles l'exprime directement : décaler l'intervalle donne d'un coup les valeurs de toutes les voisines, et l'expression s'applique à toute la rangée de cellules.
Comme `phi(level, ii)` est une vue et non un nombre, les fonctions mathématiques viennent de xtensor (ici, `pow` se résout en `xt::pow`), et non de la bibliothèque standard C++.

La voisine de gauche de la première cellule de l'intervalle est hors du maillage, c'est pourquoi `ii` exclut cette cellule.
Avec `phi(level, interval - 1)` à la place, la boucle demande la cellule $-1$, qui n'existe pas, et le programme s'arrête sur une exception `std::out_of_range` indiquant que l'intervalle est introuvable.
Le tutoriel Burgers 1D remplace cette astuce par des cellules fantômes à l'étape 3.

Compilez et exécutez l'étape 2 de la même façon :

```bash
cmake --build build --target tutorial-burgers1d-step-2
./build/demos/tutorial/AMR_1D_Burgers/step_2/tutorial-burgers1d-step-2
```

Le programme affiche une ligne `Iteration = ... Time = ...` par pas de temps jusqu'à ce que le temps atteigne 1.5, puis écrit `amr_1d_burgers_step_2.h5` et `amr_1d_burgers_step_2.xdmf`.
Pour cette condition initiale, la solution exacte forme un choc à $t = 1$ : le tracé à $t = 1.5$ montre donc le chapeau déplacé vers la droite, avec un front raide.

## Quelle boucle utiliser

Les deux boucles parcourent les mêmes cellules ; elles diffèrent par ce que reçoit la fonction.

| | {cpp:func}`samurai::for_each_cell` | {cpp:func}`samurai::for_each_interval` |
| --- | --- | --- |
| La fonction est appelée | une fois par cellule | une fois par intervalle |
| Elle reçoit | une {cpp:class}`samurai::Cell` : niveau, centre, longueur, indices | un niveau, un intervalle et les autres indices |
| Accès au champ | `u[cell]`, une valeur | `u(level, i)`, une vue sur les valeurs de l'intervalle |
| Le corps s'écrit en | code scalaire, avec `if` et les fonctions mathématiques standard | expressions xtensor, avec les fonctions mathématiques de xtensor |
| Voisines | non fournies par la cellule | intervalles décalés, `u(level, i - 1)` |

Utilisez la boucle sur les cellules quand la valeur dans une cellule ne dépend que de cette cellule, comme pour une condition initiale ou un terme source ponctuel : le code est écrit pour une seule cellule et peut se brancher librement.
Utilisez la boucle sur les intervalles quand le calcul lit des cellules voisines, comme pour un stencil, ou quand vous voulez mettre à jour toute une rangée de cellules avec une seule expression.

## Ce que nous avons fait

Nous avons fixé un champ cellule par cellule avec {cpp:func}`samurai::for_each_cell`, puis l'avons mis à jour intervalle par intervalle avec {cpp:func}`samurai::for_each_interval`, en atteignant les voisines des cellules par décalage de l'intervalle.

## Pour aller plus loin

- {doc}`Guide pratique sur les boucles <../howto/loop>` : les mêmes boucles en 2D, sur d'autres cellules que celles de la solution, et en parallèle.
- {doc}`Tutoriel Burgers 1D <1d_burgers_amr>` : cellules fantômes et raffinement adaptatif de maillage pour le schéma de cette page.
- {doc}`operator_on_subset` : calculer sur une partie du maillage décrite par une expression ensembliste.
- {doc}`Page d'API des algorithmes <../api/algorithm>` : toutes les surcharges des fonctions de boucle.
