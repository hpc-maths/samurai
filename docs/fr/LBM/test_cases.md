# Cas tests de Boltzmann sur réseau avec multirésolution

Cette page recense les cas tests qui valident la méthode de Boltzmann sur réseau couplée à la multirésolution (MR-LBM) dans {{ project }}.
Pour chaque cas, elle donne les équations cibles, les conditions initiales et aux limites, les paramètres, ainsi que le programme de `demos/LBM` qui l'exécute.

Les cas unidimensionnels sont tirés de {ref}`Bellotti et al. (2022a) <ref-lbm-mr-1d>`.
Le problème de Lax-Liu et l'allée de von Kármán sont tirés de {ref}`Bellotti et al. (2022b) <ref-lbm-mr-2d>`.
Les figures de ces cas sont reproduites à partir des articles.

Chaque cas dispose d'un programme `new_*.cpp` dans `demos/LBM`, écrit avec le formalisme `schemes/lbm` (`#include <samurai/schemes/lbm.hpp>`).
Ces programmes sont compilés avec les démos, sous forme de cibles nommées `lbm-new-*`.
Leurs paramètres par défaut ne correspondent pas toujours à ceux de l'article : chaque section indique les différences.

Pour compiler et exécuter l'un des programmes `new_*.cpp`, configurez {{ project }} avec les démos activées, compilez la cible, puis lancez l'exécutable depuis le répertoire de compilation :

```bash
cmake -S . -B build -DBUILD_DEMOS=ON
cmake --build build --target lbm-new-D1Q222-euler-sod
./build/demos/LBM/lbm-new-D1Q222-euler-sod
```

Chaque programme affiche ses options avec `--help` et écrit sa solution avec `samurai::save` dans le répertoire indiqué par `--path`.

```{note}
Les programmes qui ont produit les figures de cette page et les tableaux d'erreur des articles ne figurent plus dans `demos/LBM`.
Ils se trouvent dans l'historique du dépôt : la version [v0.33.0](https://github.com/hpc-maths/samurai/tree/v0.33.0/demos/LBM) est la dernière qui les contient (`test_D1Q*.cpp` et `D*Q*_*.cpp`).
Ils sont écrits avec une ancienne API et ne compilent pas avec la version actuelle de {{ project }}.
```

Les cas tests utilisent six ensembles de vitesses.
Le schéma ci-dessous représente chaque ensemble avec les indices de ses vitesses $c_\alpha$ dans les programmes `new_*.cpp`, ainsi que la vitesse du réseau $\lambda$ de chaque cas qui l'utilise.
La vitesse physique associée à $c_\alpha$ est $\lambda c_\alpha$.

```{diagram}
:figure: lbm_velocity_sets

Les six ensembles de vitesses sur leurs nœuds du réseau. Chaque vitesse $c_\alpha$ est une flèche allant du nœud central au nœud qu'elle atteint en un pas de temps, et la vitesse nulle $c_0$ est le point nommé dans la légende sous son ensemble. Les schémas vectoriels juxtaposent ces ensembles : D1Q222 est formé de trois D1Q2, D2Q4444 de quatre D2Q4, et D2Q5444 d'un D2Q5 et de trois D2Q4.
```

## Schéma D1Q2 pour les équations d'advection et de Burgers

Le problème cible est la loi de conservation scalaire

$$
\partial_t u + \partial_x \varphi(u) = 0,
\qquad
\varphi(u) =
\begin{cases}
3u/4 & \text{(advection)}, \\
u^2/2 & \text{(Burgers)}.
\end{cases}
$$

Le schéma D1Q2 a pour vitesses $\pm\lambda$, avec $\lambda = 1$.
Le domaine est $\Omega = [-3, 3]$.
L'article traite cinq tests :

| Test | Équation | Donnée initiale $u(t=0, x)$ | Temps final $T$ |
| --- | --- | --- | --- |
| I | advection | $e^{-20x^2}$ | 0.4 |
| II | advection | $\chi_{\lvert x \rvert \leq 1/2}(x)$ | 0.4 |
| III | Burgers | $(1 + \tanh(100x))/2$ | 0.4 |
| IV | Burgers | $\chi_{\lvert x \rvert \leq 1/2}(x)$ | 0.7 |
| V | Burgers | $(1 + x)\,\chi_{[-1, 0)}(x) + (1 - x)\,\chi_{[0, 1)}(x)$ | 1.3 |

Le programme `new_D1Q2_advection.cpp` (cible `lbm-new-D1Q2-advection`) exécute le même schéma avec la vitesse d'advection $3/4$, ou avec le flux de Burgers via `--burgers`, ce qui porte $\lambda$ à au moins 2.
Il n'implémente pas les cinq données initiales ci-dessus : son domaine est $[-1, 1]$ avec des bords périodiques, et sa donnée initiale est $\sin(\pi x)$.

```{figure} ./figures/D1Q2.png
:width: 100%
:align: center
:alt: Deux courbes en fonction de x sur [-3, 3]. À gauche, le niveau de chaque cellule : niveau 2 près des extrémités du domaine, niveau 4 au milieu, jusqu'au niveau 7 autour de x = -1 et jusqu'au niveau 9 seulement près de x = 1.1. À droite, la solution : nulle jusqu'à x = -1, une rampe rectiligne jusqu'à environ 0.95 près de x = 1.1, puis un saut qui la ramène à zéro.

Test V à $T = 1.3$ (tiré de l'article) : niveaux du maillage adaptatif (à gauche) et solution sur les cellules (à droite).
```

## Schémas D1Q3 et D1Q5 pour le système de Saint-Venant

Le problème est une rupture de barrage pour le système de Saint-Venant :

$$
\begin{cases}
\partial_t h + \partial_x (h u) = 0, \\
\partial_t (h u) + \partial_x (h u^2 + g h^2/2) = 0, \\
h(t=0, x) = 2\,\chi_{x < 0}(x) + \chi_{x \geq 0}(x), \\
u(t=0, x) = 0,
\end{cases}
$$

avec la constante de gravité $g = 1$.
Cette donnée initiale engendre une onde de détente se propageant vers la gauche et un choc se propageant vers la droite.
Le schéma D1Q3 a pour vitesses $\{0, \pm\lambda\}$ et le schéma D1Q5 $\{0, \pm\lambda, \pm 2\lambda\}$, avec $\lambda = 2$.
Le domaine est $\Omega = [-1, 1]$ et le temps final est $T = 0.2$.

Les programmes suivants implémentent ce cas :

- `new_D1Q3_shallow_waters_dam.cpp` (cible `lbm-new-D1Q3-shallow-waters-dam`) utilise la même donnée initiale et les mêmes paramètres, avec $T = 1$ par défaut (option `--Tf`).
  Des parois réfléchissantes (bounce-back) ferment les deux extrémités du domaine ; avec `--bc antibounceback`, l'extrémité droite est un réservoir ouvert de hauteur $h = 1$.
- `new_D1Q5_shallow_waters_dam.cpp` (cible `lbm-new-D1Q5-shallow-waters-dam`) utilise la même donnée initiale et les mêmes paramètres, avec $T = 0.35$ par défaut et des bords à gradient nul.

```{figure} ./figures/D1Q5.png
:width: 100%
:align: center
:alt: Deux courbes en fonction de x sur [-1, 1]. À gauche, le niveau de chaque cellule, de 3 aux extrémités du domaine jusqu'à 9 autour de la détente près de x = -0.2 et du choc près de x = 0.4. À droite, la hauteur h décroît de 2 à environ 1.45 dans la détente, puis chute à 1 au choc ; le débit hu croît de 0 à environ 0.6, puis retombe à 0 au choc.

Schéma D1Q5 (figure 6 de l'article) : niveaux du maillage adaptatif (à gauche) et moments conservés $h$ et $hu$ (à droite).
```

## Schéma vectoriel D1Q222 pour le système d'Euler

Le système cible est le tube à choc de Sod pour les équations d'Euler :

$$
\begin{cases}
\partial_t \rho + \partial_x (\rho u) = 0, \\
\partial_t (\rho u) + \partial_x (\rho u^2 + p) = 0, \\
\partial_t E + \partial_x (E u + p u) = 0, \\
\rho(t=0, x) = \chi_{x < 0}(x) + \tfrac{1}{8}\,\chi_{x \geq 0}(x), \\
u(t=0, x) = 0, \\
p(t=0, x) = \chi_{x < 0}(x) + \tfrac{1}{10}\,\chi_{x \geq 0}(x),
\end{cases}
$$

avec la loi de pression $E = \rho u^2/2 + p/(\gamma - 1)$, où $\gamma = 1.4$ est le rapport des chaleurs spécifiques.
L'énergie totale initiale vaut donc $E = 5/2$ pour $x < 0$ et $E = 1/4$ pour $x \geq 0$.

Le schéma juxtapose trois schémas D1Q2, un pour chacune des quantités $\rho$, $\rho u$ et $E$, couplés par leurs équilibres.
La vitesse du réseau est $\lambda = 3$, le domaine est $\Omega = [-1, 1]$ et le temps final est $T = 0.4$.

Le programme `new_D1Q222_euler_sod.cpp` (cible `lbm-new-D1Q222-euler-sod`) utilise la même donnée initiale et les mêmes paramètres, avec des bords à gradient nul.

```{figure} ./figures/D1Q222.png
:width: 100%
:align: center
:alt: Deux courbes en fonction de x sur [-1, 1]. À gauche, le niveau de chaque cellule, de 3 à l'extrémité gauche jusqu'à 9 dans la détente et au choc près de x = 0.7. À droite, les profils de densité, de quantité de mouvement et d'énergie du problème de Sod, avec une détente entre x = -0.5 et 0, une discontinuité de contact près de x = 0.35 et un choc près de x = 0.7.

Schéma D1Q222 pour le problème de Sod (figure 9 de l'article) : niveaux du maillage adaptatif (à gauche) et moments conservés $\rho$, $\rho u$ et $E$ (à droite).
```

## Schéma vectoriel D2Q4444 pour les problèmes de Riemann de Lax-Liu

Le système d'Euler bidimensionnel s'écrit

```{math}
:label: lbm-euler-2d

\begin{cases}
\partial_t \rho + \partial_x (\rho u) + \partial_y (\rho v) = 0, \\
\partial_t (\rho u) + \partial_x (\rho u^2 + p) + \partial_y (\rho u v) = 0, \\
\partial_t (\rho v) + \partial_x (\rho u v) + \partial_y (\rho v^2 + p) = 0, \\
\partial_t E + \partial_x (E u + p u) + \partial_y (E v + p v) = 0,
\end{cases}
```

avec la loi de pression $E = \rho (u^2 + v^2)/2 + p/(\gamma - 1)$ et $\gamma = 1.4$.
Le domaine est $\Omega = [0, 1]^2$, avec des conditions aux limites de recopie (gradient nul) pour toutes les variables.
La donnée initiale est constante dans chaque quadrant :

$$
(\rho, u, v, p)(t=0, x, y) =
\begin{cases}
(\rho_{\text{UR}}, u_{\text{UR}}, v_{\text{UR}}, p_{\text{UR}}), & x > 1/2, \quad y > 1/2, \\
(\rho_{\text{UL}}, u_{\text{UL}}, v_{\text{UL}}, p_{\text{UL}}), & x < 1/2, \quad y > 1/2, \\
(\rho_{\text{LL}}, u_{\text{LL}}, v_{\text{LL}}, p_{\text{LL}}), & x < 1/2, \quad y < 1/2, \\
(\rho_{\text{LR}}, u_{\text{LR}}, v_{\text{LR}}, p_{\text{LR}}), & x > 1/2, \quad y < 1/2.
\end{cases}
$$

L'article traite les configurations 3 et 12 de {ref}`Lax et Liu <ref-lax-liu>` :

| Configuration | Quadrant | $\rho$ | $u$ | $v$ | $p$ | Temps final $T$ |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | UR | 1.5 | 0 | 0 | 1.5 | 0.3 |
| 3 | UL | 0.5323 | 1.206 | 0 | 0.3 | 0.3 |
| 3 | LL | 0.138 | 1.206 | 1.206 | 0.029 | 0.3 |
| 3 | LR | 0.5323 | 0 | 1.206 | 0.3 | 0.3 |
| 12 | UR | 0.5313 | 0 | 0 | 0.4 | 0.25 |
| 12 | UL | 1 | 0.7276 | 0 | 1 | 0.25 |
| 12 | LL | 0.8 | 0 | 0 | 1 | 0.25 |
| 12 | LR | 1 | 0 | 0.7276 | 1 | 0.25 |

```{diagram}
:figure: lax_liu_configurations

Les états initiaux des configurations 3 et 12 dans $\Omega = [0, 1]^2$. Chaque quadrant porte le nom utilisé dans le tableau, et la flèche rouge d'un quadrant représente sa vitesse $(u, v)$.
```

Le schéma juxtapose quatre schémas D2Q4, un pour chacune des quantités $\rho$, $\rho u$, $\rho v$ et $E$, couplés par leurs équilibres, avec $\lambda = 5$.

Le programme `new_D2Q4444_euler_lax_liu.cpp` (cible `lbm-new-D2Q4444-euler-lax-liu`) traite les configurations 3, 11, 12 et 17 (option `--riemann`, 12 par défaut), avec les temps finals ci-dessus et des bords à gradient nul.

```{figure} ./figures/D2Q4444.png
:width: 100%
:align: center
:alt: Quatre panneaux carrés sur deux lignes. Sur chaque ligne, le panneau de gauche montre en couleur les niveaux du maillage, avec les isolignes de densité en blanc et les flèches de vitesse en noir, les cellules les plus fines suivant les chocs et le tourbillon près du centre du domaine ; le panneau de droite montre l'erreur relative du schéma adaptatif, maximale près du centre.

Configuration 3 à $T = 0.3$ (figure 7 de l'article), avec le seuil $\epsilon = 0.005$ (en haut) et $\epsilon = 0.001$ (en bas). À gauche : niveaux du maillage, isolignes de densité (en blanc) et vitesse (en noir). À droite : erreur relative locale du schéma adaptatif par rapport au schéma sur le maillage uniforme le plus fin.
```

## Schéma D2Q9 pour les équations de Navier-Stokes incompressibles : allée de von Kármán

Soit $\Theta \subset \Omega$ un obstacle, où $\Omega$ est le domaine de calcul.
Le système cible est

$$
\begin{cases}
\nabla \cdot \mathbf{u} = 0, & t \geq 0, \quad \mathbf{x} \in \Omega \setminus \Theta, \\
\rho_0 \left( \partial_t \mathbf{u} + \mathbf{u} \cdot \nabla \mathbf{u} \right) = -\nabla p + \nabla \cdot \left( 2 \mu \dfrac{\nabla \mathbf{u} + \nabla \mathbf{u}^T}{2} \right), & t \geq 0, \quad \mathbf{x} \in \Omega \setminus \Theta, \\
\mathbf{u} = 0, & t \geq 0, \quad \mathbf{x} \in \partial \Theta, \\
\mathbf{u}(t=0, \mathbf{x}) = (u_0, 0), & \mathbf{x} \in \Omega \setminus \Theta.
\end{cases}
$$

Le schéma D2Q9 de Lallemand et Luo est consistant avec ce système pour de faibles vitesses, dans un régime quasi incompressible.
Il conserve $\rho$, qui reste proche de $\rho_0$, ainsi que $\rho \mathbf{u}$.
Le domaine est $\Omega = [0, 2] \times [0, 1]$ et l'obstacle est un disque.
Le maillage ignore l'obstacle : à la fin de chaque pas de temps, les distributions d'une cellule sont mélangées avec l'équilibre au repos, en proportion de la fraction de la cellule située dans le disque.
Un écoulement uniforme de vitesse $(u_0, 0)$ entre par les bords gauche, haut et bas, et le bord droit est une sortie.
Une vitesse transverse $0.01\,u_0$ est ajoutée à la donnée initiale pour déclencher plus tôt le lâcher de tourbillons.
L'article, ainsi que la figure ci-dessous, utilisent un disque de rayon $1/32$ centré en $(5/16, 1/2)$, un nombre de Reynolds de 1200 rapporté au diamètre, et $\lambda = 1$.

Le programme `new_D2Q9_von_karman.cpp` (cible `lbm-new-D2Q9-von-karman`) utilise un disque de rayon $1/16$ centré en $(1/2, 1/2)$, $u_0 = 0.1$ et un nombre de Reynolds de 100 rapporté au diamètre (options `--radius`, `--u0` et `--Re`).
Il affiche également les coefficients de traînée et de portance.

```{figure} ./figures/D2Q9.png
:width: 100%
:align: center
:alt: Trois instantanés du canal, de haut en bas à des temps croissants. Les couleurs montrent les niveaux du maillage et les lignes blanches les isolignes du module de la vitesse. Les cellules les plus fines entourent le disque près de l'extrémité gauche et suivent les tourbillons lâchés derrière lui, qui forment une allée sur toute la longueur du canal dans le dernier instantané.

Instantanés de la solution adaptative au nombre de Reynolds 1200, à $t = 7.19$, $13.48$ et $78.39$ : niveaux du maillage (couleurs) et isolignes du module de la vitesse (en blanc).
```

## Schéma vectoriel D2Q4444 pour le problème d'implosion

```{admonition} TODO
:class: warning

TODO : ce cas ne figure dans aucun des deux articles cités sur cette page. Mainteneurs : quel article (avec son DOI) ou quel rapport le présente ?
```

Le système est le système d'Euler {eq}`lbm-euler-2d` sur $\Omega = [0, 1]^2$, avec $\gamma = 1.4$.
La donnée initiale est un gaz au repos, avec une densité et une pression faibles dans le coin $x + y \leq 1/2$ :

$$
(\rho, u, v, p)(t=0, x, y) =
\begin{cases}
(1/8, 0, 0, 7/50), & x + y \leq 1/2, \\
(1, 0, 0, 1), & x + y > 1/2.
\end{cases}
$$

Tous les bords sont des parois réfléchissantes.
Sur chaque paroi, la quantité de mouvement normale à la paroi reçoit une condition d'anti-bounce-back et les autres variables une condition de bounce-back :

| Variable | Parois gauche et droite | Parois haute et basse |
| --- | --- | --- |
| $\rho$ | bounce-back | bounce-back |
| $\rho u$ | anti-bounce-back | bounce-back |
| $\rho v$ | bounce-back | anti-bounce-back |
| $E$ | bounce-back | bounce-back |

```{diagram}
:figure: implosion_box

La boîte d'implosion $\Omega = [0, 1]^2$. Le gaz part du repos, avec l'état bas dans le triangle grisé du coin $x + y \leq 1/2$. Le texte à côté de chaque paroi hachurée indique les variables qui reçoivent les conditions d'anti-bounce-back et de bounce-back sur cette paroi.
```

Le programme `new_D2Q4444_euler_implosion.cpp` (cible `lbm-new-D2Q4444-euler-implosion`) traite ce cas avec $\lambda = 10$ et $T = 1.5$.
Il affiche la dérive de la masse totale, que la boîte fermée conserve.

## Schéma vectoriel D2Q5444 pour l'instabilité de Rayleigh-Taylor

```{admonition} TODO
:class: warning

TODO : ce cas ne figure dans aucun des deux articles cités sur cette page. Mainteneurs : quel article (avec son DOI) ou quel rapport le présente, ainsi que sa figure ?
```

Le système est le système d'Euler avec une gravité dirigée vers le bas, d'intensité $g > 0$ :

$$
\begin{cases}
\partial_t \rho + \partial_x (\rho u) + \partial_y (\rho v) = 0, \\
\partial_t (\rho u) + \partial_x (\rho u^2 + p) + \partial_y (\rho u v) = 0, \\
\partial_t (\rho v) + \partial_x (\rho u v) + \partial_y (\rho v^2 + p) = -\rho g, \\
\partial_t E + \partial_x (E u + p u) + \partial_y (E v + p v) = -\rho v g,
\end{cases}
$$

avec la loi de pression $E = \rho (u^2 + v^2)/2 + p/(\gamma - 1)$, $\gamma = 1.4$ et $g = 2$.
Le domaine est $\Omega = [0, 1]^2$.
Un fluide lourd de densité 2 repose sur un fluide léger de densité 1, tous deux au repos.
L'interface est $y = 1/2 + \cos(4 \pi x)/100$, et la pression est en équilibre hydrostatique, avec $p = 1$ sur la paroi haute.

Le schéma juxtapose un schéma D2Q5 pour $\rho$ et trois schémas D2Q4 pour $\rho u$, $\rho v$ et $E$, avec $\lambda = 5$.
La gravité est un terme source ajouté après la collision.

Tous les bords sont des parois réfléchissantes, avec les conditions du [problème d'implosion](#vectorial-d2q4444-scheme-for-the-implosion-problem).

Le programme `new_D2Q5444_euler_rayleigh_taylor.cpp` (cible `lbm-new-D2Q5444-euler-rayleigh-taylor`) traite ce cas avec $T = 2$ et les termes sources du système ci-dessus.

La figure ci-dessous est antérieure à ce programme : elle provient de l'ancien programme de ce cas (voir la note en haut de la page).
Ce programme utilisait $T = 2.7$ et un terme source d'énergie $-v g$ au lieu de $-\rho v g$.
Sur chaque paroi, il recopiait les distributions sortantes du schéma D2Q5 de la densité au lieu d'appliquer le bounce-back.

```{figure} ./figures/D2Q5444_Rayleigh_Taylor_cropped.png
:width: 100%
:align: center
:alt: Deux panneaux carrés. À gauche, les niveaux du maillage, de 4 à 9, en couleur avec les flèches de vitesse en noir ; les cellules les plus fines suivent deux panaches en forme de champignon. À droite, la densité, de 0.84 à 2.5 : le fluide lourd du haut s'enfonce en deux panaches dans le fluide léger, dont les parties ascendantes s'enroulent à leurs extrémités.

Instabilité de Rayleigh-Taylor : niveaux du maillage et vitesse (à gauche), densité (à droite).
```

## Références

(ref-lbm-mr-1d)=

T. Bellotti, L. Gouarin, B. Graille et M. Massot (2022a).
Multiresolution-based mesh adaptation and error control for lattice Boltzmann methods with applications to hyperbolic conservation laws.
*SIAM Journal on Scientific Computing*, 44(4):A2599-A2627, 2022.
[doi:10.1137/21m140256x](https://doi.org/10.1137/21m140256x)

(ref-lbm-mr-2d)=

T. Bellotti, L. Gouarin, B. Graille et M. Massot (2022b).
Multidimensional fully adaptive lattice Boltzmann methods with error control based on multiresolution analysis.
*Journal of Computational Physics*, 471:111670, 2022.
[doi:10.1016/j.jcp.2022.111670](https://doi.org/10.1016/j.jcp.2022.111670)

(ref-lax-liu)=

P. D. Lax et X.-D. Liu.
Solution of two-dimensional Riemann problems of gas dynamics by positive schemes.
*SIAM Journal on Scientific Computing*, 19(2):319-340, 1998.
[doi:10.1137/s1064827595291819](https://doi.org/10.1137/s1064827595291819)
