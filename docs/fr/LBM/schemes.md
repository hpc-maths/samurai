# Écrire un schéma de Boltzmann sur réseau

Dans ce tutoriel, nous lisons et exécutons un programme de Boltzmann sur réseau écrit avec le formalisme `schemes/lbm` de {{ project }}.
Le programme, `demos/LBM/new_D2Q4_advection.cpp`, résout une équation d'advection 2D avec un schéma D2Q4 sur un maillage multirésolution.
Nous voyons au passage comment un schéma se décrit : un ensemble de vitesses, une matrice des moments, un équilibre et des paramètres de relaxation.
Nous exécutons ensuite le programme, examinons sa sortie et voyons comment ajouter les conditions aux limites de Boltzmann sur réseau à un cas non périodique.

## Avant de commencer

Il vous faut :

- une copie du dépôt {{ project }} et un répertoire de compilation configuré avec les démos (voir le {doc}`guide pratique d'installation <../howto/installation>`) ;
- Python avec `h5py` et `matplotlib` si vous voulez tracer le résultat (voir le {doc}`guide pratique de visualisation <../howto/plot>`).

Nous supposons que vous connaissez la méthode de Boltzmann sur réseau dans sa forme à temps de relaxation multiples.
La méthode sur maillages adaptés vient de {ref}`Bellotti et al. (2022a) <ref-lbm-mr-1d>` en 1D et de {ref}`Bellotti et al. (2022b) <ref-lbm-mr-2d>` en 2D et 3D.
Le {doc}`guide pratique d'adaptation <../howto/adapt>` explique les appels de multirésolution que fait le programme.

Tous les noms utilisés ci-dessous sont déclarés par `#include <samurai/schemes/lbm.hpp>`.

## Le schéma en équations

Un schéma de Boltzmann sur réseau à $q$ vitesses porte $q$ fonctions de distribution $f_0, \dots, f_{q-1}$ dans chaque cellule.
Chaque $f_\alpha$ est associée à une vitesse du réseau $c_\alpha \in \mathbb{Z}^d$, où $d$ est la dimension.
En un pas de temps $\Delta t$, $f_\alpha$ se déplace de $c_\alpha \Delta x$, où $\Delta x$ est la taille d'une cellule au niveau le plus fin $L$ du maillage.
Le rapport $\lambda = \Delta x / \Delta t$ est la vitesse du réseau : la vitesse physique associée à $f_\alpha$ est $\lambda c_\alpha$.

La collision agit sur les moments $m = (m_0, \dots, m_{q-1})$, obtenus à partir des distributions par une matrice inversible $M$ :

```{math}
:label: lbm-moments

m = M f,
\qquad
f = M^{-1} m.
```

La collision fait relaxer chaque moment vers sa valeur d'équilibre $m_k^{\mathrm{eq}}$, qui est une fonction des moments :

```{math}
:label: lbm-relaxation

m_k^\star = m_k + s_k \bigl( m_k^{\mathrm{eq}}(m) - m_k \bigr),
\qquad k = 0, \dots, q-1.
```

Le paramètre de relaxation $s_k$ d'un moment conservé vaut 0 : la collision laisse ce moment inchangé.
Les autres paramètres de relaxation sont en général dans $(0, 2]$.
Avec $s_k = 1$, la collision ramène $m_k$ à sa valeur d'équilibre.
Les distributions après collision sont $f^\star = M^{-1} m^\star$.

Sur un maillage uniforme au niveau $L$, le transport déplace chaque distribution après collision d'une vitesse du réseau :

```{math}
:label: lbm-stream

f_\alpha(t + \Delta t, x) = f_\alpha^\star(t, x - c_\alpha \Delta x).
```

{{ project }} effectue un pas de temps sous la forme d'un transport suivi d'une collision, tous deux appliqués à chaque cellule du maillage adapté.
La collision {eq}`lbm-relaxation` est locale : chaque cellule fait relaxer ses propres moments, quel que soit son niveau.
Le transport sur une cellule plus grossière est décrit dans [](#stream-on-the-adapted-mesh).

## Le schéma D2Q4 pour l'advection

Le programme approche la solution $u(t, x, y)$ de

$$
\partial_t u + a_x \partial_x u + a_y \partial_y u = 0,
\qquad (x, y) \in [-1, 1]^2,
$$

avec des bords périodiques, $a_x = a_y = 1/2$ et la condition initiale $u(0, x, y) = \sin(\pi x) \sin(\pi y)$.
La solution exacte est la condition initiale translatée de $(a_x t, a_y t)$, ce qui permet au programme de mesurer son erreur.

### Ensemble de vitesses

Le schéma D2Q4 a $q = 4$ vitesses, qui pointent vers les quatre voisins d'une cellule :

$$
c_0 = (1, 0), \quad c_1 = (0, 1), \quad c_2 = (-1, 0), \quad c_3 = (0, -1).
$$

```{diagram}
:figure: d2q4_velocities

Les quatre vitesses du schéma D2Q4, numérotées comme dans le code.
```

### Moments

Les quatre moments sont la densité $u$, deux moments d'ordre un et un moment d'ordre deux :

$$
m_0 = \sum_{\alpha} f_\alpha,
\qquad
m_1 = \lambda \sum_{\alpha} c_{\alpha, x} f_\alpha,
\qquad
m_2 = \lambda \sum_{\alpha} c_{\alpha, y} f_\alpha,
\qquad
m_3 = \lambda^2 \sum_{\alpha} \bigl( c_{\alpha, x}^2 - c_{\alpha, y}^2 \bigr) f_\alpha.
$$

Chaque ligne de $M$ donne les coefficients d'un moment :

$$
M =
\begin{pmatrix}
1 & 1 & 1 & 1 \\
\lambda & 0 & -\lambda & 0 \\
0 & \lambda & 0 & -\lambda \\
\lambda^2 & -\lambda^2 & \lambda^2 & -\lambda^2
\end{pmatrix},
\qquad
M^{-1} =
\begin{pmatrix}
1/4 & 1/(2\lambda) & 0 & 1/(4\lambda^2) \\
1/4 & 0 & 1/(2\lambda) & -1/(4\lambda^2) \\
1/4 & -1/(2\lambda) & 0 & 1/(4\lambda^2) \\
1/4 & 0 & -1/(2\lambda) & -1/(4\lambda^2)
\end{pmatrix}.
$$

### Équilibre et relaxation

Le moment conservé est $m_0 = u$.
Les moments d'ordre un relaxent vers les flux de l'équation d'advection, et le moment d'ordre deux vers zéro :

$$
m_1^{\mathrm{eq}} = a_x u,
\qquad
m_2^{\mathrm{eq}} = a_y u,
\qquad
m_3^{\mathrm{eq}} = 0.
$$

Les paramètres de relaxation sont $s = (0, s_1, s_1, s_2)$, avec $s_1 = 1.5$ et $s_2 = 1$ dans le programme.
Avec $s_1 < 2$, le schéma porte une diffusion numérique d'ordre $\Delta t$ ; il est donc d'ordre un, ce que mesure l'exécution ci-dessous.
La vitesse du réseau $\lambda = 1$ est supérieure aux vitesses d'advection, comme l'exige le schéma.

## Le schéma dans le code

Le programme stocke les distributions et les moments dans deux champs du même maillage.

### Maillage et champs

Le maillage est un maillage multirésolution périodique sur $[-1, 1]^2$.
Sans `--adapt`, ses niveaux minimal et maximal valent tous deux `max_level` : il est donc uniforme.
`max_stencil_size(4)` fixe le rayon du stencil maximal à 2 :

```{literalinclude} ../../../demos/LBM/new_D2Q4_advection.cpp
  :language: c++
  :start-at: const Box box(
  :end-at: auto mesh
  :dedent:
```

Les champs `f` (distributions) et `m` (moments) ont une composante par vitesse.
Le programme initialise le moment conservé $m_0$ avec la condition initiale et laisse les autres moments à zéro :

```{literalinclude} ../../../demos/LBM/new_D2Q4_advection.cpp
  :language: c++
  :start-at: auto m = samurai::make_vector_field
  :end-before: // D2Q4 scheme
  :dedent:
```

### Schéma de vitesses

Les matrices sont des objets `std::array`, stockés ligne par ligne.
Voici $M$ ; $M^{-1}$, nommée `invM`, s'écrit de la même façon :

```{literalinclude} ../../../demos/LBM/new_D2Q4_advection.cpp
  :language: c++
  :start-at: const double l  = lambda;
  :end-before: std::array<std::array<double, 4>, 4> invM{
  :dedent:
```

L'équilibre est une fonction à deux paramètres.
Le premier, `meq`, reçoit les $q$ moments d'équilibre du schéma de vitesses.
Le second, `mm`, contient les moments courants de la cellule.
La fonction doit remplir toutes les entrées de `meq`, mais le schéma ignore celles des moments conservés.
Le programme construit ensuite le schéma et initialise les distributions :

```{literalinclude} ../../../demos/LBM/new_D2Q4_advection.cpp
  :language: c++
  :start-at: auto eq = [ax, ay]
  :end-at: scheme.init_equilibrium(f, m);
  :dedent:
```

`samurai::velocity_scheme<dim, q>` prend, dans cet ordre, les $q$ vitesses $c_\alpha$, les matrices $M$ et $M^{-1}$, les paramètres de relaxation $s_k$ et l'équilibre.
Elle renvoie un `samurai::VelocityScheme<dim, q>`.

`samurai::make_lbm_scheme<field_t>` prend un nom, la vitesse du réseau $\lambda$ et un ou plusieurs schémas de vitesses, et renvoie un `samurai::LBMScheme`.
La somme des $q$ de ses schémas de vitesses doit être égale au nombre de composantes de `field_t` ; le compilateur le vérifie.
Le nom sert d'étiquette aux chronomètres affichés avec `--timers`.

`scheme.init_equilibrium(f, m)` met les distributions à l'équilibre : dans chaque cellule, elle garde les moments conservés de `m`, remplace les autres par leurs valeurs d'équilibre et applique $M^{-1}$.

### Boucle en temps

Le pas de temps découle de la taille de la cellule la plus fine, $\Delta t = \Delta x / \lambda$.
L'adaptation est pilotée par les distributions `f`, qui contiennent tout l'état du schéma :

```{literalinclude} ../../../demos/LBM/new_D2Q4_advection.cpp
  :language: c++
  :start-at: const double dx_fine
  :end-before: auto mass = [&]()
  :dedent:
```

Chaque itération adapte le maillage, puis appelle une fois le schéma :

```{literalinclude} ../../../demos/LBM/new_D2Q4_advection.cpp
  :language: c++
  :start-at: for (std::size_t n = 0; n < nt; ++n)
  :end-before: std::cout << "case
  :dedent:
```

L'adaptation transfère `f` sur le nouveau maillage, mais pas `m` : `m.resize()` se contente de redimensionner `m` au nouveau maillage.
Cela suffit, car le schéma réécrit `m` dans chaque cellule.

`scheme(f, m)` effectue un pas de temps :

1. il remplit les cellules fantômes de `f`, ce qui applique les conditions aux limites attachées à `f` ;
2. il effectue le transport de `f` ;
3. il effectue la collision dans chaque cellule : $m = M f$, relaxation {eq}`lbm-relaxation`, $f = M^{-1} m^\star$.

```{diagram}
:figure: lbm_time_step

Un appel de `scheme(f, m)`. Un terme source, quand le schéma en a un, modifie $m^\star$ entre la relaxation et $f = M^{-1} m^\star$.
```

Après l'appel, `m` contient les moments après relaxation.
Ses composantes conservées sont donc les moments des distributions transportées.
Un troisième argument, le pas de temps, ne sert qu'à un terme source (voir [](#several-velocity-schemes-and-source-terms)).

(stream-on-the-adapted-mesh)=

## Transport sur le maillage adapté

Au niveau le plus fin $L$, le transport est la translation {eq}`lbm-stream` : chaque valeur se déplace d'un nombre entier de cellules.
Sur une cellule plus grossière, $c_\alpha \Delta x$ n'est qu'une fraction de la taille de la cellule.
Pendant un pas de temps, une partie du contenu de la cellule en sort et une partie du contenu de ses voisines amont y entre.
{{ project }} mesure ces portions au niveau $L$, avec le transport reconstruit de {ref}`Bellotti et al. (2022a) <ref-lbm-mr-1d>`.
Soit une cellule $C$ de niveau $\ell < L$ ; elle recouvre $2^{d j}$ cellules de niveau $L$, avec $j = L - \ell$.

1. Il prédit la distribution après collision $f^\star_\alpha$ du niveau $\ell$ jusqu'au niveau $L$, sur les cellules de niveau $L$ contenues dans $C$ et sur celles depuis lesquelles le transport atteint $C$. On note $\hat{f}^\star_\alpha$ ces valeurs prédites.
2. Il les transporte au niveau $L$ : chaque valeur prédite se déplace de $c_\alpha$, comme sur un maillage uniforme au niveau $L$.
3. Il fait la moyenne : la nouvelle valeur de $C$ est la moyenne des valeurs qui arrivent dans ses cellules de niveau $L$ :

```{math}
:label: lbm-stream-mr

f_\alpha(t + \Delta t, C)
= \frac{1}{2^{d j}} \sum_{k \subset C} \hat{f}_\alpha^\star(t, k - c_\alpha),
```

où la somme porte sur les cellules $k$ de niveau $L$ contenues dans $C$.
La {ref}`plate-lbm-stream` suit ces trois étapes pour $f_0$ et $j = 1$, où $C$ recouvre $2 \times 2$ cellules fines.

```{plate} Le transport d'une cellule grossière
:figure: stream_coarse_cell
:label: plate-lbm-stream

**Fig. 1.** *valeurs grossières* : $W$, $C$ et $E$ sont des cellules de niveau $L - 1$, chacune avec une valeur de $f^\star_0$.

**Fig. 2.** *prédiction* : la prédiction donne quatre valeurs $\hat{f}^\star_0$ à chaque cellule, une par cellule fine de niveau $L$.
Hachurées en rouge, les cellules fines dont la valeur entre dans $C$ lors du transport ; grisées, celles dont la valeur reste dans $C$ ; rayées, celles dont la valeur sort de $C$.

**Fig. 3.** *transport* : chaque valeur se déplace d'une cellule fine vers l'est, de $c_0 = (1, 0)$.

**Fig. 4.** *moyenne* : la nouvelle valeur de $C$ est la moyenne des quatre valeurs de ses cellules fines.
Seules les colonnes hachurée et rayée la modifient :

$$
f_0(t + \Delta t, C) = f^\star_0(t, C) + \tfrac{1}{4} (h - r),
$$

où $h$ est la somme des deux valeurs hachurées et $r$ la somme des deux valeurs rayées.

*Les figures montrent une seule rangée de cellules. Les rangées du dessus et du dessous interviennent dans la prédiction de chaque valeur fine, mais leurs contributions s'annulent dans la moyenne de la Fig. 4.*
```

La prédiction conserve la moyenne : la moyenne de $\hat{f}^\star_\alpha$ sur les cellules fines de $C$ vaut $f^\star_\alpha(t, C)$.
Les valeurs qui passent d'une cellule fine de $C$ à une autre, grisées dans la planche, ne modifient pas cette moyenne.
L'équation {eq}`lbm-stream-mr` est donc un bilan entre ce qui entre dans $C$ et ce qui en sort :

```{math}
:label: lbm-stream-balance

f_\alpha(t + \Delta t, C)
= f^\star_\alpha(t, C)
+ \frac{1}{2^{d j}} \Bigl(
  \sum_{k \in I_\alpha} \hat{f}_\alpha^\star(t, k)
  - \sum_{k \in O_\alpha} \hat{f}_\alpha^\star(t, k)
\Bigr),
```

où $O_\alpha$ regroupe les cellules fines de $C$ dont la valeur sort de $C$ ($k \subset C$, $k + c_\alpha \not\subset C$), et $I_\alpha$ les cellules fines extérieures à $C$ dont la valeur y entre ($k \not\subset C$, $k + c_\alpha \subset C$).
Pour $f_0$ dans la {ref}`plate-lbm-stream`, $O_0$ est la colonne est de $C$, rayée, et $I_0$ la colonne est de $W$, hachurée en rouge.
Seules ces deux portions modifient la valeur de $C$.
Toutes deux longent les bords de $C$ que $c_\alpha$ traverse.

Le code ne boucle pas sur les cellules fines.
La prédiction est linéaire : le membre de droite de {eq}`lbm-stream-mr` est donc une combinaison linéaire fixe des valeurs de $f_\alpha$ autour de $C$ au niveau $\ell$.
Ses coefficients ne dépendent que de $j$ et de $c_\alpha$.
Le schéma les calcule une fois par niveau et par vitesse, et les applique à chaque cellule du niveau.
Pour $c_0 = (1, 0)$, les cellules qu'ils pondèrent sont sur la rangée de $C$. Le diagramme repère chacune par son décalage par rapport à $C$, qui est hachurée :

```{diagram}
:figure: stream_stencil

Les poids du transport de $f_0$ pour une cellule située $j = 1$ et $j = 2$ niveaux au-dessus du niveau le plus fin.
```

Avec $j = 1$, la nouvelle valeur de $C$ est $\frac{9}{16} (f^\star_W + f^\star_C) - \frac{1}{16} (f^\star_{WW} + f^\star_E)$, où $WW$ est la voisine ouest de $W$ : la moitié de $W$ et la moitié de $C$, comme dans la {ref}`plate-lbm-stream`, corrigées par la prédiction.
La somme des poids vaut 1 : le transport conserve donc un champ constant.
La même formule couvre les vitesses alignées sur les axes, les vitesses diagonales et les vitesses plus longues qu'une cellule.
Pour $j = 0$, elle se réduit à la translation {eq}`lbm-stream`.
Pour $c_\alpha = 0$, elle laisse la valeur de la cellule inchangée.

## Compiler et exécuter le programme

Depuis la racine du dépôt, configurez avec les démos, compilez la cible `lbm-new-D2Q4-advection` et exécutez-la :

```bash
cmake -S . -B build -DBUILD_DEMOS=ON
cmake --build build --target lbm-new-D2Q4-advection
./build/demos/LBM/lbm-new-D2Q4-advection
```

Le programme va jusqu'à $t = 0.4$ sur un maillage uniforme au niveau 7 et affiche :

```text
case = D2Q4 advection, uniform, max_level = 7, cells = 17424, dt = 0.015625, nt = 26, Tf_eff = 0.40625
mass drift = 5.44716e-18, u in [-0.993946, 0.993946]
relative L2 error = 0.00771854
```

Le programme arrondit le nombre de pas de temps : il s'arrête donc à `Tf_eff`, le multiple de `dt` le plus proche du temps final.
Le `mass drift` est la variation de $\int u$ au cours du calcul, au niveau de l'erreur d'arrondi : la collision conserve $m_0$ et le transport sur un maillage périodique le déplace sans perte.
Le `relative L2 error` compare $u$ à la solution exacte.
`cells` est le nombre de cellules que stocke le maillage, cellules fantômes comprises : les cellules réelles sont les $128^2 = 16384$ cellules de niveau 7.
Les derniers chiffres de la sortie peuvent différer sur une autre machine ou avec un autre compilateur.

Pour vérifier l'ordre du schéma, exécutez-le sur plusieurs niveaux avec le même temps final, par exemple `--level 6 --Tf 0.5`.
Avec `--Tf 0.5`, l'erreur L2 relative vaut 0.0410857 au niveau 5, 0.0194091 au niveau 6, 0.00940152 au niveau 7 et 0.00462286 au niveau 8.
Elle est divisée par deux quand le niveau augmente de un : le schéma est d'ordre un.

### Sur un maillage adapté

Ajoutez `--adapt` pour adapter le maillage entre les niveaux `--min-lvl` (2 par défaut) et `--level`, avec le seuil `--eps` ($10^{-4}$ par défaut).
Avec les valeurs par défaut, le sinus est assez régulier pour que l'adaptation déraffine tout le maillage au niveau 6, ce qui montre peu de choses.
Un seuil plus grand et un niveau maximal plus fin donnent un maillage à deux niveaux :

```bash
./build/demos/LBM/lbm-new-D2Q4-advection \
    --adapt --level 8 --min-lvl 3 --eps 1e-2
```

```text
case = D2Q4 advection, adaptive, max_level = 8, min_level = 3, cells = 5288, dt = 0.0078125, nt = 51, Tf_eff = 0.398438
mass drift = 3.69984e-18, u in [-0.990061, 0.990061]
relative L2 error = 0.0063968
```

Le pas de temps est fixé par le niveau 8 : le calcul fait donc 51 pas.
À la fin, le maillage compte 1756 cellules réelles : 780 au niveau 5 et 976 au niveau 6.
Le maillage uniforme au niveau 8 compte $256^2 = 65536$ cellules ; avec le même temps final, son erreur L2 relative vaut 0.00370543 (exécution avec `--level 8`).
Le maillage adapté utilise 37 fois moins de cellules, pour une erreur 1,7 fois plus grande.

Le programme écrit les moments dans `new_D2Q4_advection.h5` et `new_D2Q4_advection.xdmf`, dans le répertoire donné par `--path` (par défaut le répertoire courant) ; `--filename` change le nom du fichier.
Les cellules de niveau 6 se regroupent là où le gradient de $u$ est le plus grand, à mi-chemin entre des extrema voisins :

```{figure} ./figures/D2Q4_advection.png
:width: 100%
:align: center
:alt: Deux tracés carrés du domaine [-1, 1] au carré. À gauche, les niveaux des cellules : un fond de cellules de niveau 5 avec huit amas de cellules de niveau 6, chacun à mi-chemin entre deux bosses voisines de la solution, plus quelques cellules de niveau 6 isolées. À droite, la solution : deux bosses rouges et deux bosses bleues en damier, centrées près de (-0.3, -0.3), (0.7, 0.7), (-0.3, 0.7) et (0.7, -0.3).

Exécution avec `--adapt --level 8 --min-lvl 3 --eps 1e-2`, à $t = 0.398438$ : niveaux des cellules (à gauche) et $u = m_0$ (à droite).
```

## Conditions aux limites

Le programme d'advection D2Q4 utilise un maillage périodique : il n'attache donc aucune condition aux limites.
Sur un maillage non périodique, attachez les conditions au champ des distributions `f` avec `samurai::make_bc`, avant d'appeler `init_equilibrium` et d'adapter le maillage.
Le schéma les applique quand il remplit les cellules fantômes de `f`, avant que le transport ne lise ces cellules fantômes.
La {doc}`référence des conditions aux limites <../reference/bc>` décrit comment les conditions s'attachent à un champ et sur quel bord elles agissent.

### Parois : bounce-back et anti-bounce-back

`samurai::BounceBack` et `samurai::AntiBounceBack` écrivent dans la cellule fantôme une réflexion de la cellule intérieure voisine.
Soit $\bar\alpha$ l'indice de la vitesse opposée, $c_{\bar\alpha} = -c_\alpha$.
La cellule fantôme reçoit

$$
f_\alpha^{\mathrm{ghost}} = \sigma f^{\mathrm{inner}}_{\bar\alpha} + r_\alpha,
\qquad
r_\alpha = f^{\mathrm{eq}}_\alpha(m_w) - \sigma f^{\mathrm{eq}}_{\bar\alpha}(m_w),
$$

avec $\sigma = 1$ pour le bounce-back et $\sigma = -1$ pour l'anti-bounce-back.
Après le transport, la distribution qui entre dans la cellule intérieure depuis la cellule fantôme est la réflexion de celle qui en est sortie.
Le bounce-back impose les moments impairs, comme la quantité de mouvement, et donne une paroi.
L'anti-bounce-back impose les moments pairs, comme la densité ou la hauteur d'eau, et donne une condition de Dirichlet sur ceux-ci.
Le terme $r_\alpha$ porte la valeur imposée à travers une distribution d'équilibre $f^{\mathrm{eq}}(m_w)$ ; il est nul quand vous ne passez pas d'équilibre.
Pour une vitesse $c_\alpha$ sans opposée dans l'ensemble, comme la vitesse nulle, $\bar\alpha = \alpha$.

À la paroi gauche de la rupture de barrage ci-dessous, avec les vitesses D1Q3 $c_0 = 0$, $c_1 = 1$ et $c_2 = -1$, la cellule fantôme transforme la $f_2$ qui sort de la cellule intérieure en la $f_1$ qui y revient.
Cette paroi est un bounce-back sans équilibre : $\sigma = 1$, $r_1 = 0$ et la cellule fantôme reçoit $f_1 = f_2^\star$ :

```{diagram}
:figure: bounce_back

Le bounce-back de $f_2$ sur une paroi, sur un pas de temps.
La paroi est la face entre la cellule fantôme (en pointillés) et la cellule intérieure ; la réflexion est en rouge.
```

La rupture de barrage en eaux peu profondes `demos/LBM/new_D1Q3_shallow_waters_dam.cpp` (cible `lbm-new-D1Q3-shallow-waters-dam`) utilise les deux.
Elle redonne la liste des vitesses du réseau, pour les conditions aux limites :

```{literalinclude} ../../../demos/LBM/new_D1Q3_shallow_waters_dam.cpp
  :language: c++
  :start-at: const std::array<std::array<int, dim>, 3> velocities{
  :end-at: "};"
  :dedent:
```

Avec `--bc antibounceback`, le côté gauche est une paroi et le côté droit un réservoir à la hauteur $h_R$ (option `--hR`) :

```{literalinclude} ../../../demos/LBM/new_D1Q3_shallow_waters_dam.cpp
  :language: c++
  :start-at: auto reservoir = [&scheme]
  :end-at: ->on(right);
  :dedent:
```

Sans cette option, `samurai::make_bc<samurai::BounceBack>(f, velocities)` met une paroi des deux côtés.

L'argument `velocities` est la liste passée à `samurai::velocity_scheme` ; la condition s'en sert pour trouver les vitesses opposées.
Le troisième argument de `make_bc` est $f^{\mathrm{eq}}(m_w)$ : soit une distribution fixe, soit, comme ici, une fonction qui la calcule à partir des distributions de la cellule intérieure.
`scheme.moments` et `scheme.equilibrium_f` donnent les moments d'une distribution et la distribution d'équilibre d'un vecteur de moments.

Quand l'ensemble de vitesses contient des vitesses diagonales (D2Q9, D2Q4 avec vitesses diagonales), la réflexion s'applique aussi dans les cellules fantômes des coins du domaine.

### Entrée et sortie

`samurai::ImposedDistribution` écrit une distribution fixe dans la cellule fantôme, pour que le transport la fasse entrer dans le domaine : c'est une entrée.
La distribution habituelle est l'équilibre de l'écoulement entrant.
Du côté de la sortie, la condition volumes finis `samurai::Neumann<1>` recopie les distributions intérieures dans la cellule fantôme.
L'allée de von Kármán `demos/LBM/new_D2Q9_von_karman.cpp` (cible `lbm-new-D2Q9-von-karman`) place une entrée sur trois côtés et une sortie à droite :

```{literalinclude} ../../../demos/LBM/new_D2Q9_von_karman.cpp
  :language: c++
  :start-at: const std::array<double, 9> feq_inflow
  :end-at: make_bc<samurai::Neumann<1>>(f)->on(right);
  :dedent:
```

`samurai::ImposedDistribution` ne remplit pas les cellules fantômes des coins : elles gardent la valeur extrapolée depuis les cellules intérieures.

(several-velocity-schemes-and-source-terms)=

## Plusieurs schémas de vitesses et termes sources

`samurai::make_lbm_scheme` accepte plusieurs schémas de vitesses, pour les schémas vectoriels de systèmes comme les équations d'Euler.
Leurs moments sont concaténés dans un seul champ, dans l'ordre des arguments.
L'argument `mm` de chaque équilibre contient ce vecteur de moments complet : l'équilibre d'un schéma de vitesses peut donc dépendre des moments des autres.
Le schéma D1Q222 pour le problème de Sod, dans `demos/LBM/new_D1Q222_euler_sod.cpp`, utilise trois schémas de vitesses D1Q2.
Chacun a les vitesses $+1$ et $-1$ et porte une grandeur conservée : la densité $\rho$, la quantité de mouvement $q = \rho u$ et l'énergie totale $E$.

```{diagram}
:figure: d1q222_layout

Les six composantes de `f` et de `m` dans le schéma D1Q222.
Les flèches au-dessus de `f` donnent la vitesse de chaque composante, $+1$ ou $-1$.
Chaque schéma de vitesses envoie ses deux composantes de `f` sur ses deux moments avec sa propre matrice $M$.
Les moments conservés, avec $s_k = 0$, sont hachurés en rouge.
```

Avec plusieurs schémas de vitesses, une paroi qui laisse l'écoulement glisser le long d'elle n'inverse que la quantité de mouvement normale.
La surcharge `samurai::make_bc<samurai::BounceBack>(f, velocities, block_sizes, block_odd_axis)` prend le $q$ de chaque schéma de vitesses et, pour chacun, l'axe de la quantité de mouvement qu'il porte, ou `-1` pour un scalaire comme la densité ou l'énergie.
`demos/LBM/new_D2Q4444_euler_implosion.cpp` l'utilise.

`scheme.set_source(source)` enregistre un terme source, comme la gravité.
La fonction `source(m, dt)` reçoit le vecteur des moments d'une cellule, après relaxation, et peut le modifier avant $f = M^{-1} m^\star$.
Passez le pas de temps en troisième argument de `scheme(f, m, dt)`.
`demos/LBM/new_D2Q5444_euler_rayleigh_taylor.cpp` l'utilise pour la gravité.

## Pour aller plus loin

- La page des {doc}`cas tests <test_cases>` présente les autres programmes de `demos/LBM`, avec leurs équations, leurs paramètres et leurs résultats de référence.
- Le {doc}`guide pratique d'adaptation <../howto/adapt>` explique le seuil et les autres options de l'adaptation multirésolution.
- La référence de l'API ne couvre pas les classes de Boltzmann sur réseau ; leur documentation se trouve dans les en-têtes de `include/samurai/schemes/lbm/`.
