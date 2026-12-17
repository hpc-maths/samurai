# Transport d'une fonction level-set sur un maillage adaptatif

Dans ce tutoriel, nous suivons un cercle qu'un écoulement tourbillonnaire étire en spirale.
Le cercle est la ligne de niveau zéro d'une fonction level-set, que nous transportons avec un schéma volumes finis sur un maillage à raffinement adaptatif (AMR) entre les niveaux 4 et 8.
À chaque pas de temps, nous adaptons le maillage autour du contour, transportons la fonction level-set, puis la réinitialisons.

Le code présenté sur cette page provient de la démo [`demos/FiniteVolume/level_set_AMR.cpp`](https://github.com/hpc-maths/samurai/blob/main/demos/FiniteVolume/level_set_AMR.cpp) et de ses schémas dans [`demos/FiniteVolume/level_set_schemes.hpp`](https://github.com/hpc-maths/samurai/blob/main/demos/FiniteVolume/level_set_schemes.hpp).

## Avant de commencer

- Vous avez compilé {{ project }} depuis les sources (voir {ref}`build-from-source`) : la démo fait partie de l'arborescence des sources, pas de la bibliothèque installée.
- Vous savez créer un maillage et un champ (voir le {doc}`guide pratique sur les maillages <../howto/mesh>` et le {doc}`tutoriel sur les champs <field>`).
- Pour visualiser les résultats, vous disposez de ParaView (voir le {doc}`guide pratique sur la visualisation <../howto/plot>`).

## Lancer la démo

Depuis la racine de l'arborescence des sources, avec le répertoire de compilation `build` que vous avez configuré, compilez et lancez la démo :

```bash
cmake --build build --target finite-volume-level-set-amr
./build/demos/FiniteVolume/finite-volume-level-set-amr
```

La démo affiche une ligne par pas de temps, de `iteration 0: t = 0.00244140625, dt = 0.00244140625` jusqu'au temps final $t = 3.14$, puis les chronomètres.
Elle écrit la fonction level-set, la vitesse et le niveau de chaque cellule au temps final dans `FV_level_set_2d_AMR.h5` et `FV_level_set_2d_AMR.xdmf`, dans le répertoire courant, ainsi que le maillage et la fonction level-set dans le fichier de reprise `FV_level_set_2d_AMR_restart.h5`.
Ouvrez le fichier `.xdmf` dans ParaView pour voir le maillage et le contour $\phi = 0$.

Pour sauvegarder des étapes intermédiaires, ajoutez `--nfiles 10` : la démo écrit alors dix fichiers, de `FV_level_set_2d_AMR_ite_1.h5` à `FV_level_set_2d_AMR_ite_10.h5`.
`--help` liste les autres options, parmi lesquelles `--Tf` (temps final), `--cfl`, `--min-level` et `--max-level`.

## La méthode level-set

Un contour $\Gamma(t)$ du plan est la ligne de niveau zéro d'une fonction scalaire $\phi(t, \mathbf{x})$, la fonction level-set :

$$
\Gamma(t) = \left\{ \mathbf{x} \in \mathbb{R}^2 \;:\; \phi(t, \mathbf{x}) = 0 \right\}.
$$ (eq-level-set-contour)

Nous prenons $\phi < 0$ à l'intérieur du contour et $\phi > 0$ à l'extérieur.
Le vecteur normal sortant $\mathbf{n}$ et la courbure moyenne $\kappa$ du contour se déduisent des dérivées de $\phi$ (voir {ref}`Osher et Fedkiw <ref-osher-fedkiw>`, et {ref}`Gibou, Fedkiw et Osher <ref-gibou-2018>` pour une revue des méthodes level-set) :

$$
\mathbf{n} = \dfrac{\nabla \phi}{\left| \nabla \phi \right|}, \qquad \kappa = \nabla \cdot \mathbf{n} = \nabla \cdot \left( \dfrac{\nabla \phi}{\left| \nabla \phi \right|} \right).
$$

Le contour se déplace avec un champ de vitesse $\mathbf{u} = (u, v)$, à divergence nulle partout.
La fonction level-set obéit alors à l'équation de transport passif (aussi appelée équation de couleur) :

$$
\partial_t \phi + \mathbf{u} \cdot \nabla \phi = 0.
$$ (eq-level-set-transport)

Une fonction level-set est plus facile à utiliser lorsqu'elle est une distance signée au contour ($\left| \nabla \phi \right| = 1$).
Le transport par {eq}`eq-level-set-transport` ne conserve pas cette propriété : nous la rétablissons donc après chaque pas de temps (voir {ref}`reinitialize-the-level-set-function`).

## Notations

Le maillage est formé de cellules carrées de niveaux compris entre $\underline{J} = 4$ et $\overline{J} = 8$.
Nous notons $\phi_{j, k, h}^n$ la valeur de $\phi$ au temps $t^n$ dans la cellule de niveau $j$ d'indice $k$ selon $x$ et d'indice $h$ selon $y$.
Sur le carré unité, une cellule de niveau $j$ a pour côté $\Delta x_j = 2^{-j}$ (`mesh.cell_length(j)`), et les cellules les plus fines ont pour côté $\Delta x_{\overline{J}} = 2^{-8}$ (`mesh.min_cell_length()`).

Les valeurs à indices demi-entiers, comme $F_{j, k-1/2, h}^n$, sont situées sur l'interface entre deux cellules voisines de même niveau.
$\phi$ et $\mathbf{u}$ ne sont stockés que sur les cellules réelles du maillage (`mesh_id_t::cells`).
Un schéma appliqué à une cellule réelle lit aussi les valeurs de voisines de même niveau qui ne sont pas des cellules réelles : ce sont des cellules fantômes, remplies par {cpp:func}`samurai::update_ghost` avant chaque utilisation.

Pour un réel $a$, nous notons $a^+ = \max(0, a)$ et $a^- = \min(0, a)$.

## Le cas test

Le cas test est le tourbillon de Bell, Colella et Glaz, tel qu'il est utilisé à la section 7.3 de {ref}`Min et Gibou <ref-min-gibou>` et à la section 4.3 de {ref}`Bellotti et Theillard <ref-bellotti>`.
Le domaine est $\Omega = [0, 1]^2$ et le champ de vitesse est le tourbillon stationnaire

$$
\mathbf{u}(x, y) = \left( -\sin^2(\pi x) \sin(2\pi y), \; \sin^2(\pi y) \sin(2\pi x) \right).
$$

Le contour initial est le cercle de rayon $3/20$ centré en $(1/2, 3/4)$, donné par sa distance signée

$$
\phi(0, x, y) = \sqrt{(x - 1/2)^2 + (y - 3/4)^2} - 3/20.
$$

Les deux articles inversent la vitesse à mi-parcours, de sorte que le contour final exact est le cercle initial.
La démo conserve la même vitesse jusqu'au temps final : seule l'aire intérieure au contour, qu'un écoulement à divergence nulle conserve, peut donc être comparée à une valeur exacte (voir {ref}`level-set-results`).

`init_level_set` affecte cette valeur au centre de chaque cellule réelle et munit $\phi$ d'une condition aux limites de Neumann homogène :

```{literalinclude} ../../../demos/FiniteVolume/level_set_AMR.cpp
:language: c++
:start-at: template <class Field>
:end-before: template <class Mesh>
```

`init_velocity` construit $\mathbf{u}$ comme un champ vectoriel à deux composantes.
Elle remplit les cellules réelles et les cellules fantômes (`mesh_id_t::cells_and_ghosts`) et utilise elle aussi une condition aux limites de Neumann homogène :

```{literalinclude} ../../../demos/FiniteVolume/level_set_AMR.cpp
:language: c++
:start-at: template <class Mesh>
:end-before: template <class Field, class Tag>
:lines: 1-22,31-
```

La vitesse est calculée une seule fois, sur le maillage initial.
Lorsque le maillage change, $\mathbf{u}$ est transféré sur les nouvelles cellules avec les mêmes opérateurs de projection de champ et de prédiction que $\phi$ (voir {ref}`adapt-the-mesh`).

Le maillage est un maillage AMR de niveaux 4 à 8.
Toutes ses cellules sont initialement au niveau 8 (`start_level(8)`), et la première adaptation le déraffine loin du contour.
Les schémas ci-dessous lisent deux cellules de chaque côté, d'où `max_stencil_radius(2)` :

```{literalinclude} ../../../demos/FiniteVolume/level_set_AMR.cpp
:language: c++
:start-at: const samurai::Box<double, dim> box(min_corner, max_corner);
:end-before: double dt
:dedent:
```

Par défaut, la démo utilise les paramètres suivants :

| Paramètre | Valeur | Option de ligne de commande |
| --- | --- | --- |
| Niveaux $\underline{J}$ à $\overline{J}$ | 4 à 8 | `--min-level`, `--max-level` |
| Temps final $T$ | 3.14 | `--Tf` |
| Nombre CFL | $5/8$ | `--cfl` |
| Pas de temps $\Delta t$ | $\text{CFL} \times \Delta x_{\overline{J}} = 5/2048$ | |
| Pas de temps fictif $\Delta \tau_j$ au niveau $j$ | $\Delta x_j / 4$ | |
| Itérations fictives par pas de temps | 5 | |
| Conditions aux limites | Neumann homogène pour $\phi$ et $\mathbf{u}$ | |

Comme $\left| u \right| \leq 1$ et $\left| v \right| \leq 1$, le pas de temps garantit $\left| u \right| \Delta t / \Delta x_j \leq 5/8$ à tous les niveaux.
Tous les niveaux avancent avec le même pas de temps $\Delta t$.

## Transporter la fonction level-set

Les articles cités sur cette page transportent la fonction level-set par une méthode semi-lagrangienne.
La démo, elle, discrétise {eq}`eq-level-set-transport` par un schéma volumes finis explicite.
Comme $\mathbf{u}$ est à divergence nulle, {eq}`eq-level-set-transport` est aussi la loi de conservation $\partial_t \phi + \nabla \cdot (\phi \mathbf{u}) = 0$.
Sur chaque cellule réelle, avec $F$ le flux numérique selon $x$ et $G$ le flux numérique selon $y$ :

$$
\phi_{j, k, h}^{n+1} = \phi_{j, k, h}^{n} - \frac{\Delta t}{\Delta x_j} \left( F_{j, k+1/2, h}^n - F_{j, k-1/2, h}^n + G_{j, k, h+1/2}^n - G_{j, k, h-1/2}^n \right).
$$ (eq-level-set-fv)

Le schéma s'appuie sur le cadre volumes finis de {{ project }} (voir la {doc}`référence des schémas volumes finis <../reference/finite_volume_schemes>`) : la démo définit le flux numérique sur une face, et {{ project }} calcule {eq}`eq-level-set-fv` sur chaque cellule réelle.
Chaque flux est calculé une seule fois par face et ajouté, avec des signes opposés, aux deux cellules réelles qui la partagent.
Là où se rencontrent deux cellules réelles de niveaux différents, le flux est calculé entre deux cellules du niveau le plus fin, dont l'une est une cellule fantôme, et la cellule réelle grossière reçoit les flux à travers ses faces fines : le schéma reste ainsi conservatif à travers les sauts de niveau.

### Le flux de Lax-Wendroff limité

Le flux est le flux de Lax-Wendroff limité de {ref}`LeVeque <ref-leveque>` (équation 6.32), avec un limiteur $\psi : \mathbb{R} \to [0, 2]$.
Sur la face entre les cellules $(j, k, h)$ et $(j, k+1, h)$ :

$$
\begin{aligned}
F_{j, k+1/2, h}^n = {} & \left( u_{j, k+1/2, h}^n \right)^+ \phi_{j, k, h}^n + \left( u_{j, k+1/2, h}^n \right)^- \phi_{j, k+1, h}^n \\
& + \frac{1}{2} \left| u_{j, k+1/2, h}^n \right| \left( 1 - \left| u_{j, k+1/2, h}^n \right| \frac{\Delta t}{\Delta x_j} \right) \psi\left( \theta_{j, k+1/2, h}^n \right) \left( \phi_{j, k+1, h}^n - \phi_{j, k, h}^n \right).
\end{aligned}
$$ (eq-level-set-flux)

La première ligne est le flux décentré amont et la seconde la correction limitée.
Le limiteur est le limiteur centré monotonisé (MC) de {ref}`van Leer <ref-van-leer>` :

$$
\psi(\theta) = \max\left( 0, \min\left( 2\theta, \frac{1 + \theta}{2}, 2 \right) \right).
$$

Suivant l'équation 6.36 de {ref}`LeVeque <ref-leveque>`, $\theta$ est le rapport entre le saut sur la face amont et le saut sur la face courante :

$$
\theta_{j, k+1/2, h}^n =
\begin{cases}
\dfrac{\phi_{j, k, h}^n - \phi_{j, k-1, h}^n}{\phi_{j, k+1, h}^n - \phi_{j, k, h}^n} & \text{if } u_{j, k+1/2, h}^n \geq 0, \\[2ex]
\dfrac{\phi_{j, k+2, h}^n - \phi_{j, k+1, h}^n}{\phi_{j, k+1, h}^n - \phi_{j, k, h}^n} & \text{if } u_{j, k+1/2, h}^n < 0.
\end{cases}
$$

Lorsque le dénominateur est inférieur à $10^{-8}$ en valeur absolue, le code le remplace par $10^{-8}$.

La vitesse sur la face est l'interpolation cubique de la première composante de la vitesse dans les cellules $k-1$ à $k+2$ :

$$
u_{j, k+1/2, h}^n = \frac{1}{16} \left( -u_{j, k-1, h}^n + 9 u_{j, k, h}^n + 9 u_{j, k+1, h}^n - u_{j, k+2, h}^n \right).
$$

Le flux sur une face lit donc les quatre cellules $k-1$ à $k+2$.
$G$ se construit de la même manière selon $y$, avec la seconde composante de la vitesse $v$ et les indices $h - 1$ à $h + 2$.
Comme le souligne {ref}`LeVeque <ref-leveque>` (p. 163), on ne peut pas attendre de ce schéma volumes finis qu'il soit formellement d'ordre deux lorsque le champ de vitesse $\mathbf{u}$ n'est pas uniforme.

### Le flux dans le code

`make_level_set_convection` construit le schéma :

```{literalinclude} ../../../demos/FiniteVolume/level_set_schemes.hpp
:language: c++
:start-at: template <class Field, class VelocityField>
:end-before: /**
```

- `FluxConfig` déclare un flux non linéaire (`SchemeType::NonLinear`) sur un stencil de 4 cellules. Il lit le champ scalaire $\phi$, renvoie un champ scalaire et prend le champ de vitesse comme champ de paramètres.
- Avec 4 cellules, le stencil dans la direction `d` est celui par défaut, formé des décalages $-1$ à $2$ selon `d` : `phi[0]` à `phi[3]` sont $\phi_{j, k-1, h}$ à $\phi_{j, k+2, h}$, et la face se trouve entre `phi[1]` et `phi[2]` (voir le schéma ci-dessous). `data.cells` contient les mêmes cellules, dans lesquelles la lambda lit la vitesse.
- `data.cell_length` vaut $\Delta x_j$, la longueur des cellules avec lesquelles le flux est calculé, c'est-à-dire celle du niveau le plus fin en cas de saut de niveau.
- `cons_flux_function` définit un flux conservatif : la quantité qui sort d'une cellule entre dans l'autre.
- `dt` est capturé par référence, car la démo raccourcit le dernier pas de temps pour s'arrêter en $T$.
- `set_parameter_field(u)` amène le schéma à remplir les cellules fantômes de $\mathbf{u}$ avant son application, lorsqu'elles ne sont pas à jour.

Chacune des quatre cellules porte trois noms : ses indices dans les formules, la valeur que reçoit la lambda et son décalage dans le stencil.
La cellule de décalage `{0,0}`, à gauche de la face, est l'origine du stencil :

```{diagram}
:figure: flux_stencil

Les quatre cellules du flux $F_{j, k+1/2, h}$ selon $x$, avec les trois indices de chacune.
L'origine du stencil est grisée et hachurée en [rouge]{.sm-red} le long de ses côtés.
Outre la vitesse, le flux lit les décalages $[-1, 2)$, `phi[0]` à `phi[2]`, lorsque $u_{j, k+1/2, h} \geq 0$, et les décalages $[0, 3)$, `phi[1]` à `phi[3]`, lorsque $u_{j, k+1/2, h} < 0$.
```

Selon $y$, les décalages vont de `{0,-1}` à `{0,2}` et `phi[0]` à `phi[3]` sont $\phi_{j, k, h-1}$ à $\phi_{j, k, h+2}$.

La démo construit le schéma une seule fois, avant la boucle en temps :

```{literalinclude} ../../../demos/FiniteVolume/level_set_AMR.cpp
:language: c++
:start-at: auto phi_0 = samurai::make_scalar_field
:end-at: make_level_set_reinitialization(phi_0);
:dedent:
```

À chaque pas de temps, `convection(phi)` renvoie un champ qui contient, sur chaque cellule réelle, le terme entre parenthèses de {eq}`eq-level-set-fv` divisé par $\Delta x_j$ :

```{literalinclude} ../../../demos/FiniteVolume/level_set_AMR.cpp
:language: c++
:start-at: // Numerical scheme
:end-at: samurai::swap(phi, phinp1);
:dedent:
```

(reinitialize-the-level-set-function)=

## Réinitialiser la fonction level-set

Après chaque étape de transport, nous ramenons $\phi$ à une fonction distance signée avec l'équation de réinitialisation de Sussman, Smereka et Osher, discrétisée comme à la section 6 de {ref}`Min et Gibou <ref-min-gibou>`.
Soit $\phi^0$ la fonction level-set juste après l'étape de transport.
Nous résolvons l'équation eikonale en un temps fictif $\tau$ :

$$
\begin{cases}
\partial_{\tau} \phi + S(\phi^0) \left( \left| \nabla \phi \right| - 1 \right) = 0, \\
\phi(\tau = 0) = \phi^0,
\end{cases}
$$

où $S(\phi^0) = 1$ si $\phi^0 \geq 0$ et $S(\phi^0) = -1$ sinon.
À l'état stationnaire, $\left| \nabla \phi \right| = 1$.
L'équation ne change pas le signe de $\phi$, donc pas le contour, mais sa discrétisation déplace légèrement le contour à chaque itération.
Min et Gibou l'évitent grâce à la correction de Russo et Smereka, qui utilise la position du contour dans les différences unilatérales des cellules qu'il traverse ; la démo ne l'implémente pas.

Seul l'état stationnaire compte, et la démo n'itère donc pas jusqu'à lui : elle effectue 5 itérations fictives par pas de temps, nombre que Min et Gibou jugent suffisant en pratique (section 6.1).

### L'hamiltonien de Godunov

La semi-discrétisation utilise l'hamiltonien de Godunov.
Ses arguments $a$ et $b$ sont les différences arrière et avant selon $x$, et $c$ et $d$ les différences arrière et avant selon $y$ :

$$
H(a, b, c, d) =
\begin{cases}
\sqrt{\max\left( (a^+)^2, (b^-)^2 \right) + \max\left( (c^+)^2, (d^-)^2 \right)} - 1 & \text{if } \phi^0 \geq 0, \\[1ex]
-\left( \sqrt{\max\left( (a^-)^2, (b^+)^2 \right) + \max\left( (c^-)^2, (d^+)^2 \right)} - 1 \right) & \text{if } \phi^0 < 0.
\end{cases}
$$

La démo utilise les différences unilatérales d'ordre deux de {ref}`Min et Gibou <ref-min-gibou>` (équation 10) :

$$
D_x^- \phi_{j, k, h} = \frac{\phi_{j, k, h} - \phi_{j, k-1, h}}{\Delta x_j} + \frac{\Delta x_j}{2} \operatorname{minmod}\left( D_{xx} \phi_{j, k, h}, D_{xx} \phi_{j, k-1, h} \right),
$$

$$
D_x^+ \phi_{j, k, h} = \frac{\phi_{j, k+1, h} - \phi_{j, k, h}}{\Delta x_j} - \frac{\Delta x_j}{2} \operatorname{minmod}\left( D_{xx} \phi_{j, k, h}, D_{xx} \phi_{j, k+1, h} \right),
$$

où $D_{xx} \phi_{j, k, h} = \left( \phi_{j, k+1, h} - 2 \phi_{j, k, h} + \phi_{j, k-1, h} \right) / \Delta x_j^2$ et $\operatorname{minmod}(a, b)$ est l'argument de plus petite valeur absolue si $a$ et $b$ sont de même signe, et $0$ sinon.
Le limiteur minmod garde les différences stables là où $\phi$ présente des points anguleux.
$D_y^-$ et $D_y^+$ se construisent de la même manière selon $y$.
Nous notons $H(\phi) = H\left( D_x^- \phi, D_x^+ \phi, D_y^- \phi, D_y^+ \phi \right)$.

### L'intégration en temps TVD-RK2

L'intégration en temps fictif utilise le schéma de Runge-Kutta d'ordre deux à variation totale décroissante (TVD-RK2).
Pour passer de $\phi^{\eta}$ à $\phi^{\eta + 1}$ :

$$
\begin{aligned}
\overline{\phi}_{j, k, h} &= \phi_{j, k, h}^{\eta} - \Delta \tau \, H\left( \phi^{\eta} \right)_{j, k, h}, \\
\overline{\overline{\phi}}_{j, k, h} &= \overline{\phi}_{j, k, h} - \Delta \tau \, H\left( \overline{\phi} \right)_{j, k, h}, \\
\phi_{j, k, h}^{\eta + 1} &= \frac{1}{2} \phi_{j, k, h}^{\eta} + \frac{1}{2} \overline{\overline{\phi}}_{j, k, h}.
\end{aligned}
$$

La réinitialisation s'applique à chaque cellule réelle, à tous les niveaux.
Comme seul l'état stationnaire compte, les niveaux n'ont pas besoin de partager un pas de temps fictif : une cellule de niveau $j$ avance avec $\Delta \tau_j = \Delta x_j / 4$, de la même manière que Min et Gibou adaptent le pas de temps à chaque cellule (section 6.1).
Sur les cellules grossières, la réinitialisation maintient $\phi$ proche d'une distance signée, ce sur quoi repose le critère de raffinement (voir {ref}`adapt-the-mesh`).

Dans la démo, `phi_0` est $\phi^0$, `phihat` est $\overline{\phi}$, et les cellules fantômes de chaque étape sont mises à jour avant que le schéma ne les lise :

```{literalinclude} ../../../demos/FiniteVolume/level_set_AMR.cpp
:language: c++
:start-at: // Reinitialization of the level set
:end-before: if (t >= static_cast<double>(nsave) * dt_save
:dedent:
```

`dt_fict` vaut $\Delta \tau_{\overline{J}} = \Delta x_{\overline{J}} / 4$.

### L'hamiltonien dans le code

$H(\phi)$ n'est pas la divergence d'un flux : la démo l'écrit donc comme un schéma par cellule, c'est-à-dire une fonction qui calcule la valeur sur une cellule à partir des valeurs sur un stencil qui l'entoure.
Il se construit comme les {doc}`schémas locaux <../reference/local_schemes>`, avec un stencil en étoile au lieu d'une cellule unique :

```{literalinclude} ../../../demos/FiniteVolume/level_set_schemes.hpp
:language: c++
:start-at: template <class Field>
```

- `StarStencilSchemeConfig` déclare un schéma non linéaire sur le stencil en étoile de rayon 2 : la cellule et ses deux voisines de chaque côté dans chaque direction, dans l'ordre indiqué par le commentaire (voir le schéma ci-dessous).
- La fonction du schéma reçoit les cellules du stencil et $\phi$, et affecte `value` sur la cellule centrale. `d_minus` et `d_plus` sont $D^- \phi$ et $D^+ \phi$ dans la direction `d`, et la boucle sur les directions fonctionne en toute dimension.
- `phi_0` est capturé par référence. La démo le déclare une seule fois, à côté du schéma, et y copie $\phi$ après chaque étape de transport (`phi_0 = phi`).
- La fonction renvoie $\left( \Delta x_j / \Delta x_{\overline{J}} \right) H(\phi)$, de sorte que `dt_fict * reinitialization(phi)` vaut $\Delta \tau_j \, H(\phi)$ à chaque niveau.

`cells[i]` est la cellule d'indice `i` dans le stencil.
La boucle sur les directions retrouve, à partir de ces indices, les deux cellules situées de chaque côté du centre selon `d` :

```{diagram}
:figure: star_stencil

Le stencil en étoile de rayon 2 en 2D.
Chaque cellule porte son indice dans `cells`, son nom dans le commentaire et son vecteur ; le centre, d'indice 2 (`cfg::center_index`), est grisé et hachuré en [rouge]{.sm-red} le long de ses côtés.
Le tableau donne les indices `m2`, `m1`, `p1` et `p2` des cellules situées en $-2$, $-1$, $+1$ et $+2$ selon `d`.
```

(adapt-the-mesh)=

## Adapter le maillage

Avant chaque pas de temps, nous adaptons le maillage au contour.
{ref}`Min et Gibou <ref-min-gibou>` (section 3) divisent une cellule $C$ lorsque $\min_{v} \left| \phi(v) \right| \leq \text{Lip}(\phi) \operatorname{diag}(C)$, où $v$ parcourt les sommets de $C$, $\operatorname{diag}(C)$ est la longueur de sa diagonale et $\text{Lip}(\phi)$ la constante de Lipschitz de $\phi$ : la taille d'une cellule suit sa distance au contour.
{ref}`Theillard et al. <ref-theillard>` (équation 32) et {ref}`Bellotti et Theillard <ref-bellotti>` (équation 13) utilisent le même critère et notent qu'on peut le modifier pour conserver autour du contour une bande de largeur uniforme de cellules les plus fines.

La démo utilise une telle bande : une cellule doit être au niveau le plus fin lorsque la valeur de $\phi$ en son centre vérifie

$$
\left| \phi_{j, k, h} \right| < \text{Lip}(\phi) \, M \sqrt{2} \, \Delta x_{\overline{J}},
$$ (eq-level-set-criterion)

avec $\text{Lip}(\phi) = 1.2$ et $M = 5$, deux choix propres à la démo.
Le seuil utilise la diagonale $\sqrt{2} \, \Delta x_{\overline{J}}$ des cellules les plus fines, quel que soit le niveau de la cellule.
Comme la réinitialisation maintient $\phi$ proche d'une distance signée, la bande s'étend sur environ $8.5$ cellules les plus fines de chaque côté du contour.

`AMR_criteria` marque chaque cellule réelle avec un {cpp:enum}`samurai::CellFlag` :

- une cellule qui vérifie {eq}`eq-level-set-criterion` est marquée `refine`, ou `keep` si elle est déjà au niveau le plus fin ;
- toute autre cellule est marquée `coarsen`, ou `keep` si elle est déjà au niveau le plus grossier.

```{literalinclude} ../../../demos/FiniteVolume/level_set_AMR.cpp
:language: c++
:start-at: template <class Field, class Tag>
:end-before: template <class Field, class Phi>
```

La boucle d'adaptation applique ensuite les marqueurs jusqu'à ce que le maillage ne change plus :

```{literalinclude} ../../../demos/FiniteVolume/level_set_AMR.cpp
:language: c++
:start-at: while (true)
:end-before: t += dt;
:lines: 1-2,4-
:dedent:
```

À chaque passe :

1. `tag.resize()` redimensionne le champ des marqueurs sur le maillage courant.
2. `AMR_criteria` affecte les marqueurs.
3. {cpp:func}`samurai::graduation` modifie les marqueurs pour que deux cellules voisines du nouveau maillage, dans les directions de `stencil_grad`, diffèrent d'au plus un niveau. C'est pourquoi des bandes de niveaux 5 à 7 entourent la bande de niveau 8 sur la figure ci-dessous. `stencil_grad` contient les quatre directions $\pm x$ et $\pm y$ :

   ```{literalinclude} ../../../demos/FiniteVolume/level_set_AMR.cpp
   :language: c++
   :start-at: const xt::xtensor_fixed<int, xt::xshape<4, 2>> stencil_grad{
   :end-at: };
   :dedent:
   ```

   Ces directions n'atteignent que les cellules en contact par une face : l'appel ne vérifie donc pas les sauts de niveau par un coin, que la {ref}`définition d'un maillage gradué <def-graded-mesh>` interdit aussi.
   Le {doc}`tutoriel sur la graduation <graduation>` explique les contacts par une face et par un coin.

4. {cpp:func}`samurai::update_ghost` remplit les cellules fantômes de $\phi$ et de $\mathbf{u}$, que lit le transfert vers le nouveau maillage.
5. {cpp:func}`samurai::update_field` construit le nouveau maillage à partir des marqueurs et y transfère $\phi$ et $\mathbf{u}$. Une cellule marquée `refine` est divisée en quatre cellules, dont les valeurs proviennent de l'opérateur de prédiction ; quatre cellules marquées `coarsen` sont fusionnées en leur cellule mère, dont la valeur est la moyenne des leurs (projection de champ). La fonction renvoie `true` lorsque le nouveau maillage est égal au maillage courant, ce qui termine la boucle.

Une cellule change d'au plus un niveau par passe : au premier pas de temps, la boucle a donc besoin de plusieurs passes pour déraffiner le maillage initial du niveau 8 au niveau 4.

`update_field` ne transfère que les champs qu'elle reçoit.
La démo redimensionne les autres champs sur le maillage (`tag`, `phinp1`, `phihat`) avec `resize()` avant de les utiliser.

(level-set-results)=

## Résultats

Pour sauvegarder la solution en $t = 1.57$ et $t = 3.14$, lancez la démo avec deux fichiers de sortie :

```bash
./build/demos/FiniteVolume/finite-volume-level-set-amr --nfiles 2
```

La figure montre le niveau de chaque cellule (couleur) et le contour $\phi = 0$ (ligne blanche) dans `FV_level_set_2d_AMR_ite_1.h5` ($t = 1.57$, à gauche) et `FV_level_set_2d_AMR_ite_2.h5` ($t = 3.14$, à droite).

```{image} ./figures/level_set.png
:alt: Deux tracés carrés du maillage AMR coloré par niveau, de 4 (gris) à 8 (violet foncé). À gauche, en t = 1.57, le contour blanc est une fine bande courbe qui fait un tour autour du centre du domaine. À droite, en t = 3.14, la bande s'est enroulée en une spirale plus longue. Sur les deux tracés, une bande de cellules de niveau 8 suit le contour, entourée de bandes de niveaux 7, 6 et 5, et le reste du domaine est au niveau 4.
:width: 100%
:align: center
```

L'écoulement étire le cercle en une fine spirale.
Les cellules les plus fines restent dans une bande autour du contour, et le maillage reste grossier (niveau 4) dans le reste du domaine.

Le champ de vitesse est à divergence nulle : l'aire intérieure au contour reste donc égale à $\pi (3/20)^2 \approx 0.0707$.
En $t = 3.14$, les cellules où $\phi < 0$ couvrent une aire de $0.0699$, soit $1.1\,\%$ de moins.

## Ce que nous avons construit

Nous avons transporté une fonction level-set sur un maillage AMR avec un flux de Lax-Wendroff limité écrit dans le cadre volumes finis de {{ project }}, nous l'avons réinitialisée à tous les niveaux avec un schéma par cellule pour l'hamiltonien de Godunov et une intégration en temps TVD-RK2, et nous avons adapté le maillage au contour avec un critère défini par l'utilisateur, {cpp:func}`samurai::graduation` et {cpp:func}`samurai::update_field`.

## Pour aller plus loin

- [`demos/FiniteVolume/level_set_MRA.cpp`](https://github.com/hpc-maths/samurai/blob/main/demos/FiniteVolume/level_set_MRA.cpp) résout le même problème sur un maillage multirésolution.
- Le {doc}`tutoriel sur la graduation <graduation>` explique l'effet de la graduation sur un maillage.
- La {doc}`référence des schémas volumes finis <../reference/finite_volume_schemes>` décrit les autres types de flux et les opérateurs discrets prêts à l'emploi de {{ project }}, comme `make_convection_upwind` et `make_convection_weno5`.

## Références

(ref-osher-fedkiw)=

S. Osher et R. Fedkiw.
*Level Set Methods and Dynamic Implicit Surfaces*.
Applied Mathematical Sciences 153, Springer, 2003.
[doi:10.1007/b98879](https://doi.org/10.1007/b98879)

(ref-leveque)=

R. J. LeVeque.
*Finite Volume Methods for Hyperbolic Problems*.
Cambridge University Press, 2002.
[doi:10.1017/CBO9780511791253](https://doi.org/10.1017/CBO9780511791253)

(ref-van-leer)=

B. van Leer.
Towards the ultimate conservative difference scheme. IV. A new approach to numerical convection.
*Journal of Computational Physics*, 23(3):276-299, 1977.
[doi:10.1016/0021-9991(77)90095-X](https://doi.org/10.1016/0021-9991(77)90095-X)

(ref-gibou-2018)=

F. Gibou, R. Fedkiw et S. Osher.
A review of level-set methods and some recent applications.
*Journal of Computational Physics*, 353:82-109, 2018.
[doi:10.1016/j.jcp.2017.10.006](https://doi.org/10.1016/j.jcp.2017.10.006)

(ref-min-gibou)=

C. Min et F. Gibou.
A second order accurate level set method on non-graded adaptive Cartesian grids.
*Journal of Computational Physics*, 225(1):300-321, 2007.
[doi:10.1016/j.jcp.2006.11.034](https://doi.org/10.1016/j.jcp.2006.11.034)

(ref-theillard)=

M. Theillard, F. Gibou et D. Saintillan.
Sharp numerical simulation of incompressible two-phase flows.
*Journal of Computational Physics*, 391:91-118, 2019.
[doi:10.1016/j.jcp.2019.04.024](https://doi.org/10.1016/j.jcp.2019.04.024)

(ref-bellotti)=

T. Bellotti et M. Theillard.
A coupled level-set and reference map method for interface representation with applications to two-phase flows simulation.
*Journal of Computational Physics*, 392:266-290, 2019.
[doi:10.1016/j.jcp.2019.05.003](https://doi.org/10.1016/j.jcp.2019.05.003)
