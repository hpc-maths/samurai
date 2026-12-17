# Équation de réaction-diffusion

Dans ce tutoriel, nous résolvons une équation de réaction-diffusion avec le module volumes finis de {{ project }} et PETSc.
Nous construisons un opérateur discret de diffusion, un opérateur discret de réaction non linéaire écrit à la main et deux schémas en temps implicites, puis nous les appliquons sur un maillage 1D adaptatif.
Le code provient de la démo {download}`nagumo.cpp <../../../demos/FiniteVolume/nagumo.cpp>`.

## Avant de commencer

Il vous faut :

- PETSc et `pkg-config`, ainsi qu'un répertoire de compilation de {{ project }} configuré avec `-DWITH_PETSC=ON`, comme l'explique le {doc}`guide pratique d'installation <../howto/installation>`.
  La démo n'est compilée que si PETSc est activé.
  Dans votre propre projet CMake, activez PETSc avec `SAMURAI_WITH_PETSC` (voir le {doc}`guide pratique sur les projets CMake <../howto/cmake>`).
- Savoir créer un champ et fixer ses valeurs cellule par cellule, comme le montre le {doc}`tutoriel sur les champs <field>`.

La {doc}`référence des schémas volumes finis <../reference/finite_volume_schemes>` et la {doc}`référence des schémas locaux <../reference/local_schemes>` décrivent plus en détail les opérateurs discrets que nous utilisons.

## L'équation de Nagumo

Une équation de réaction-diffusion s'écrit

$$
\partial_t u + \mathcal{D}(u) = \mathcal{R}(u),
$$ (tutorial-rd-abstract)

où $\mathcal{D}$ est un opérateur de diffusion et $\mathcal{R}$ un opérateur de réaction.
Nous résolvons l'équation de Nagumo, dont la solution est une onde progressive.
Soit $\Omega \subset \mathbb{R}^d$ le domaine en dimension $d$ et $T > 0$ le temps final.
Nous cherchons $u\colon [0, T] \times \Omega \to \mathbb{R}$ tel que

$$
\partial_t u - D \Delta u = k u^2 (1 - u),
$$ (tutorial-rd-nagumo)

où le coefficient de diffusion $D$ et le coefficient de réaction $k$ sont des constantes positives.
La solution vérifie des conditions aux limites de Neumann homogènes sur $\partial\Omega$ et la condition initiale $u = u_0$ à $t = 0$.
Sous la forme {eq}`tutorial-rd-abstract`, les deux opérateurs sont

$$
\begin{aligned}
\mathcal{D}(u) &= -D \Delta u, \\
\mathcal{R}(u) &= k u^2 (1 - u).
\end{aligned}
$$ (tutorial-rd-operators)

## Créer le maillage et les champs

Nous travaillons en dimension $d = 1$ sur $\Omega = [-10, 10]$, avec $D = 1$ et $k = 10$ :

```{literalinclude} ../../../demos/FiniteVolume/nagumo.cpp
  :language: c++
  :start-at: double left_box
  :end-at: double k = 10;
  :dedent:
```

La démo déclare `dim = 1`, `Box = samurai::Box<double, dim>` et `point_t = typename Box::point_t` au début de `main`.
Nous créons un maillage multirésolution sur la boîte, avec des cellules entre les niveaux 4 et 8 :

```{literalinclude} ../../../demos/FiniteVolume/nagumo.cpp
  :language: c++
  :start-at: point_t box_corner1, box_corner2;
  :end-at: samurai::mra::make_mesh(box, config);
  :dedent:
```

`disable_minimal_ghost_width()` donne au maillage une seule couche de cellules fantômes au lieu des deux par défaut.
Une couche suffit ici : les opérateurs discrets de ce tutoriel n'utilisent que les voisines directes d'une cellule.

Le schéma en temps a besoin de la solution à deux pas de temps, $u_n$ et $u_{n+1}$.
Nous les stockons dans deux champs scalaires et associons à chacun la condition aux limites de Neumann homogène :

```c++
auto u    = samurai::make_scalar_field<double>("u", mesh);
auto unp1 = samurai::make_scalar_field<double>("unp1", mesh);

samurai::make_bc<samurai::Neumann<1>>(u);
samurai::make_bc<samurai::Neumann<1>>(unp1);
```

Sans valeur, {cpp:func}`samurai::make_bc` fixe la valeur au bord à zéro.

:::{remark}
La démo déclare `u`, `unp1` et `rhs` avec `samurai::make_vector_field<double, n_comp>` et `n_comp = 1`.
Ce tutoriel utilise des champs scalaires, le type naturel pour une équation scalaire.
Dans le code présenté sur cette page, seule la fonction jacobienne dépend de ce choix.
:::

## Fixer la condition initiale

L'équation de Nagumo admet une solution exacte en onde progressive : un front qui part de $z_0 = -2$ et se déplace vers la droite à la vitesse $c = \sqrt{k D / 2}$.
Nous la codons comme une fonction de $x$ et de $t$ :

```{literalinclude} ../../../demos/FiniteVolume/nagumo.cpp
  :language: c++
  :start-at: double z0
  :end-before: if (restart_file.empty())
  :dedent:
```

Nous l'utilisons à $t = 0$ comme condition initiale $u_0$ :

```{literalinclude} ../../../demos/FiniteVolume/nagumo.cpp
  :language: c++
  :start-after: // Initial solution
  :end-at: });
  :dedent:
```

Comme la solution exacte est connue à tout instant, la démo calcule aussi l'erreur $L^2$ à chaque pas de temps.

## Construire les opérateurs discrets

### Diffusion et identité

Le module volumes finis fournit l'opérateur discret de diffusion d'ordre 2.
Nous le créons pour le type de `u`, ainsi que l'opérateur identité dont les schémas implicites ont besoin :

```{literalinclude} ../../../demos/FiniteVolume/nagumo.cpp
  :language: c++
  :start-at: auto diff = samurai::make_diffusion_order2
  :end-at: auto id   = samurai::make_identity
  :dedent:
```

Le type du champ est un paramètre template, et le coefficient de diffusion $D$ un argument de la fonction.
Dans un schéma implicite, `id` produit la matrice identité.

:::{important}
`diff` vaut $\mathcal{D} = -D \Delta$, signe moins compris.
{cpp:func}`samurai::make_laplacian_order2` donne le laplacien $\Delta$ sans le signe moins ; cette définition de `diff` est donc équivalente :

```c++
auto diff = -D * samurai::make_laplacian_order2<decltype(u)>();
```

:::

### Réaction

L'opérateur de réaction $\mathcal{R}$ n'utilise que la valeur de `u` dans la cellule courante : c'est un schéma local, construit avec le {doc}`cadre des schémas locaux <../reference/local_schemes>`.
Nous déclarons d'abord un type de configuration qui regroupe ses propriétés statiques, puis nous créons l'opérateur discret et lui donnons un nom :

```{literalinclude} ../../../demos/FiniteVolume/nagumo.cpp
  :language: c++
  :start-at: using cfg
  :end-at: react.set_name
  :dedent:
```

Les trois paramètres template de `samurai::LocalCellSchemeConfig` sont :

- `samurai::SchemeType::NonLinear` : l'opérateur discret est non linéaire ;
- le type du champ de sortie, ici le type de `u` ;
- le type du champ d'entrée, ici encore le type de `u`.

Nous écrivons ensuite la formule de $\mathcal{R}$ dans la fonction du schéma :

```{literalinclude} ../../../demos/FiniteVolume/nagumo.cpp
  :language: c++
  :start-at: react.set_scheme_function(
  :end-before: react.set_jacobian_function(
  :dedent:
```

La fonction reçoit :

- `value` : le résultat de l'opérateur discret dans la cellule, à remplir. Son type `samurai::SchemeValue<cfg>` suit le champ de sortie : un `double` pour un champ scalaire.
- `cell` : la cellule courante.
- `field` : le champ d'entrée. Nous le déclarons `const auto&` car {{ project }} appelle aussi cette fonction avec une copie locale de la valeur de la cellule lorsqu'il résout la réaction implicite cellule par cellule.

Pour utiliser `react` dans un schéma implicite, nous fournissons aussi sa jacobienne $\mathcal{R}'(u) = k (2 u (1 - u) - u^2)$.
Une utilisation explicite de l'opérateur discret n'en a pas besoin.
Pour un champ scalaire, la jacobienne est un `double` :

```c++
react.set_jacobian_function(
    [&](samurai::JacobianMatrix<cfg>& jac, const auto& cell, const auto& field)
    {
        auto v = field[cell];
        jac    = k * (2 * v * (1 - v) - v * v);
    });
```

Avec le champ vectoriel à une composante de la démo, `jac` est en revanche une matrice $1 \times 1$, que la démo remplit composante par composante.

## Choisir le pas de temps

Nous discrétisons en temps avec le schéma d'Euler et un pas de temps $\Delta t$.
Par défaut, la démo prend $\Delta t = T / 100$, avec $T = 1$.
Lorsque la diffusion est explicite (option `--explicit-diffusion`), le pas de temps doit vérifier une condition de stabilité, et la démo le calcule à partir de la plus petite longueur de cellule $\Delta x$ et du nombre CFL :

```{literalinclude} ../../../demos/FiniteVolume/nagumo.cpp
  :language: c++
  :start-at: if (dt == 0)
  :end-before: auto MRadaptation
  :dedent:
```

`Tf`, `dt`, `cfl`, `explicit_diffusion` et `explicit_reaction` sont des options de ligne de commande de la démo, déclarées au début de `main`.
L'option `--dt` fixe directement le pas de temps.

## Adapter le maillage

La multirésolution adapte le maillage à `u` : elle supprime les cellules fines là où `u` est régulier et les conserve autour du front.
Nous créons l'objet d'adaptation et adaptons une première fois le maillage à la condition initiale avant la boucle en temps :

```{literalinclude} ../../../demos/FiniteVolume/nagumo.cpp
  :language: c++
  :start-at: auto MRadaptation
  :end-at: MRadaptation(mra_config);
  :dedent:
```

Le seuil `epsilon` détermine le nombre de cellules fines conservées : plus il est petit, plus elles sont nombreuses.
Il nous faut aussi un champ pour le second membre du système linéaire :

```c++
auto rhs = samurai::make_scalar_field<double>("rhs", mesh);
```

## Créer les solveurs

### Diffusion implicite, réaction explicite

Avec une diffusion implicite et une réaction explicite, le schéma d'Euler s'écrit

$$
u_{n+1} + \Delta t\, \mathcal{D}(u_{n+1}) = u_n + \Delta t\, \mathcal{R}(u_n).
$$ (tutorial-rd-imex)

Nous calculons $u_{n+1}$ en résolvant le système linéaire $(\mathrm{Id} + \Delta t\, \mathcal{D})\, u_{n+1} = u_n + \Delta t\, \mathcal{R}(u_n)$, où $\mathrm{Id}$ désigne l'identité.
Nous créons le solveur linéaire PETSc une seule fois, avant la boucle en temps :

```{literalinclude} ../../../demos/FiniteVolume/nagumo.cpp
  :language: c++
  :start-at: auto implicit_diffusion_solver
  :end-before: auto implicit_reaction_solver
  :dedent:
```

`id + dt * diff` est un nouvel opérateur discret construit à partir de `id` et de `diff`.
Ce n'est pas une matrice : le solveur assemble la matrice PETSc au moment de la résolution.
`samurai::petsc::make_solver` choisit un solveur linéaire parce que l'opérateur discret est linéaire.
La fonction `configure` impose une résolution directe par LU ; elle est facultative.
Sans elle, le solveur conserve les réglages par défaut de PETSc décrits dans la [documentation KSP de PETSc](https://petsc.org/release/manual/ksp/).

### Diffusion et réaction implicites

Avec les deux opérateurs implicites, le schéma d'Euler s'écrit

$$
u_{n+1} + \Delta t\, \mathcal{D}(u_{n+1}) - \Delta t\, \mathcal{R}(u_{n+1}) = u_n.
$$ (tutorial-rd-implicit)

Cette fois, $(\mathrm{Id} + \Delta t\, \mathcal{D} - \Delta t\, \mathcal{R})(u_{n+1}) = u_n$ est un système non linéaire.
`react` est déclaré avec `samurai::SchemeType::NonLinear` ; l'opérateur discret combiné est donc lui aussi non linéaire, et `samurai::petsc::make_solver` renvoie un solveur non linéaire (SNES de PETSc).
Nous le configurons pour utiliser la méthode de Newton avec recherche linéaire, et une résolution LU à chaque pas de Newton :

```{literalinclude} ../../../demos/FiniteVolume/nagumo.cpp
  :language: c++
  :start-at: auto full_implicit_solver
  :end-before: //----
  :dedent:
```

PETSc lit ses options de ligne de commande après la fonction `configure` : vous pouvez donc modifier ces choix au lancement du programme.
Ajoutez par exemple `-snes_monitor` pour afficher le résidu de chaque itération de Newton.

## Écrire la boucle en temps

À chaque itération, nous avançons en temps et adaptons le maillage à la solution courante.
Si le dernier pas dépassait $T$, nous le raccourcissons pour que la boucle s'arrête exactement à $t = T$, et nous notons ce changement dans `dt_has_changed`, un indicateur initialisé à `false` avant la boucle :

```{literalinclude} ../../../demos/FiniteVolume/nagumo.cpp
  :language: c++
  :start-at: while (t != Tf)
  :end-at: rhs.resize();
  :dedent:
```

Lorsque le maillage change, `unp1` et `rhs` doivent être redimensionnés sur le nouveau maillage.
L'adaptation met déjà `u` à jour.

Avec une diffusion implicite et une réaction explicite, nous calculons le second membre, puis résolvons le système linéaire {eq}`tutorial-rd-imex` :

```{literalinclude} ../../../demos/FiniteVolume/nagumo.cpp
  :language: c++
  :start-at: else if (!explicit_diffusion && explicit_reaction)
  :end-before: else if (explicit_diffusion && !explicit_reaction)
  :dedent:
```

Deux appels de cette branche mettent le solveur à jour :

- `set_scheme` transmet au solveur le nouvel opérateur discret lorsque le dernier pas de temps a été raccourci, car l'opérateur contient `dt`.
- `reset` force le solveur à assembler une nouvelle matrice. La démo l'appelle à chaque itération lorsque le maillage compte plus d'un niveau, car l'adaptation a pu changer le nombre de cellules.

Avec les deux opérateurs implicites, la méthode de Newton a besoin d'une estimation initiale.
Nous partons de la solution au pas de temps courant, proche de la solution cherchée, puis résolvons {eq}`tutorial-rd-implicit` :

```{literalinclude} ../../../demos/FiniteVolume/nagumo.cpp
  :language: c++
  :start-after: // Implicit diffusion and reaction
  :end-before: // u <-- unp1
  :dedent:
```

La démo traite aussi le schéma entièrement explicite et le cas d'une diffusion explicite avec réaction implicite, dans les autres branches du même `if`.
Après la résolution, {cpp:func}`samurai::swap` échange les valeurs de `u` et de `unp1` sans les copier, de sorte que `u` contienne la nouvelle solution :

```{literalinclude} ../../../demos/FiniteVolume/nagumo.cpp
  :language: c++
  :start-at: // u <-- unp1
  :end-at: samurai::swap(u, unp1);
  :dedent:
```

## Lancer la démo

Depuis le répertoire des sources de {{ project }}, compilez et lancez la démo avec ses options par défaut, qui résolvent le schéma entièrement implicite {eq}`tutorial-rd-implicit` :

```bash
cmake --build build --target finite-volume-nagumo
./build/demos/FiniteVolume/finite-volume-nagumo
```

La démo affiche une ligne par pas de temps, avec le temps, le pas de temps et l'erreur $L^2$ par rapport à la solution exacte :

```text
iteration 0: t = 0.01, dt = 0.01, L2-error: ...
iteration 1: t = 0.02, dt = 0.01, L2-error: ...
...
```

Dans le répertoire courant, elle écrit la solution et les niveaux des cellules après chaque pas de temps dans `nagumo_ite_<n>.h5` et `nagumo_ite_<n>.xdmf`, où `nagumo_ite_0` contient la condition initiale.
Elle écrit aussi les fichiers de reprise `nagumo_restart_ite_<n>.h5`.
L'option `--save-final-state-only` n'écrit que la solution finale.
Pour tracer ces fichiers, suivez le {doc}`guide pratique de tracé <../howto/plot>`.

La {ref}`plate-nagumo-result` représente le premier et le dernier de ces fichiers : `nagumo_ite_0` à $t = 0$ et `nagumo_ite_100` à $t = 1$, après 100 pas de temps.
Le front se déplace vers la droite, et les cellules les plus fines le suivent.

```{plate} L'onde progressive et son maillage à t = 0 et t = 1
:figure: nagumo_result
:label: plate-nagumo-result

**Fig. 1.** Le fichier `nagumo_ite_0`, à $t = 0$, après la première adaptation du maillage.
En haut, `u`, une marche [rouge]{.sm-red} par cellule, superposée à l'onde progressive exacte de la démo.
À cette échelle, les marches suivent l'onde à une épaisseur de trait près.
L'encart en haut à droite agrandit 5 fois en $x$ le fin rectangle tracé autour du front, sur les 16 cellules de niveau 8 de $[-2.578125, -1.328125)$, avec son propre axe $u$ à sa droite : les marches de `u` s'y détachent de l'onde.
*a*, dans l'encart, le milieu du front, là où la solution exacte vaut $1/2$ : $x = z_0 = -2$.
En bas, les 112 cellules du maillage, une ligne par niveau du niveau 4 au niveau 8 ; un trait pointillé court là où un niveau n'a pas de cellule.
Les 76 cellules de niveau 8, hachurées en [rouge]{.sm-red}, couvrent $[-5, 0.9375)$.
Le front s'y trouve tout entier : la solution exacte décroît de 0,99 à 0,01 entre $x \approx -4.06$ et $x \approx 0.06$.

**Fig. 2.** Le fichier `nagumo_ite_100`, à $t = 1$.
L'encart agrandit le rectangle autour du front comme dans la Fig. 1, sur les cellules de $[-0.3125, 0.9375)$.
*b*, le milieu du front s'est déplacé de $c = \sqrt{5} \approx 2.236$, jusqu'à $x \approx 0.236$.
Le maillage compte toujours 112 cellules, avec le même nombre par niveau, et les cellules de niveau 8 couvrent $[-2.8125, 3.125)$, autour du front, qui s'étend de $x \approx -1.82$ à $x \approx 2.29$.
```

Pour lancer plutôt le schéma {eq}`tutorial-rd-imex` avec réaction explicite, ajoutez l'option :

```bash
./build/demos/FiniteVolume/finite-volume-nagumo --explicit-reaction
```

`--help` liste les autres options de la démo, comme `--Tf`, `--D` et `--k`.

## Ce que nous avons construit

Nous avons résolu l'équation de Nagumo sur un maillage 1D adaptatif avec deux schémas d'Euler implicites.
Au passage, nous avons combiné des opérateurs discrets fournis par la bibliothèque avec un opérateur de réaction écrit comme schéma local, lui avons donné une jacobienne, puis avons résolu avec PETSc les systèmes linéaire et non linéaire obtenus.

## Pour aller plus loin

- La {doc}`référence des schémas locaux <../reference/local_schemes>` décrit les schémas locaux linéaires et leurs fonctions de coefficients.
- La {doc}`référence des schémas volumes finis <../reference/finite_volume_schemes>` présente les autres opérateurs discrets, comme la convection, le gradient et la divergence.
- Le {doc}`guide pratique de tracé <../howto/plot>` montre comment tracer les résultats 1D.
