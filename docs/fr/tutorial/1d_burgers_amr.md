# Un solveur volumes finis pour l'équation de Burgers 1D

Dans ce tutoriel, nous écrivons un programme {{ project }} qui résout l'équation de Burgers 1D par un schéma volumes finis sur un maillage adaptatif.
La condition initiale est une fonction chapeau, et la simulation se poursuit au-delà de l'instant où un choc se forme.
À chaque pas de temps, un critère de raffinement adapte le maillage à la solution : de petites cellules là où la solution varie, de grandes cellules là où elle est constante.
À la fin, nous disposons d'un programme qui écrit la solution et les niveaux des cellules dans un fichier HDF5, et d'un tracé à comparer avec la solution exacte.

## Avant de commencer

Il vous faut :

- {{ project }} installé (voir le {doc}`guide d'installation <../howto/installation>`) ;
- un projet CMake qui compile un programme avec {{ project }} (voir le {doc}`guide pratique CMake <../howto/cmake>`) : nous écrivons le code de ce tutoriel dans son fichier `main.cpp` ;
- Python avec `h5py` et `matplotlib`, ainsi qu'une copie du dépôt {{ project }}, pour tracer le résultat (voir le {doc}`guide pratique de tracé <../howto/plot>`).

Ce tutoriel suppose que vous connaissez les bases des méthodes de volumes finis pour les lois de conservation.
Les tutoriels {doc}`intervalle <interval>` et {doc}`champ <field>` expliquent comment {{ project }} stocke le maillage et les champs que nous utilisons ici.

## Le problème

Nous approchons la solution $u: [0, T] \times \mathbb{R} \to \mathbb{R}$ de l'équation de Burgers 1D

```{math}
:label: burgers-equation

\begin{cases}
    \partial_t u(t, x) + \partial_x \varphi(u(t, x)) = 0, & t \in [0, T], \quad x \in \mathbb{R}, \\
    u(0, x) = u_0(x), & x \in \mathbb{R},
\end{cases}
\qquad \text{with} \quad \varphi(u) = \frac{u^2}{2},
```

où $T > 0$ est le temps final et $\varphi$ le flux.
La condition initiale est la fonction chapeau

```{math}
:label: burgers-initial-condition

u_0(x) = (1 + x) \chi_{[-1, 0]}(x) + (1 - x) \chi_{[0, 1]}(x),
```

où $\chi_I$ est la fonction indicatrice de l'intervalle $I$ : elle vaut 1 sur $I$ et 0 ailleurs.

### Solution exacte

Comme $\varphi'(u) = u$, les caractéristiques sont les droites $x = x_0 + u_0(x_0) t$.
Le long de chacune d'elles, $u$ conserve la valeur $u_0(x_0)$.
Les caractéristiques issues de $[0, 1]$ se rejoignent toutes en $x = 1$ à l'instant

$$
T^\star = -\frac{1}{\min_{x} u_0'(x)} = 1.
$$

Pour $t < T^\star$, suivre les caractéristiques donne la solution exacte

$$
u(t, x) = \frac{1 + x}{1 + t} \chi_{[-1, t]}(x) + \frac{1 - x}{1 - t} \chi_{[t, 1]}(x).
$$

Sa pente sur $[t, 1]$ vaut $-1/(1 - t)$, qui tend vers $-\infty$ quand $t \to T^\star$ : un choc se forme en $x = 1$ à l'instant $T^\star$.
Pour $t \geq T^\star$, la solution s'écrit

```{math}
:label: burgers-solution-after-shock

u(t, x) = \frac{1 + x}{1 + t} \chi_{[-1, s(t)]}(x), \qquad s(t) = \sqrt{2 (1 + t)} - 1.
```

La position du choc $s(t)$ découle de la condition de Rankine-Hugoniot $s'(t) = \big(u(t, s(t)^-) + 0\big) / 2$, avec $s(T^\star) = 1$.
La solution reste donc bornée, avec $0 \leq u \leq 1$, mais change de régularité en $T^\star$ :

$$
\begin{cases}
    u(t, \cdot) \in C^0(\mathbb{R}) \cap L^\infty(\mathbb{R}), & t \in [0, T^\star), \\
    u(t, \cdot) \in L^\infty(\mathbb{R}), \ \text{discontinuous at } x = s(t), & t \in [T^\star, T].
\end{cases}
$$

Nous menons la simulation jusqu'à $T = 1.5$.
À cet instant, le choc se trouve en $s(1.5) = \sqrt{5} - 1 \approx 1.236$, et la solution juste à gauche du choc vaut $2 / \sqrt{5} \approx 0.894$.

## Le schéma volumes finis

### Maillage

Nous travaillons sur le domaine borné $[a, b] = [-3, 3]$.
Il contient le support de la solution jusqu'à $T = 1.5$, à savoir $[-1, s(1.5)]$, si bien que la solution est nulle près des bords.
Découper $[a, b]$ en $2^j$ cellules de même taille donne les cellules du niveau $j$ :

```{math}
:label: burgers-cells

C_{j,k} = [x_{j,k-1/2}, x_{j,k+1/2}), \qquad x_{j,k-1/2} = a + k \Delta x_j, \qquad \Delta x_j = \frac{b - a}{2^j}, \qquad k = 0, \dots, 2^j - 1,
```

de centre $x_{j,k} = a + (k + 1/2) \Delta x_j$.
Dans {{ project }}, $j$ est le niveau de la cellule et $k$ son indice à ce niveau.
Découper $C_{j,k}$ en deux donne les cellules $C_{j+1,2k}$ et $C_{j+1,2k+1}$ du niveau $j + 1$.

Un maillage adaptatif est un ensemble de cellules de niveaux différents qui recouvre $[a, b]$ sans chevauchement.
Les niveaux sont compris entre un niveau minimal $j_{\min}$ et un niveau maximal $J$.
Nous prenons $j_{\min} = 2$, soit des cellules de taille $1.5$, et $J = 8$, soit des cellules de taille $\Delta x_J = 6 / 256 = 0.0234375$.
Le maillage est gradué : deux cellules voisines diffèrent d'au plus un niveau (voir le {doc}`tutoriel sur la graduation <graduation>`).

Le schéma ci-dessous numérote les cellules du maillage $C_k$ de gauche à droite, quel que soit leur niveau, et calcule un flux $F_{k+1/2}$ sur chaque face.
Le diagramme montre les deux numérotations sur cinq cellules du maillage final du programme.

```{diagram}
:figure: burgers_cells

Cinq cellules du maillage final du programme, à droite du choc, là où le maillage descend du niveau 8 au niveau 6 un niveau à la fois.
Dans chaque cellule figurent son niveau $j$ et son indice $k$, au-dessus son indice global : en comptant à partir de $C_0$, la cellule qui commence en $x = -3$, $C_{8,182}$ est $C_{106}$.
Sous chaque face figure le nom de son flux ; les faces en [rouge]{.sm-red} séparent deux niveaux.
Sur ces faces, le programme calcule le flux au niveau le plus fin, à partir de la cellule fine et d'une valeur du niveau le plus fin prédite à l'intérieur de la cellule grossière.
Le rectangle en pointillés au-dessus n'est pas une cellule du maillage : c'est $C_{6,46}$, dont le découpage donne $C_{7,2 \times 46} = C_{7,92}$ et $C_{7,2 \times 46 + 1} = C_{7,93}$.
Les pointillés aux deux extrémités indiquent que le maillage se poursuit.
```

### Discrétisation en temps

Le temps est discrétisé avec un pas de temps $\Delta t$, de sorte que $t^n = n \Delta t$ pour $n = 0, 1, \dots$
Pour écrire le schéma, nous numérotons les cellules du maillage de gauche à droite, $C_k$ de taille $\Delta x_k$, quel que soit leur niveau.
Les inconnues sont les moyennes sur les cellules

$$
\overline{u}_k^n \simeq \frac{1}{\Delta x_k} \int_{C_k} u(t^n, x) \, \text{d}x.
$$

Le schéma volumes finis s'écrit

```{math}
:label: burgers-fv-scheme

\overline{u}^{n+1}_k = \overline{u}^n_k - \frac{\Delta t}{\Delta x_k} \left( F_{k+1/2}^n - F_{k-1/2}^n \right),
```

où $F_{k-1/2}^n = \mathcal{F}(\overline{u}^n_{k-1}, \overline{u}^n_k)$ est le flux numérique à travers l'interface $x_{k-1/2}$ entre $C_{k-1}$ et $C_k$.

### Flux décentré amont

Nous utilisons le flux décentré amont, qui prend le flux de la cellule d'où vient l'information :

```{math}
:label: burgers-upwind-flux

\mathcal{F}(\overline{u}_L, \overline{u}_R) =
\begin{cases}
    \varphi(\overline{u}_L), & \text{if} \quad \dfrac{\varphi'(\overline{u}_L) + \varphi'(\overline{u}_R)}{2} \geq 0, \\
    \varphi(\overline{u}_R), & \text{if} \quad \dfrac{\varphi'(\overline{u}_L) + \varphi'(\overline{u}_R)}{2} < 0.
\end{cases}
```

La solution exacte de notre problème reste positive, car $u_0 \geq 0$ (principe du maximum).
Pour des moyennes positives, $\varphi'(\overline{u}_L) + \varphi'(\overline{u}_R) = \overline{u}_L + \overline{u}_R \geq 0$, et le flux décentré amont vaut toujours $\varphi(\overline{u}_L)$.
Le schéma {eq}`burgers-fv-scheme` devient alors

```{math}
:label: burgers-upwind-scheme

\overline{u}^{n+1}_k = \overline{u}^n_k - \frac{\Delta t}{2 \Delta x_k} \left( (\overline{u}^n_k)^2 - (\overline{u}^n_{k-1})^2 \right).
```

Les moyennes calculées peuvent toutefois passer légèrement sous 0 à droite du choc : dans l'exécution de ce tutoriel, elles descendent jusqu'à $-0.0073$ à $t = 1.5$.
C'est pourquoi le programme conserve le flux décentré amont complet {eq}`burgers-upwind-flux` : `samurai::make_convection_upwind`, que nous utilisons plus bas, prend la valeur de gauche quand $(\overline{u}_L + \overline{u}_R)/2 \geq 0$ et la valeur de droite sinon.

Un autre choix possible est le flux de Lax-Friedrichs, plus diffusif que le flux décentré amont :

$$
\mathcal{F}(\overline{u}_L, \overline{u}_R) = \frac{1}{2} \left( \varphi(\overline{u}_L) + \varphi(\overline{u}_R) \right) - \frac{\Delta x}{2 \Delta t} \left( \overline{u}_R - \overline{u}_L \right),
$$

écrit ici pour des cellules de même taille $\Delta x$.

### Condition CFL

Le pas de temps doit vérifier la condition CFL

```{math}
:label: burgers-cfl

\Delta t \leq \frac{\min_k \Delta x_k}{\sup_{x \in \mathbb{R}} |\varphi'(u_0(x))|}.
```

Comme $\varphi'(u) = u$ et $0 \leq u \leq \sup u_0 = 1$ à tout instant, la condition s'écrit $\Delta t \leq \Delta x_J$, la taille des plus petites cellules que le maillage peut contenir.
Nous prenons $\Delta t = 0.99 \, \Delta x_J$, soit un nombre CFL de 0.99, et le gardons quand le maillage change.
Avec un nombre CFL supérieur à 1, le schéma est instable : des oscillations apparaissent et s'amplifient.

(burgers-mesh-adaptation)=

### Adaptation du maillage

Le choc et les coins de la solution demandent de petites cellules, alors que de grandes cellules suffisent là où la solution est constante.
Avant chaque pas de temps, nous découpons les cellules où la solution varie et fusionnons celles où elle ne varie pas, selon le critère

```{math}
:label: burgers-criterion

\text{split } C_{j,k} \quad \text{if} \quad |\partial_x \overline{u}_{j,k}| > \delta, \qquad \text{merge it otherwise},
```

où le seuil $\delta$ est un paramètre et la dérivée est estimée par la formule centrée

$$
\partial_x \overline{u}_{j,k} \simeq \frac{\overline{u}_{j,k+1} - \overline{u}_{j,k-1}}{2 \Delta x_j}.
$$

Fusionner $C_{j,k}$ signifie la remplacer, ainsi que sa sœur, par leur cellule mère du niveau $j - 1$.
Une cellule n'est jamais découpée au-delà du niveau $J$ ni fusionnée en dessous du niveau $j_{\min}$.
Sur le nouveau maillage, une cellule fusionnée prend la moyenne des valeurs de ses deux filles, de sorte que l'intégrale de la solution ne change pas.
Une cellule découpée transmet sa valeur à ses deux filles, corrigée par la pente de la solution sur ses voisines, de sorte que leur moyenne reste égale à la valeur de la mère.
Nous prenons $\delta = 0.1$.

## Construire le maillage

Nous commençons la fonction `main` en initialisant {{ project }} et en lisant les options de la ligne de commande :

```{literalinclude} snippet/burgers/burgers_1d.cpp
:language: c++
:start-after: // Read the options
:end-before: // Build the mesh
:dedent:
```

{cpp:func}`samurai::initialize` renvoie l'application de ligne de commande, à laquelle nous ajoutons comme options le temps final, le nombre CFL et le seuil $\delta$ du critère.
Avec `always_capture_default`, `--help` affiche la valeur par défaut de chacune d'elles.
`SAMURAI_PARSE` les lit, en même temps que les options de {{ project }}.

Nous décrivons ensuite le maillage avec {cpp:class}`samurai::mesh_config`, en précisant ses niveaux minimal et maximal, puis le construisons sur la boîte $[-3, 3]$ avec `samurai::amr::make_mesh` :

```{literalinclude} snippet/burgers/burgers_1d.cpp
:language: c++
:start-after: // Build the mesh
:end-before: // Set the initial condition
:dedent:
```

Le maillage est un maillage à raffinement adaptatif (AMR, adaptive mesh refinement).
Il est d'abord uniforme au niveau maximal : la cellule de niveau 0 est la boîte entière, donc une cellule de niveau 8 a pour taille $\Delta x_8 = 6 / 2^8$.
Le programme affiche les sous-maillages du maillage (`cells`, `cells and ghosts`, ...).
Le sous-maillage `cells` contient un unique intervalle `[0,256)` au niveau 8 : les 256 cellules $C_{8,0}, \dots, C_{8,255}$ de {eq}`burgers-cells`.
La première adaptation de la boucle en temps fusionne les cellules où la condition initiale est constante.

:::{remark}
Les options de ligne de commande `--min-level` et `--max-level` remplacent les niveaux fixés dans le code (voir le {doc}`guide pratique sur le maillage <../howto/mesh>`).
Avec la même valeur pour les deux, le maillage reste uniforme.
:::

## Fixer la condition initiale

Nous créons un champ scalaire `u` sur le maillage avec {cpp:func}`samurai::make_scalar_field`, et lui donnons la valeur de la fonction chapeau {eq}`burgers-initial-condition` au centre de chaque cellule :

```{literalinclude} snippet/burgers/burgers_1d.cpp
:language: c++
:start-after: // Set the initial condition
:end-before: // Set the boundary condition
:dedent:
```

Prendre la valeur au centre plutôt que la moyenne sur la cellule est précis à l'ordre deux en la taille de cellule là où $u_0$ est régulière.

Dans la première cellule $C_0$, le schéma {eq}`burgers-upwind-scheme` lit $\overline{u}_{-1}$, qui se trouve hors du domaine.
{{ project }} stocke de telles valeurs dans des cellules fantômes, remplies à partir des conditions aux limites du champ.
Nous attachons à `u` une condition de Neumann homogène, qui recopie la valeur de la cellule de bord dans les cellules fantômes :

```{literalinclude} snippet/burgers/burgers_1d.cpp
:language: c++
:start-after: // Set the boundary condition
:end-before: // Define the scheme
:dedent:
```

La solution est nulle près de $x = \pm 3$ jusqu'à $T = 1.5$, donc ce choix ne modifie pas le résultat.
La {doc}`référence des conditions aux limites <../reference/bc>` présente les autres conditions.

## Définir le schéma

{{ project }} fournit le flux décentré amont {eq}`burgers-upwind-flux` sous la forme d'un opérateur discret prêt à l'emploi, `samurai::make_convection_upwind`.
Il calcule le flux $u^2$, que nous multiplions donc par $1/2$ pour obtenir $\varphi(u) = u^2/2$ :

```{literalinclude} snippet/burgers/burgers_1d.cpp
:language: c++
:start-after: // Define the scheme
:end-before: // Write the time loop
:dedent:
```

L'opérateur discret est défini par ses flux numériques aux faces des cellules.
Chaque face reçoit un seul flux, partagé par les deux cellules situées de part et d'autre, ce qui garde le schéma conservatif, y compris sur les faces entre cellules de niveaux différents.
`conv(u)` renvoie $(F_{k+1/2}^n - F_{k-1/2}^n) / \Delta x_k$ pour chaque cellule $C_k$, c'est-à-dire le terme de {eq}`burgers-upwind-scheme` qui multiplie $\Delta t$.
La {doc}`référence des schémas volumes finis <../reference/finite_volume_schemes>` décrit cet opérateur discret et les autres.

## Définir le critère de raffinement

Le critère {eq}`burgers-criterion` remplit un champ de marqueurs, avec une valeur par cellule : `samurai::CellFlag::refine` pour découper la cellule, `samurai::CellFlag::coarsen` pour la fusionner, `samurai::CellFlag::keep` pour la laisser telle quelle.
Nous l'écrivons dans une fonction, avant `main` :

```{literalinclude} snippet/burgers/burgers_1d.cpp
:language: c++
:start-after: // Define the refinement criterion
:end-before: int main
```

La lambda `tag_interval` traite un intervalle de cellules, et `samurai::for_each_interval` l'appelle sur les intervalles de chaque niveau.
Sur un intervalle `i` du niveau `level`, `u(level, i + 1)` est le champ sur l'intervalle décalé d'une cellule vers la droite, c'est-à-dire $\overline{u}_{j,k+1}$ pour toutes les cellules $k$ de l'intervalle à la fois ; `du_dx` contient donc l'estimation de $|\partial_x \overline{u}_{j,k}|$ pour chaque cellule de l'intervalle.
Les voisines des cellules situées aux deux extrémités d'un intervalle sont des cellules fantômes : elles se trouvent hors du domaine, ou bien le maillage n'y a pas de cellule de même niveau.
`samurai::apply_on_masked` applique `refine` ou `coarsen` aux marqueurs des cellules où la condition est vérifiée.
Les tests sur `level` maintiennent les niveaux entre le niveau minimal et le niveau maximal.

```{diagram}
:figure: burgers_criterion

L'intervalle `i` = $[92, 94)$ du niveau 7 dans le maillage final du programme, et les deux intervalles décalés que lit le critère.
`u(level, i - 1)` couvre $[91, 93)$ et `u(level, i + 1)` couvre $[93, 95)$.
Les cellules 91 et 94, en pointillés, sont des cellules fantômes : 91 recouvre deux cellules du niveau 8, 94 se trouve à l'intérieur d'une cellule du niveau 6.
`samurai::update_ghost` les remplit avant que le critère ne les lise.
```

## Écrire la boucle en temps

Le schéma a besoin d'un second champ pour $\overline{u}^{n+1}$, d'un champ de marqueurs pour le critère, et du pas de temps donné par la condition CFL {eq}`burgers-cfl`.
`mesh.min_cell_length()` est la taille $\Delta x_J$ des cellules du niveau maximal.
Chaque itération de la boucle effectue quatre opérations :

1. elle adapte le maillage à `u`, en plusieurs passes ; chaque passe
   - remplit les cellules fantômes de `u` avec `samurai::update_ghost`, car le critère lit les voisines de chaque cellule ;
   - redimensionne le champ de marqueurs au maillage courant, et le remplit avec le critère ;
   - modifie les marqueurs avec {cpp:func}`samurai::graduation` pour que le nouveau maillage soit gradué, dans les directions de `stencil`, ici à gauche et à droite ;
   - construit le nouveau maillage à partir des marqueurs avec `samurai::update_field`, et y transfère `u` comme décrit dans {ref}`burgers-mesh-adaptation` ;

   `samurai::update_field` renvoie `true` quand les marqueurs laissent le maillage inchangé, et les passes s'arrêtent alors.
   Une passe change le niveau d'une cellule d'au plus un, donc `npasses`, la différence entre le niveau maximal et le niveau minimal, suffit pour amener une cellule d'un niveau extrême à l'autre ; l'adaptation par multirésolution de {{ project }} utilise la même borne.
   La borne arrête aussi les passes lorsqu'une cellule est découpée à une passe puis fusionnée de nouveau à la suivante, ce qui arrive dans 9 des 65 pas de temps de cette exécution.
   Après les passes, `unp1.resize()` dimensionne `unp1` au nouveau maillage : ses valeurs importent peu, puisque le schéma les écrase ;
2. elle avance le temps, et raccourcit le dernier pas de temps pour que la boucle s'arrête exactement à `Tf` ;
3. elle calcule $\overline{u}^{n+1} = \overline{u}^n - \Delta t \, \mathrm{conv}(\overline{u}^n)$ ; `conv(u)` commence par remplir les cellules fantômes de `u` qu'il lit, si elles ne sont pas à jour, en appliquant la condition aux limites ;
4. elle échange les valeurs de `u` et de `unp1` avec {cpp:func}`samurai::swap`, pour que `u` contienne la nouvelle solution à l'itération suivante.

```{literalinclude} snippet/burgers/burgers_1d.cpp
:language: c++
:start-after: // Write the time loop
:end-before: // Save the solution
:dedent:
```

{cpp:func}`samurai::swap` échange les données des deux champs, ainsi que l'indication de mise à jour de leurs cellules fantômes.
La condition aux limites reste attachée à `u`.

Après la boucle, nous stockons le niveau de chaque cellule dans un champ `level`, puis sauvegardons le maillage, la solution et les niveaux dans `burgers_1d.h5`, dans le répertoire depuis lequel le programme est lancé :

```{literalinclude} snippet/burgers/burgers_1d.cpp
:language: c++
:start-after: // Save the solution
:end-before: return 0;
:dedent:
```

## Exécuter le programme et tracer le résultat

Le programme complet, qui reprend dans l'ordre les morceaux ci-dessus, est compilé avec les extraits de code de la documentation :

```{literalinclude} snippet/burgers/burgers_1d.cpp
:language: c++
```

1. Compilez le programme comme décrit dans le {doc}`guide pratique CMake <../howto/cmake>`.
2. Exécutez-le.
   Après la description du maillage, il affiche une ligne par pas de temps.
   Avec les options par défaut, $\Delta t = 0.99 \times 6 / 256 \approx 0.0232$, et la dernière ligne est :

   ```{literalinclude} snippet/burgers/burgers_1d_output.txt
     :language: text
     :lines: 2
   ```

   Le programme écrit `burgers_1d.h5` et `burgers_1d.xdmf` dans le répertoire courant.
3. Tracez la solution avec le script du dépôt {{ project }}, où `<samurai-dir>` est la racine de votre copie :

   ```bash
   python <samurai-dir>/python/read_mesh.py burgers_1d --field u level
   ```

{ref}`plate-burgers-result` présente les deux tracés obtenus à partir du fichier `burgers_1d.h5` de cette exécution.

```{plate} La solution et le maillage à t = 1.5
:figure: burgers_result
:label: plate-burgers-result

**Fig. 1.** La solution `u` à $t = 1.5$, une marche [rouge]{.sm-red} par cellule, superposée à la solution exacte {eq}`burgers-solution-after-shock`.
*a*, le choc : la solution exacte chute de $2/\sqrt{5} \approx 0.894$ à 0 en $x = \sqrt{5} - 1 \approx 1.236$ ; `u` atteint un maximum de 0.870, puis passe de 0.865 à 0.053 sur les trois cellules de $[1.1953125, 1.265625)$.
*b*, le coin en $x = -1$, étalé sur quelques cellules.

**Fig. 2.** Les 115 cellules du maillage, une ligne par niveau, avec le nombre de cellules de chaque niveau : 2 au niveau 3, 3 aux niveaux 4, 5 et 6, 4 au niveau 7 et 100 au niveau 8, hachurées en [rouge]{.sm-red}.
Les cellules du niveau 8 couvrent $[-1.03125, 1.3125)$, de juste à gauche du coin à juste à droite du choc.
*c*, près des bords, les cellules du niveau 3, de taille $0.75$.
```

Le tracé de `u` montre la rampe $u = (1 + x) / 2.5$ de {eq}`burgers-solution-after-shock`, de $x = -1$ jusqu'au choc vers $x \approx 1.236$, où $u$ chute d'environ 0.89 à 0.
Le schéma décentré amont étale le choc et le coin en $x = -1$ sur quelques cellules.

Le tracé de `level` montre le maillage.
La pente de la rampe, $0.4$, dépasse $\delta = 0.1$, donc les cellules sont au niveau 8 de $x \approx -1.03$ à $x \approx 1.31$, au-delà du choc.
Loin de la rampe, la solution est nulle, et le niveau baisse d'une unité toutes les une ou deux cellules, aussi vite que la graduation le permet, jusqu'au niveau 3 près des bords.
Le maillage compte 115 cellules au lieu de 256.

Modifiez les options pour en voir l'effet :

- `--min-level 8` garde le maillage uniforme au niveau 8 : la solution est presque identique, avec 256 cellules ;
- `--max-level 10` rend le choc et le coin plus nets : $\Delta x_J$ est 4 fois plus petit, il y a donc 4 fois plus de pas de temps, et le maillage final compte 407 cellules au lieu de 1024 ;
- `--delta 0.5` fusionne les cellules de la rampe, dont la pente est inférieure au seuil : le maillage final compte 29 cellules, mais la solution est moins précise sur la rampe.

## Ce que nous avons construit

Nous avons résolu l'équation de Burgers {eq}`burgers-equation` au-delà de la formation d'un choc.
En chemin, nous avons construit un maillage AMR à partir d'un `samurai::mesh_config`, créé et initialisé un champ scalaire, attaché une condition aux limites, écrit un critère de raffinement, et écrit une boucle en temps volumes finis qui adapte le maillage avant chaque pas de temps et applique l'opérateur discret décentré amont, défini par ses flux.

## Pour aller plus loin

- Les démos de [demos/tutorial/AMR_1D_Burgers](https://github.com/hpc-maths/samurai/tree/main/demos/tutorial/AMR_1D_Burgers) résolvent le même problème pas à pas, et écrivent à la main la graduation, la mise à jour du maillage et la mise à jour des cellules fantômes que `samurai::graduation`, `samurai::update_field` et `samurai::update_ghost` réalisent ici.
- Le {doc}`guide pratique sur les boucles <../howto/loop>` et le {doc}`guide pratique sur les champs <../howto/field>` présentent d'autres façons de parcourir le maillage et d'accéder aux champs.
- La {doc}`référence des schémas volumes finis <../reference/finite_volume_schemes>` décrit les opérateurs discrets que {{ project }} fournit pour les schémas volumes finis.
