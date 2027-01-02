# Guide pratique : adapter un maillage par multirésolution

Ce guide vous montre comment faire suivre votre solution à un maillage multirésolution : des cellules fines là où la solution varie, des cellules grossières là où elle est régulière.
Vous créez l'adaptation pour un champ avec `samurai::make_MRAdapt`, vous fixez son seuil avec `samurai::mra_config`, puis vous l'appelez chaque fois que la solution change.
{ref}`plate-adapt-loop` montre l'effet d'un appel sur le maillage.

```{plate} La boucle d'adaptation
:figure: adapt_loop
:label: plate-adapt-loop

**Fig. 1.** `samurai::mra::make_mesh` place toutes les cellules au niveau maximal.

**Fig. 2.** Le maillage après un appel de `MRadaptation(mra_config)` : les cellules les plus fines, hachurées en [rouge]{.sm-red}, entourent la bosse, et les cellules deviennent plus grossières à mesure qu'on s'en éloigne.

**Fig. 3.** L'appel exécute une boucle en quatre étapes.
*calcul des détails* : un parent (plein) entre ses deux voisins, ses deux enfants en dessous, et au-dessus d'eux leurs valeurs ; le détail de chaque enfant est l'écart entre sa valeur ([rouge]{.sm-red}) et la valeur prédite à partir du parent et de ses voisins (en tirets), et les deux enfants ont des détails opposés.
*marquage* : chaque cellule est marquée pour être conservée, déraffinée (rayée) ou raffinée (hachurée), en comparant son détail au seuil de son niveau.
*déraffinement ou raffinement* : les marques donnent un nouveau maillage.
*a*, la cellule grossière et les cellules fines se touchent par un coin et sont séparées de deux niveaux : le maillage n'est donc pas encore gradué.
*graduation* : la graduation raffine la cellule grossière (hachurée), de sorte que des cellules qui se touchent, par une face ou par un coin, diffèrent d'au plus un niveau.
La boucle s'arrête dès qu'une passe laisse le maillage inchangé, et au plus tard après `max_level - min_level` passes.

*Les fig. 1 et 2 proviennent de l'exemple ci-dessous exécuté avec `--max-level 5 --mr-eps 1e-2`, pour que chaque cellule reste visible : le maillage a les niveaux 3 à 5 au lieu de 3 à 7.
Le maillage adapté a été sauvegardé par une copie de l'exemple à laquelle on a ajouté un appel à `samurai::save` après l'adaptation.*
```

## Avant de commencer

- Vous disposez d'un maillage multirésolution construit avec `samurai::mra::make_mesh`, et d'un champ défini dessus. Sinon, consultez le [guide pratique sur les maillages](mesh.md) et le [guide pratique sur les champs](field.md).
- Incluez `samurai/mr/adapt.hpp`.
- Appelez `samurai::initialize` au début de `main` et `samurai::finalize` à la fin, pour que les options de ligne de commande décrites plus bas prennent effet.

L'exemple ci-dessous construit un maillage 2D avec les niveaux 3 à 7, donne au champ `u` la forme d'une bosse gaussienne centrée dans le carré unité, puis adapte le maillage à `u` :

```{literalinclude} snippet/adapt/mr_adapt.cpp
  :language: c++
```

## Remplir le champ au niveau le plus fin

Donnez ses valeurs au champ avant la première adaptation.
`samurai::mra::make_mesh` place toutes les cellules au niveau maximal, et l'adaptation a besoin de la solution à ce niveau pour décider quelles cellules elle peut déraffiner.
Si le maillage uniforme au niveau maximal est trop gros, adaptez plutôt le maillage à la condition initiale à partir d'un maillage grossier, comme l'explique la section suivante.

Attachez aussi les conditions aux limites du champ avec `samurai::make_bc` avant d'adapter, comme l'explique le [guide pratique sur les conditions aux limites](bc.md).
Près d'un bord non périodique, l'adaptation lit les cellules fantômes situées hors du domaine, et ce sont les conditions aux limites qui les remplissent.

## Adapter à la condition initiale à partir d'un maillage grossier

Le maillage uniforme au niveau maximal est le plus gros maillage de la simulation : si le niveau maximal est élevé, il peut ne pas tenir en mémoire.
L'adaptation peut s'en passer : construisez le maillage à un niveau grossier et fournissez-lui la condition initiale sous la forme d'une fonction d'un point.

```{literalinclude} snippet/adapt/mr_adapt_initial_condition.cpp
  :language: c++
  :start-after: // Create a mesh uniform at the min level
  :end-before: std::cout << "After
  :dedent:
```

1. Fixez `start_level` dans la configuration du maillage : `samurai::mra::make_mesh` place alors toutes les cellules à ce niveau au lieu du niveau maximal.
2. Écrivez la condition initiale sous la forme d'un objet appelable qui prend un point (`x[0]`, `x[1]`, ...) et renvoie la valeur en ce point : un nombre pour un champ scalaire, ou une valeur par composante pour un champ vectoriel.
3. Appelez `adapt_to_initial_condition` sur l'adaptation, avec la configuration et l'objet appelable.

Le résultat est celui qu'on obtient à partir du maillage uniforme au niveau maximal, à l'identique bit à bit pour les cellules comme pour les valeurs :

- chaque cellule du niveau maximal contient la valeur de la condition initiale en son centre ;
- chaque cellule plus grossière contient la projection de champ de ses enfants, c'est-à-dire la moyenne de leurs valeurs : la condition initiale n'est jamais évaluée sur une cellule grossière ;
- à partir de là, les niveaux sont déraffinés un par un, du niveau maximal vers les niveaux grossiers, avec le critère et la graduation de `MRadaptation(mra_config)`, en une seule passe par niveau.

Le critère ne lit que des valeurs qui dépendent de la condition initiale et de la cellule : le résultat ne dépend donc ni du niveau de départ ni de l'ordre du calcul.
Le maillage courant ne sert qu'à fournir le domaine.
L'appel ne construit pas le maillage uniforme : il calcule les niveaux les plus fins un bloc du domaine à la fois, puis déraffine le maillage assemblé à partir des blocs.
Près d'un bord, les détails lisent aussi les cellules fantômes que remplissent les conditions aux limites : les blocs y prennent donc un halo plus large.

Lancez l'exemple, qui construit un maillage périodique au niveau 3 et l'adapte jusqu'au niveau 10 avec $\epsilon = 10^{-5}$ :

```bash
./mr_adapt_initial_condition
```

```{literalinclude} snippet/adapt/mr_adapt_initial_condition_output.txt
  :language: text
```

Avec `--start-level 10`, le même programme construit d'abord le maillage uniforme de $1024 \times 1024$ cellules et affiche le même maillage adapté.

Gardez en tête les points suivants :

- La condition initiale est appelée au centre de chaque cellule du niveau maximal, puis de nouveau dans les halos des blocs : avec la disposition par défaut en 2D, cela représente environ 1,1 fois les appels d'un maillage uniforme sur un domaine périodique, et jusqu'à 1,7 fois près des bords. Elle doit rester peu coûteuse et pure : un point doit donner la même valeur à chaque appel. Ne comptez pas sur un appel par cellule.
- Le champ passé à `make_MRAdapt` doit être le seul à piloter l'adaptation. Les autres champs du maillage ne sont pas transférés : redimensionnez-les et donnez-leur leurs valeurs après l'appel.
- Les détails doivent être absolus : avec `relative_detail(true)` ou `--mr-rel-detail`, qui les normalisent sur le maillage courant, l'appel lève `std::invalid_argument`.
- Pour stocker des moyennes sur les cellules plutôt que les valeurs aux centres, passez un objet `samurai::GaussLegendre<degree>` après l'objet appelable : `MRadaptation.adapt_to_initial_condition(mra_config, f, samurai::GaussLegendre<7>{})`. La condition initiale est alors appelée en chaque point de quadrature, et l'appel prend plus de temps.
- Le découpage en blocs, un objet `samurai::initial_condition_blocks` passé en dernier, détermine la mémoire et le temps de l'appel, jamais son résultat. La valeur par défaut convient dans la plupart des cas ; `{.level = 0}` construit à la place le maillage uniforme.
  Un halo plus petit que le rayon du stencil de prédiction, que la moitié de la largeur de fantômes ou que la moitié de la largeur de graduation lève `std::invalid_argument` avant tout calcul ; il en va de même, une fois les blocs calculés, pour un halo qui donne un maillage non gradué.
  Les blocs proches d'un bord prennent un halo plus large : $2g + 1$ cellules, où $g$ est la largeur de fantômes, ou le halo augmenté de $g$ si c'est davantage. Les trous et les parties du domaine doivent être plus larges que les stencils au niveau du halo.
- `max_iterations` n'est pas lu : chaque niveau est déraffiné en une seule passe. Le maillage peut donc différer légèrement de celui que donne `MRadaptation(mra_config)` à partir du même maillage uniforme, qui s'arrête après `max_level - min_level` passes.
- Le domaine est celui du maillage, construit à son niveau de départ : une boîte dont les coins ne tombent pas sur les cellules de ce niveau est arrondie à ces cellules.
- Avec plusieurs processus MPI, les blocs ne sont pas encore implémentés : l'appel construit le maillage uniforme au niveau maximal, chaque processus détenant les cellules de son sous-domaine, et donne le même résultat quel que soit le nombre de processus. Un découpage qui fixe un niveau ou une profondeur lève `std::invalid_argument`.
- Sur un domaine périodique dans au moins une direction et percé d'un trou, samurai n'applique aucune condition aux limites sur les côtés du trou dans les directions périodiques, alors que les blocs en appliqueraient : l'appel construit alors le maillage uniforme, et un découpage qui fixe un niveau ou une profondeur lève `std::invalid_argument`.

## Créer l'adaptation

Passez à `samurai::make_MRAdapt` le champ qui pilote l'adaptation :

```{literalinclude} snippet/adapt/mr_adapt.cpp
  :language: c++
  :start-at: auto MRadaptation
  :end-at: auto MRadaptation
  :dedent:
```

Créez-la une seule fois, avant la boucle en temps.
Elle conserve une référence vers le champ et alloue ses champs de travail (les détails et les marques) sur le même maillage.

Pour piloter l'adaptation avec plusieurs champs, passez-les tous : `samurai::make_MRAdapt(u, v)`.
Les champs doivent être définis sur le même maillage.
Une cellule est raffinée si le détail d'une composante quelconque de l'un de ces champs le demande, et déraffinée seulement si tous l'autorisent.

## Fixer le seuil

Décrivez le critère d'adaptation avec un objet `samurai::mra_config` et enchaînez les méthodes de réglage dont vous avez besoin :

```{literalinclude} snippet/adapt/mr_adapt.cpp
  :language: c++
  :start-at: auto mra_config
  :end-at: mra_config.epsilon
  :dedent:
```

| Méthode | Valeur par défaut | Effet |
| --- | --- | --- |
| `epsilon(double)` | `1e-4` | Seuil sur les détails. Une valeur plus petite conserve davantage de cellules fines. |
| `regularity(double)` | `1` | Régularité supposée de la solution. Une valeur plus grande élève le seuil de raffinement et donne un maillage plus grossier. |
| `relative_detail(bool)` | `false` | Divise les détails de chaque composante par le maximum de sa valeur absolue sur les cellules, pour qu'un seul seuil convienne à des composantes d'ordres de grandeur différents. |
| `max_iterations(std::size_t)` | illimité | Borne supérieure du nombre d'itérations d'un appel. La valeur 0 est refusée. |

```{definition} détail
:label: def-detail

Le détail d'une cellule est la différence entre sa valeur et la valeur prédite à partir de son parent.
```

```{diagram}
:figure: child_details

Les détails des deux enfants d'une cellule, en une dimension.
Le parent porte la moyenne de ses enfants ; la prédiction (en tirets) conserve cette moyenne, tout comme les valeurs réelles ([rouge]{.sm-red}), d'où $d_1 = -d_2$.
```

En notant $d$ la dimension et $L$ le niveau maximal, le seuil au niveau $\ell$ vaut $\epsilon_\ell = \epsilon / 2^{d(L - \ell)}$.
Les cellules de niveau $\ell$ sont fusionnées dans leur parent lorsque leurs détails valent au plus $\epsilon_\ell$ et que le détail du parent vaut au plus $2^{\text{regularity}} \, \epsilon_\ell$.
Une cellule est raffinée lorsque son détail dépasse $2^{\text{regularity} + d} \, \epsilon_\ell$.
{ref}`plate-adapt-1d` applique ces règles à la bosse de l'exemple en une dimension, avec les mêmes niveaux et le même `epsilon`.

```{plate} L'adaptation en une dimension
:figure: adapt_1d
:label: plate-adapt-1d

**Fig. 1.** La bosse $u(x) = \exp(-200 (x - 1/2)^2)$ sur $[0, 1)$, telle que le programme la définit : une marche par cellule adaptée, à la valeur de $u$ au centre de la cellule.
*a*, au sommet de la bosse, les cellules sont au niveau 7 ; leurs marches sont hachurées en [rouge]{.sm-red}.
*b*, là où $u$ est presque nul, les cellules restent au niveau 4, pour deux raisons.
Leurs propres détails sont minuscules, mais la prédiction de leur parent de niveau 3 lit un voisin qui contient la bosse : le détail du parent est donc trop grand pour qu'elles fusionnent.
De plus, une cellule de niveau 3 à cet endroit toucherait les cellules de niveau 5 voisines, à deux niveaux d'écart, ce que la graduation interdit.

**Fig. 2.** Le maillage adapté, une ligne par niveau, avec le nombre de cellules de chaque niveau : 64 cellules au lieu des 128 du niveau 7.
Le niveau 3 ne contient aucune cellule, et des cellules voisines diffèrent d'au plus un niveau.

**Fig. 3.** Le seuil de chaque niveau, $\epsilon_\ell = \epsilon / 2^{L - \ell}$ avec $d = 1$, $L = 7$ et $\epsilon = 10^{-3}$, en échelle logarithmique.
Il est divisé par deux à chaque niveau plus grossier : les cellules ne fusionnent donc en une cellule grossière que là où la solution est très régulière.
```

La planche est tracée à partir de la sortie de `mr_adapt_1d.cpp`, l'exemple en une dimension, qui affiche le seuil et les cellules de chaque niveau :

```{literalinclude} snippet/adapt/mr_adapt_1d_output.txt
  :language: text
```

Commencez avec la valeur par défaut de `epsilon`, puis diminuez-la si la solution n'est pas assez résolue, ou augmentez-la si le maillage conserve trop de cellules.
Avec `relative_detail(true)`, `epsilon` devient une tolérance relative.

## Adapter le maillage

Appelez l'adaptation avec la configuration :

```{literalinclude} snippet/adapt/mr_adapt.cpp
  :language: c++
  :start-after: // Adapt the mesh
  :end-before: std::cout << "After
  :dedent:
```

L'appel reconstruit le maillage et transfère le champ sur les nouvelles cellules.
Il répète le calcul des détails au plus `min(max_iterations, max_level - min_level)` fois, et s'arrête dès que le maillage ne change plus.
Si les niveaux minimal et maximal sont égaux, il rend la main sans modifier le maillage.

Passez après la configuration les autres champs qui doivent suivre le maillage sans piloter l'adaptation, comme `v` dans l'exemple.
Ils sont transférés sur le nouveau maillage avec la même prédiction que les champs pilotes.
Un champ que vous ne passez ni à `make_MRAdapt` ni à l'appel garde son ancienne taille : appelez `resize()` sur ce champ avant de le réutiliser, comme le font les démos pour le champ qui reçoit le pas de temps suivant.

Dans une boucle en temps, adaptez le maillage au début de chaque pas de temps, avant que le schéma ne lise la solution.
Le [tutoriel de prise en main](../tutorial/getting_started.md) et la démo `demos/FiniteVolume/advection_2d.cpp` suivent ce modèle.

### Adapter une fois par pas de temps

Itérer jusqu'au point fixe est nécessaire pour la condition initiale, mais pas dans une boucle en temps : une cellule raffinée reçoit des valeurs prédites à partir de son parent, si bien qu'une deuxième itération ne trouve aucun nouveau détail, et seul le pas de temps apporte une information nouvelle.
Adaptez d'abord à la condition initiale, puis appliquez `max_iterations(1)` à la même configuration avant la boucle en temps :

```c++
auto mra_config = samurai::mra_config().epsilon(1e-3);
MRadaptation(mra_config);       // initial condition: iterates to the fixed point
mra_config.max_iterations(1);   // time loop: one pass per step
while (t != Tf)
{
    MRadaptation(mra_config);
    // ...
}
```

Le maillage peut alors différer légèrement du maillage du point fixe, et une cellule gagne au plus un niveau par pas.
Il n'existe pas d'option de ligne de commande pour `max_iterations` : elle limiterait aussi l'adaptation initiale.

```{remark}
L'appel `MRadaptation(epsilon, regularity)` avec deux nombres est obsolète.
Utilisez plutôt un objet `samurai::mra_config`.
```

## Remplacer le seuil depuis la ligne de commande

Lorsque votre programme appelle `samurai::initialize(argc, argv)`, ces options remplacent les valeurs de `mra_config` à chaque appel de l'adaptation :

| Option | Remplace |
| --- | --- |
| `--mr-eps` | `epsilon` |
| `--mr-reg` | `regularity` |
| `--mr-rel-detail` | `relative_detail` (le met à `true`) |

La configuration que vous passez est modifiée en place : après le premier appel, elle contient les valeurs de la ligne de commande.
`--mr-rel-detail` ne peut qu'activer les détails relatifs ; en son absence, la valeur fixée dans le code est conservée.
Par exemple, `./mr_adapt --mr-eps 1e-4` adapte avec $\epsilon = 10^{-4}$, quelle que soit la valeur de `epsilon` dans le code.
Le [guide pratique sur les options](options.md) recense les autres options prédéfinies.

## Remplir les cellules fantômes après l'adaptation

Après une adaptation, et après toute modification d'un champ, les cellules fantômes du champ ne sont plus à jour.
Avant une boucle de votre cru qui lit les voisins d'une cellule, appelez `samurai::update_ghost_mr` sur les champs qu'elle lit :

```{literalinclude} snippet/adapt/mr_adapt.cpp
  :language: c++
  :start-at: samurai::update_ghost_mr
  :end-at: samurai::update_ghost_mr
  :dedent:
```

Cette fonction remplit les cellules fantômes à tous les niveaux : à partir des conditions aux limites hors du domaine, des images périodiques et des sous-domaines MPI voisins, par projection de champ sur les niveaux plus grossiers et par prédiction sur les niveaux plus fins.
`samurai::update_ghost_mr(u, v)` met à jour plusieurs champs en un seul appel.
Les schémas volumes finis (par exemple celui que renvoie `samurai::make_convection_upwind`) mettent eux-mêmes à jour les cellules fantômes de leur champ d'entrée lorsqu'elles sont périmées : vous n'avez donc pas besoin de l'appeler avant eux.

## Vérifier le résultat

Comptez les cellules de chaque niveau avant et après l'adaptation, avec `mesh.nb_cells(level, mesh_id_t::cells)`.
C'est ce que fait la fonction `print_cells_per_level` de l'exemple.
Lancez le programme :

```bash
./mr_adapt
```

```{literalinclude} snippet/adapt/mr_adapt_output.txt
  :language: text
```

Avant l'adaptation, les $128 \times 128$ cellules sont toutes au niveau 7.
Après, le maillage compte environ un dixième des cellules : le niveau 7 est conservé autour de la bosse, et les cellules deviennent plus grossières à mesure qu'on s'en éloigne.
Avec un seuil plus petit, le maillage conserve davantage de cellules fines :

```bash
./mr_adapt --mr-eps 1e-4
```

```{literalinclude} snippet/adapt/mr_adapt_eps_output.txt
  :language: text
  :start-at: After adaptation:
```

Si toutes les cellules restent au niveau maximal, le seuil est trop petit pour votre solution.
Pour voir où se trouve chaque niveau, sauvegardez le maillage avec l'option `--save-debug-fields` et colorez-le selon `levels` dans ParaView, comme l'explique le [guide pratique sur la sauvegarde](save.md).

## Si vous utilisez MPI

- L'adaptation est collective : tous les rangs doivent l'appeler.
- Avec `--load-balancing-at N`, l'adaptation redistribue aussi les cellules entre les rangs tous les `N` appels, à commencer par le premier. Consultez la {doc}`référence sur l'équilibrage de charge <../reference/load_balancing>`.

## Voir aussi

- [Guide pratique : créer un maillage samurai](mesh.md), pour la plage de niveaux et la graduation du maillage.
- [Guide pratique : définir des options dans samurai](options.md), pour les options de ligne de commande.
- Le [tutoriel de prise en main](../tutorial/getting_started.md) et le [tutoriel de réaction-diffusion](../tutorial/reaction_diffusion.md), qui adaptent le maillage à chaque pas de temps.
- Le [tutoriel sur la graduation](../tutorial/graduation.md), pour la contrainte que l'adaptation impose entre niveaux voisins.
