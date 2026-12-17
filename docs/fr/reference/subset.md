<!-- markdownlint-disable-next-line MD041 -->
(AlgebraOfSet)=

# Algèbre d'ensembles

{{ project }} décrit les cellules d'un maillage comme des ensembles d'intervalles d'entiers, avec un tableau de cellules d'un niveau (level cell array) par niveau.
L'algèbre d'ensembles combine ces ensembles en expressions ensemblistes : unions, intersections, différences, translations, dilatations et contractions, à n'importe quel niveau.
Une expression ensembliste ne stocke aucune cellule.
Elle est évaluée de façon paresseuse : ses cellules ne sont produites que lors de son parcours.

Cette page présente les opérations de l'algèbre d'ensembles statique, dont les expressions sont des types C++ construits à la compilation, et celles de l'algèbre d'ensembles dynamique, dont les expressions sont construites à l'exécution.
Pour une introduction guidée, consultez le {doc}`tutoriel sur les opérateurs sur sous-ensemble <../tutorial/operator_on_subset>`.

## En-tête et opérandes

L'algèbre d'ensembles statique se trouve dans l'espace de noms `samurai`, dans l'en-tête `samurai/subset/node.hpp`.

L'opérande d'une opération ensembliste peut être :

| Opérande | Comment l'obtenir |
| --- | --- |
| un tableau de cellules d'un niveau | `ca[level]` pour un {cpp:class}`samurai::CellArray` `ca`, `mesh[mesh_id][level]` pour un maillage, ou n'importe quel {cpp:class}`samurai::LevelCellArray` |
| une boîte de cellules | `samurai::asBoxView(level, box)`, où `box` est une {cpp:class}`samurai::Box` de coordonnées entières au niveau `level` |
| une expression ensembliste | le résultat d'une autre opération ensembliste |

`samurai::self(set)` transforme n'importe quel opérande en expression ensembliste : il enveloppe un tableau de cellules d'un niveau dans une vue et renvoie une expression ensembliste telle quelle.
Les opérations ensemblistes l'appliquent à leurs arguments : `self` ne sert donc qu'à appeler une fonction membre, comme `on` ou `level`, directement sur un tableau de cellules d'un niveau : `self(mesh.domain()).on(level)`.

Une expression ensembliste stocke des références vers les tableaux de cellules d'un niveau et les boîtes à partir desquels elle est construite, et non des copies.
Ceux-ci doivent donc vivre plus longtemps que l'expression.

## Opérations ensemblistes

| Fonction | Résultat |
| --- | --- |
| `union_(a, ...)` | les cellules qui appartiennent à au moins un des ensembles ; prend un ensemble ou plus |
| `intersection(a, b, ...)` | les cellules qui appartiennent à tous les ensembles ; prend deux ensembles ou plus |
| `difference(a, b, ...)` | les cellules de `a` qui n'appartiennent à aucun des autres ensembles ; prend deux ensembles ou plus |
| `translate(a, t)` | les cellules de `a` décalées de `t` |
| `expand(a, width)` | les cellules situées à `width` cellules au plus d'une cellule de `a`, diagonales comprises |
| `expand(a, widths)` | idem, avec une largeur par direction |
| `expand(a, width, directions)` | idem, uniquement dans les directions où `directions` vaut `true` |
| `contract(a, width)` | les cellules de `a` dont les voisines situées à `width` cellules de part et d'autre, le long de chaque axe, appartiennent aussi à `a` |
| `contract(a, width, directions)` | idem, uniquement le long des directions où `directions` vaut `true` |

L'union s'appelle `union_` car `union` est un mot-clé du C++.

Le programme suivant combine deux ensembles 1D de niveau 0, $A = [0, 5) \cup [10, 13)$ et $B = [4, 8)$ :

```{literalinclude} snippet/set_algebra/set_algebra_boolean.cpp
  :language: c++
  :start-at: print("union_
  :end-at: print("difference(b, a)
  :dedent: 4
```

Il affiche :

```{literalinclude} snippet/set_algebra/set_algebra_boolean_output.txt
  :language: text
```

```{diagram}
:figure: boolean_operations

Les quatre résultats sur les cellules 0 à 13 du niveau 0, sous les deux opérandes.
```

Les arguments ont les types suivants, où `value_t` est le type entier des bornes des intervalles (`int` par défaut) et `dim` la dimension :

- `t` : `xt::xtensor_fixed<value_t, xt::xshape<dim>>`, le décalage en cellules selon $x$, $y$, $z$ ;
- `width` de `expand` : `value_t` ; `widths` : `std::array<value_t, dim>` ;
- `width` de `contract` : `std::size_t` ;
- `directions` : `std::array<bool, dim>`, indexé par direction ($x$ en premier).

Les largeurs et les décalages se comptent en cellules du niveau de l'opérande.
Pour les compter à un autre niveau, amenez d'abord l'opérande à ce niveau : `expand(a.on(level), width)`.

`expand` et `contract` ne sont pas des opérations inverses l'une de l'autre.
`expand` agrandit un ensemble d'un carré de rayon `width`, diagonales comprises.
`contract` ne vérifie que les `2 * dim` voisines le long des axes : une cellule est conservée même s'il lui manque une voisine diagonale.

Le programme suivant applique ces opérations à un ensemble 2D de cinq cellules en forme de croix :

```{literalinclude} snippet/set_algebra/set_algebra_expand_contract.cpp
  :language: c++
  :start-at: // A plus sign
  :end-at: print("translate
  :dedent: 4
```

Il affiche les intervalles de chaque résultat, ligne par ligne :

```{literalinclude} snippet/set_algebra/set_algebra_expand_contract_output.txt
  :language: text
```

```{plate} Dilatation, contraction et translation d'une croix
:figure: plus_sign_operations
:label: plate-plus

**Fig. 1.** L'opérande, une croix de cinq cellules de niveau 0 centrée en $(1, 2)$.

**Fig. 2.** `expand(plus, 1)` : toutes les cellules situées à une cellule au plus de la croix, diagonales comprises.
*b*, il manque un coin du carré de 5 sur 5, car il est à deux cellules de la croix.

**Fig. 3.** `expand(plus, 1, {false, true})` : idem, selon $y$ seulement.

**Fig. 4.** `contract(plus, 1)`.
*a*, la cellule centrale subsiste, bien que ses quatre voisines diagonales n'appartiennent pas à l'ensemble : `contract` ne vérifie que les voisines le long des axes.

**Fig. 5.** `translate(plus, {1, -1})` : une cellule vers la droite, une cellule vers le bas.

Sur les Fig. 2 à 5, les résultats sont hachurés en [rouge]{.sm-red}, sous le contour de la croix.
```

La cellule $(1, 2)$ subsiste après `contract(plus, 1)` bien que ses quatre voisines diagonales n'appartiennent pas à l'ensemble ({ref}`plate-plus`, Fig. 4).

## Niveau d'une expression ensembliste

Toute expression ensembliste a un niveau, renvoyé par `level()` :

- un tableau de cellules d'un niveau ou une boîte a son propre niveau ;
- `union_`, `intersection` et `difference` prennent le niveau le plus fin de leurs opérandes ; un opérande plus grossier est raffiné à ce niveau avant la comparaison ;
- `translate`, `expand` et `contract` conservent le niveau de leur opérande ;
- `a.on(level)` a pour niveau `level`.

### Projection d'ensemble avec `on`

```{definition} projection d'ensemble
:label: def-set-projection

`a.on(level)` amène l'expression ensembliste `a` au niveau `level` : c'est une projection d'ensemble.
```

Le niveau n'a pas besoin d'exister dans le maillage.

- Vers un niveau plus fin, chaque cellule devient $2^s$ cellules par direction, où $s$ est l'écart de niveaux : `[2,4)` au niveau 1 devient `[8,16)` au niveau 3.
- Vers un niveau plus grossier, une cellule grossière appartient au résultat dès que l'une de ses cellules fines y appartient : la projection d'ensemble arrondit vers l'extérieur. Le début d'un intervalle est divisé par $2^s$ et arrondi par défaut, la fin divisée par $2^s$ et arrondie par excès, si bien que `[3,6)` au niveau 2 devient `[1,3)` au niveau 1 et `[0,2)` au niveau 0.

```{diagram}
:figure: set_projection_rounding

L'intervalle $[3, 6)$ du niveau 2 et, en rouge, ses projections d'ensemble sur les niveaux 1 et 0, en vraie grandeur.
Les traits rouges pointillés marquent les bornes de $[3, 6)$.
Les cellules grossières hachurées ne contiennent qu'une partie de $[3, 6)$ mais appartiennent au résultat : le résultat couvre donc plus que $[3, 6)$.
```

Les opérandes sont comparés au niveau le plus fin de l'expression, et `on` s'applique au résultat.
Dans la figure suivante, le niveau 1 contient l'intervalle $[0, 4)$ et le niveau 0 l'intervalle $[1, 3)$ :

```{diagram}
:figure: set_projection

Le niveau 1 contient $[0, 4)$, le niveau 0 contient $[1, 3)$.
Leur intersection est calculée sur le niveau 1, puis amenée aux niveaux 0 et 3 par `on`.
```

Comparés sans projection d'ensemble, les deux intervalles donneraient l'intersection $[1, 3)$, ce qui est faux : la cellule 1 du niveau 0 recouvre les cellules 2 et 3 du niveau 1, et la cellule 2 du niveau 0 est hors du niveau 1.
Le programme suivant calcule l'intersection sur son niveau par défaut, puis sur les niveaux 0 et 3 :

```{literalinclude} snippet/set_algebra/set_algebra_levels.cpp
  :language: c++
  :start-at: auto set = samurai::intersection
  :end-at: });
  :dedent: 4
```

Il affiche :

```{literalinclude} snippet/set_algebra/set_algebra_levels_output.txt
  :language: text
```

L'intersection vaut $[2, 4)$ sur le niveau 1, le niveau le plus fin de ses opérandes.
Sur le niveau 0, c'est la cellule 1, et sur le niveau 3 les cellules 8 à 15.

## Parcours

Une expression ensembliste ne produit ses cellules que lors de son parcours.
Le parcours visite les intervalles selon $x$ par ordre croissant, ligne par ligne.
Chaque parcours alloue sa propre mémoire de travail : parcourir une expression ne la modifie donc pas.

| Appel | Effet |
| --- | --- |
| `a(func)` | appelle `func(interval, index)` pour chaque intervalle de `a` |
| `a.apply_op(op, ...)` | appelle `op(level, interval, index)` pour chaque intervalle de `a` et chaque `op`, dans l'ordre donné |
| `samurai::for_each_interval(a, func)` | appelle `func(level, interval, index)` pour chaque intervalle de `a` |

Les arguments passés aux fonctions de rappel sont :

- `level` : un `std::size_t`, le niveau de `a` (`a.level()`) ;
- `interval` : l'intervalle selon $x$, en cellules de ce niveau ;
- `index` : un `xt::xtensor_fixed<value_t, xt::xshape<dim - 1>>` contenant les coordonnées selon $y$ et $z$ ; il est vide en 1D.

Les intervalles d'une expression ensembliste décrivent des cellules, pas un stockage : leur champ `index` vaut 0.
Pour lire ou écrire un champ sur ces intervalles, indexez le champ par le niveau et l'intervalle : `u(level, interval, index...)`.

Les fonctions de rappel de `apply_op` sont des opérateurs sur sous-ensemble.
Un opérateur de champ construit avec `samurai::make_field_operator_function` a la bonne signature ; le {doc}`tutoriel sur les opérateurs sur sous-ensemble <../tutorial/operator_on_subset>` en écrit un qui fonctionne en 1D, 2D et 3D.

## Requêtes

| Membre | Résultat |
| --- | --- |
| `level()` | le niveau de l'expression ensembliste |
| `exist()` | `false` lorsque l'expression ensembliste est vide de façon connue sans la parcourir |
| `empty()` | `true` lorsque l'expression ensembliste ne contient aucune cellule |
| `to_lca()` | un {cpp:class}`samurai::LevelCellArray` au niveau `level()` contenant les cellules de l'expression ensembliste |
| `to_lca(origin_point, scaling_factor)` | idem, avec le point d'origine et le facteur d'échelle donnés |
| `on(level)` | l'expression ensembliste amenée au niveau `level` |

`exist()` est un test peu coûteux et conservatif.
Il renvoie `false` pour un tableau de cellules d'un niveau vide ou une boîte invalide, se propage à travers `translate`, `expand`, `contract` et `on`, et combine les opérandes d'une opération n-aire : `union_` existe dès qu'un opérande existe, `intersection` lorsque tous existent, `difference` lorsque son premier opérande existe.
`exist()` peut renvoyer `true` pour une expression ensembliste vide : l'intersection de deux ensembles non vides disjoints existe, mais elle est vide.
Un parcours ne commence que si `exist()` vaut `true`.

`empty()` donne la réponse exacte.
Pour `union_`, `intersection`, `difference` et `contract`, il parcourt l'expression ensembliste jusqu'à trouver un premier intervalle.

`to_lca()` parcourt l'expression ensembliste une fois et stocke le résultat.
Utilisez-le lorsqu'une expression ensembliste est parcourue de nombreuses fois, ou lorsqu'elle doit vivre plus longtemps que les tableaux de cellules d'un niveau à partir desquels elle est construite.

## Algèbre d'ensembles dynamique

L'algèbre d'ensembles statique encode la forme d'une expression dans son type C++ : le nombre d'opérandes d'une union, par exemple, est fixé à la compilation.
L'algèbre d'ensembles dynamique construit les mêmes expressions à l'exécution.
Utilisez-la lorsque la structure d'une expression dépend de données connues à l'exécution, comme une liste d'opérandes dont la longueur n'est connue qu'à l'exécution, ou pour exposer l'algèbre d'ensembles à des bindings vers d'autres langages.

Elle se trouve dans l'en-tête `samurai/subset/dynamic/dynamic.hpp`.
Une expression ensembliste dynamique a pour type `samurai::DynamicSet<dim, TInterval>`, où `TInterval` est le type d'intervalle des tableaux de cellules d'un niveau, par exemple `samurai::LevelCellArray<dim>::interval_t`.

### Opérations

Les opérations sont des fonctions libres de l'espace de noms `samurai::dyn`.
Elles reprennent les opérations statiques et renvoient un `DynamicSet`.

| Fonction | Résultat |
| --- | --- |
| `dyn::self(lca)` | les cellules du tableau de cellules d'un niveau `lca` |
| `dyn::box(level, box)` | les cellules de la boîte `box` au niveau `level` |
| `dyn::union_(sets)`, `dyn::union_(a, ...)` | union d'un `std::vector<DynamicSet>` ou d'arguments `DynamicSet` |
| `dyn::intersection(sets)`, `dyn::intersection(a, b, ...)` | intersection, de deux ensembles ou plus |
| `dyn::difference(sets)`, `dyn::difference(a, b, ...)` | les cellules du premier ensemble qui n'appartiennent à aucun des autres, deux ensembles ou plus |
| `dyn::translate(a, t)` | `a` décalé de `t` |
| `dyn::expand(a, width)` | `a` dilaté de `width` cellules (un `int`) dans toutes les directions |
| `dyn::contract(a, width)`, `dyn::contract(a, width, directions)` | `a` contracté de `width` cellules, dans toutes les directions ou dans celles indiquées |
| `dyn::on(a, level)` | `a` amené au niveau `level` ; équivaut à `a.on(level)` |

`dyn::self` et `dyn::box` stockent un pointeur vers leur argument : le tableau de cellules d'un niveau ou la boîte doit vivre plus longtemps que l'expression.
`dyn::expand` n'a pas de variante par direction.

### Membres de `DynamicSet`

| Membre | Résultat |
| --- | --- |
| `level()` | le niveau de l'expression ensembliste |
| `on(level)` | l'expression ensembliste amenée au niveau `level` |
| `operator()(func)` | parcours : appelle `func(interval, index)` pour chaque intervalle |
| `to_lca()` | un {cpp:class}`samurai::LevelCellArray` contenant les cellules |
| `clone()` | une copie profonde dotée de sa propre mémoire de travail pour le parcours |
| `ptr()` | le `std::shared_ptr<samurai::ISet<dim, TInterval>>` sous-jacent |

`DynamicSet` n'a pas de membre `apply_op`, `exist()` ni `empty()`.
`samurai::as_static_set(set.ptr())` enveloppe une expression ensembliste dynamique dans une expression statique : le résultat accepte toutes les opérations et tous les membres statiques, y compris `apply_op`, et peut servir d'opérande à une opération ensembliste statique.
`set.ptr()->exist()` et `set.ptr()->empty()` donnent directement les deux requêtes.

### Threads

Un `DynamicSet` est une poignée : le copier partage l'expression et la mémoire de travail utilisée par son parcours.
Deux threads ne doivent pas parcourir en même temps la même expression, ni deux copies de celle-ci.
Donnez à chaque thread son propre `clone()`.

Le programme suivant construit l'union d'une liste de tableaux de cellules d'un niveau dont la longueur n'est connue qu'à l'exécution, l'amène au niveau 1 et la parcourt depuis deux threads :

```{literalinclude} snippet/set_algebra/set_algebra_dynamic.cpp
  :language: c++
  :start-at: // The number of operands
  :end-at: thread.join();
  :dedent: 4
```

Chaque thread obtient les mêmes intervalles :

```{literalinclude} snippet/set_algebra/set_algebra_dynamic_output.txt
  :language: text
```

## Voir aussi

- Le {doc}`tutoriel sur les opérateurs sur sous-ensemble <../tutorial/operator_on_subset>` utilise des intersections, des contractions, `on` et `apply_op` pour calculer une projection de champ d'un niveau vers un autre.
- Le {doc}`tutoriel sur les intervalles <../tutorial/interval>` montre comment un tableau de cellules d'un niveau stocke ses intervalles.
- Le {doc}`guide pratique sur les boucles <../howto/loop>` parcourt les intervalles et les cellules d'une expression ensembliste.
