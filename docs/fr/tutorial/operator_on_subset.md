# Appliquer un opérateur sur sous-ensemble à une expression ensembliste

Les algorithmes de maillage adaptatif ne calculent souvent que sur une partie du maillage : les cellules fantômes à mettre à jour, les cellules du niveau $l$ qui reçoivent la projection de champ du niveau $l + 1$, etc.
{{ project }} décrit ces parties par des expressions ensemblistes, construites à partir d'intervalles au moyen d'une algèbre d'ensembles.

Dans ce tutoriel, nous construisons un maillage 1D à deux niveaux, nous cherchons où les niveaux se recouvrent et nous calculons la projection de champ d'un champ du niveau fin vers le niveau grossier.
En chemin, nous rencontrons les opérations ensemblistes, la méthode `on` qui choisit le niveau du résultat, la contraction et les opérateurs sur sous-ensemble valables en toute dimension.

## Avant de commencer

Le code de ce tutoriel est la démo [`demos/tutorial/set_operator.cpp`](https://github.com/hpc-maths/samurai/blob/main/demos/tutorial/set_operator.cpp).
Pour l'exécuter, configurez {{ project }} depuis les sources comme indiqué dans le [guide d'installation](../howto/installation.md#build-from-source), puis compilez et lancez la démo depuis le répertoire de compilation :

```bash
cmake --build build --target tutorial-set-operator
./build/demos/tutorial/tutorial-set-operator
```

Nous supposons que vous savez comment un maillage est stocké sous forme d'intervalles ; voir le {doc}`tutoriel sur les intervalles <interval>`.

## Intervalles

Un {cpp:class}`samurai::CellArray` stocke les cellules de plusieurs niveaux, avec un tableau de cellules d'un niveau (level cell array) par niveau.
Chaque tableau de cellules d'un niveau est stocké sous forme de tableaux d'intervalles, un tableau par direction.

Nous construisons un maillage à deux niveaux : nous ajoutons des intervalles à une {cpp:class}`samurai::CellList`, puis nous la convertissons en {cpp:class}`samurai::CellArray` :

```{literalinclude} ../../../demos/tutorial/set_operator.cpp
  :language: c++
  :start-at: constexpr std::size_t dim = 1;
  :end-at: ca = {cl, true};
  :dedent: 4
```

Le niveau 0 contient les cellules 0 à 9.
Le niveau 1 contient deux intervalles, les cellules 2 à 5 et les cellules 11 à 14.
Un intervalle `{start, end}` contient `start` mais pas `end`.
Le second argument de la conversion, `true`, calcule l'emplacement où les valeurs de chaque intervalle sont stockées dans un champ.

```{diagram}
:figure: two_level_mesh

Le niveau 1 contient `[2, 6)` et `[11, 15)`, le niveau 0 contient `[0, 10)`, tous deux à leur taille réelle : une cellule du niveau 0 recouvre deux cellules du niveau 1.
```

La démo affiche le maillage :

```{literalinclude} ../../../demos/tutorial/set_operator.cpp
  :language: c++
  :start-at: std::cout << ca
  :end-at: std::cout << ca
  :dedent: 4
```

La sortie est :

```{literalinclude} ../../../demos/tutorial/set_operator_output.txt
  :language: text
  :end-before: intersection found
```

Chaque intervalle s'affiche sous la forme `[start,end)@index:step`.
`index` est le décalage qui donne la position d'une cellule dans le stockage du champ : la cellule `i` de l'intervalle `[2,6)@8:1` est stockée à la position `8 + i`, si bien que les cellules 2 à 5 du niveau 1 suivent immédiatement les 10 cellules du niveau 0.
`step` est le pas entre les cellules de l'intervalle.

## Algèbre d'ensembles

Cherchons maintenant les cellules où les deux niveaux se recouvrent.
{{ project }} fournit les opérations ensemblistes suivantes, toutes dans l'espace de noms `samurai` :

| Fonction | Résultat |
| --- | --- |
| `samurai::intersection(a, b, ...)` | les cellules qui appartiennent à tous les ensembles |
| `samurai::union_(a, b, ...)` | les cellules qui appartiennent à au moins un ensemble |
| `samurai::difference(a, b, ...)` | les cellules de `a` qui n'appartiennent à aucun des autres ensembles |
| `samurai::translate(a, t)` | les cellules de `a` translatées du vecteur `t` |
| `samurai::contract(a, width)` | les cellules de `a` dont les voisines situées à `width` cellules de part et d'autre, dans chaque direction, appartiennent aussi à `a` |
| `samurai::expand(a, width)` | les cellules de `a`, étendues de `width` cellules de part et d'autre dans chaque direction |

Les arguments peuvent être des tableaux de cellules d'un niveau, comme `ca[0]`, ou le résultat d'une autre opération ensembliste.
L'union s'appelle `union_` parce que `union` est un mot-clé du C++.

### Intersection

Calculons l'intersection des deux niveaux :

```{literalinclude} ../../../demos/tutorial/set_operator.cpp
  :language: c++
  :start-at: auto subset = samurai::intersection(ca[0], ca[1]);
  :end-at: });
  :dedent: 4
```

`samurai::intersection` ne calcule encore rien : elle renvoie une expression ensembliste, qui décrit l'ensemble sans en stocker les cellules.
Appeler l'expression ensembliste avec une fonction déclenche son parcours : la fonction est appelée une fois par intervalle du résultat.
La fonction prend deux paramètres : l'intervalle selon $x$ et un tableau de taille `dim - 1` contenant les indices dans les autres directions.
En 1D, ce tableau est vide ; nous laissons donc le second paramètre sans nom.

La sortie est :

```{literalinclude} ../../../demos/tutorial/set_operator_output.txt
  :language: text
  :start-at: intersection found in [2,6)
  :end-at: intersection found in [11,15)
```

Le résultat est calculé sur le niveau 1.
Par défaut, une expression ensembliste est calculée sur le niveau le plus fin parmi ses ensembles, ici le niveau 1.
L'index vaut ici 0 : les intervalles de cette expression ensembliste décrivent des cellules, et non des positions dans un champ.

### Choisir le niveau du résultat

La méthode `on(level)` d'une expression ensembliste donne le résultat sur un autre niveau : c'est une {ref}`projection d'ensemble <def-set-projection>`.
Pour obtenir l'intersection sur le niveau 0 :

```{literalinclude} ../../../demos/tutorial/set_operator.cpp
  :language: c++
  :start-at: subset.on(0)(
  :end-at: });
  :dedent: 4
```

La sortie est :

```{literalinclude} ../../../demos/tutorial/set_operator_output.txt
  :language: text
  :start-at: intersection found in [1,3)
  :end-at: intersection found in [5,8)
```

Une cellule du niveau 0 appartient au résultat dès qu'elle recouvre l'intersection.
Les cellules 5 et 7 du niveau 0 recouvrent les cellules fines 11 et 14 ; elles font donc partie du résultat, bien qu'une seule de leurs deux cellules fines existe.

Le niveau n'a pas besoin d'exister dans le maillage.
Voici l'intersection sur le niveau 3 :

```{literalinclude} ../../../demos/tutorial/set_operator.cpp
  :language: c++
  :start-at: subset.on(3)(
  :end-at: });
  :dedent: 4
```

La sortie est :

```{literalinclude} ../../../demos/tutorial/set_operator_output.txt
  :language: text
  :start-at: intersection found in [8,24)
  :end-at: intersection found in [44,60)
```

### Différence

Les autres opérations ensemblistes fonctionnent de la même manière.
La différence entre le niveau 0 et le niveau 1 :

```{literalinclude} ../../../demos/tutorial/set_operator.cpp
  :language: c++
  :start-at: auto subset_d
  :end-at: });
  :dedent: 4
```

donne, sur le niveau 1 :

```{literalinclude} ../../../demos/tutorial/set_operator_output.txt
  :language: text
  :start-at: difference found in [0,2)
  :end-at: difference found in [15,20)
```

## Projection de champ sur une expression ensembliste

Créons maintenant un champ sur le maillage et servons-nous d'une expression ensembliste pour calculer une projection de champ sur une partie de celui-ci.

### Créer le champ

Nous créons un champ scalaire `u` avec {cpp:func}`samurai::make_scalar_field`, nous l'initialisons à zéro, puis nous stockons dans chaque cellule du niveau 1 son indice selon $x$ :

```{literalinclude} ../../../demos/tutorial/set_operator.cpp
  :language: c++
  :start-at: auto u = samurai::make_scalar_field
  :end-at: });
  :dedent: 4
```

`make_scalar_field<double>` crée un champ comportant une valeur `double` par cellule.
`samurai::for_each_cell` parcourt toutes les cellules du niveau 1, et `cell.indices[0]` est l'indice de la cellule selon $x$.

### Projection de champ sur l'intersection

La projection de champ affecte à une cellule grossière du niveau 0 la moyenne des valeurs de ses deux cellules fines du niveau 1.
La cellule grossière `i` recouvre les cellules fines `2 * i` et `2 * i + 1`.
Seules les cellules grossières dont les deux cellules fines existent peuvent être calculées : les cellules 1, 2 et 6.
La {ref}`plate-subset-projection` suit le calcul, de l'intersection jusqu'aux valeurs du champ.

```{plate} De l'intersection à la projection de champ
:figure: subset_projection
:label: plate-subset-projection

**Fig. 1.** La tentative.
`intersection(ca[0], ca[1])` est calculée sur le niveau 1, où elle vaut `[2, 6)` et `[11, 15)`.
Sa projection d'ensemble `.on(0)` vaut `[1, 3)` et `[5, 8)` sur le niveau 0.
*a*, les cellules 5 et 7, hachurées en [rouge]{.sm-red}, recouvrent l'intersection ; la projection d'ensemble les conserve donc, alors qu'une seule de leurs deux cellules fines existe.
*b*, leurs autres cellules fines, 10 et 15, tracées en pointillés, n'appartiennent pas au niveau 1.
Lire `u(1, 2 * i)` et `u(1, 2 * i + 1)` sur `[5, 8)` les demande, et le programme s'arrête sur une `std::out_of_range`.

**Fig. 2.** Après contraction.
`contract(ca[1], 1)` vaut `[3, 5)` et `[12, 14)`, à l'intérieur du contour épais du niveau 1.
Son intersection avec le niveau 0, ramenée au niveau 0 par `.on(0)`, vaut `[1, 3)` et `[6, 7)`.
*c*, la contraction retire une cellule à chaque extrémité de chaque intervalle, par exemple la cellule 14.

**Fig. 3.** Le champ `u` après la projection de champ.
Chaque cellule [rouge]{.sm-red} du niveau 0 contient la moyenne de ses deux cellules fines : 2.5, 4.5 et 12.5.
Les autres cellules du niveau 0 gardent la valeur 0, et le niveau 1 ne change pas.
```

Une première tentative utilise l'intersection sur le niveau 0 de la section précédente ({ref}`plate-subset-projection`, Fig. 1).
Ce code ne figure pas dans la démo, mais dans le programme [`field_projection_attempt.cpp`](https://github.com/hpc-maths/samurai/blob/main/docs/source/tutorial/snippet/set_operator/field_projection_attempt.cpp), qui construit le même maillage et le même champ :

```{literalinclude} snippet/set_operator/field_projection_attempt.cpp
  :language: c++
  :start-at: auto set = samurai::intersection
  :end-at: });
  :dedent: 8
```

`u(level, i)` donne les valeurs de `u` sur l'intervalle `i` d'un niveau.
Les deux membres de l'affectation sont sur des niveaux différents et ne se chevauchent donc pas : `xt::noalias` indique à xtensor d'écrire dans `u(0, i)` sans passer par un temporaire.
`2 * i` est l'intervalle des cellules fines paires, de pas 2, et `2 * i + 1` celui des cellules fines impaires.

Le premier intervalle de l'expression ensembliste, `[1,3)`, fonctionne.
Le second, `[5,8)`, contient les cellules grossières 5 et 7, dont les cellules fines 10 et 15 n'existent pas.
Leur lecture lève une exception `std::out_of_range`, qui arrête tout programme qui ne l'intercepte pas.
Le programme l'intercepte et affiche l'intervalle du niveau 0 qu'il était en train de calculer :

```{literalinclude} snippet/set_operator/field_projection_attempt_output.txt
  :language: text
```

Le message de l'exception indique l'intervalle du niveau 1 que la lecture n'a pas trouvé.
Le C++ ne fixe pas l'ordre d'évaluation de `u(1, 2 * i)` et `u(1, 2 * i + 1)` ; la lecture qui échoue, et donc le message, dépendent du compilateur et de la cible.

### Contraction

Pour ne garder que les cellules grossières dont les deux cellules fines existent, nous contractons le niveau 1 avant l'intersection.
`samurai::contract(ca[1], 1)` retire une cellule à chaque extrémité de chaque intervalle du niveau 1, ce qui donne `[3,5)` et `[12,14)` :

```{literalinclude} ../../../demos/tutorial/set_operator.cpp
  :language: c++
  :start-at: auto subset1
  :end-at: });
  :dedent: 4
```

Sur le niveau 0, cette expression ensembliste vaut `[1,3)` et `[6,7)` : les cellules 1, 2 et 6 ({ref}`plate-subset-projection`, Fig. 2).
Après la projection de champ, les cellules 1, 2 et 6 du niveau 0 contiennent 2.5, 4.5 et 12.5, les autres cellules du niveau 0 contiennent 0, et le niveau 1 ne change pas (Fig. 3).
La démo affiche le champ avec `std::cout << u`, qui donne une ligne par cellule avec son niveau, son centre, son index et sa valeur :

```{literalinclude} ../../../demos/tutorial/set_operator_output.txt
  :language: text
  :start-at: Field u
  :end-at: index: 17, value: 14
```

Une cellule grossière qui subsiste après la contraction possède toujours ses deux cellules fines.
La contraction peut aussi retirer une cellule grossière dont les deux cellules fines existent : un intervalle du niveau 1 d'exactement deux cellules, comme `[4,6)`, disparaît lorsqu'on le contracte de 1.

## Un opérateur sur sous-ensemble pour toutes les dimensions

La projection de champ ci-dessus est écrite pour le cas 1D.
En 2D, une cellule grossière a 4 cellules fines, et 8 en 3D.
Un opérateur sur sous-ensemble est un noyau que `apply_op` applique sur chaque intervalle d'une expression ensembliste.
Nous en écrivons un qui fonctionne en 1D, 2D et 3D, avec un `operator()` par dimension :

```{literalinclude} ../../../demos/tutorial/set_operator.cpp
  :language: c++
  :start-at: template <std::size_t dim, class TInterval>
  :end-before: // Checks my_projection in 2D and 3D
```

Ce code se compose des éléments suivants :

- `samurai::field_operator_base<dim, TInterval>` contient la position où l'opérateur sur sous-ensemble est appliqué : le niveau `level`, l'intervalle `i` selon $x$ et les indices `j` et `k` dans les autres directions.
- `INIT_OPERATOR(my_projection_op)` déclare les constructeurs et rend `level`, `i`, `j` et `k` utilisables dans la classe. Cette macro exige que les paramètres template s'appellent `dim` et `TInterval`.
- Le premier paramètre de chaque `operator()`, `samurai::Dim<1>`, `samurai::Dim<2>` ou `samurai::Dim<3>`, sélectionne à la compilation la version correspondant à la dimension du maillage.
- `my_projection(u)` lie l'opérateur sur sous-ensemble au champ `u` avec `samurai::make_field_operator_function`.

Nous appliquons l'opérateur sur sous-ensemble à l'expression ensembliste contractée avec `apply_op` :

```{literalinclude} ../../../demos/tutorial/set_operator.cpp
  :language: c++
  :start-at: subset1.on(0).apply_op
  :end-at: subset1.on(0).apply_op
  :dedent: 4
```

`apply_op` appelle l'opérateur sur sous-ensemble une fois par intervalle de l'expression ensembliste, sur le niveau de l'expression ensembliste, ici le niveau 0.
Il donne les mêmes valeurs que la lambda de la section précédente.
`apply_op` accepte plusieurs opérateurs sur sous-ensemble et les applique tous sur chaque intervalle.

Pour vérifier les versions 2D et 3D, la démo construit un maillage comportant une cellule au niveau 0 et ses $2^d$ cellules fines au niveau 1, en dimension $d = 2$ et $d = 3$.
Les cellules fines contiennent les valeurs 1 à $2^d$ ; la projection de champ doit donc donner leur moyenne, $(2^d + 1) / 2$ :

```{literalinclude} ../../../demos/tutorial/set_operator.cpp
  :language: c++
  :start-at: samurai::intersection(ca[0], ca[1]).on(0).apply_op
  :end-at: samurai::intersection(ca[0], ca[1]).on(0).apply_op
  :dedent: 4
```

La sortie est :

```{literalinclude} ../../../demos/tutorial/set_operator_output.txt
  :language: text
  :start-at: 2D:
```

## Ce que nous avons construit

Nous avons construit un maillage à deux niveaux, trouvé où ils se recouvrent avec `samurai::intersection`, choisi le niveau du résultat avec `on`, et utilisé `samurai::contract` pour ne garder que les cellules grossières qui peuvent recevoir une projection de champ.
Nous avons ensuite écrit la projection de champ sous la forme d'un opérateur sur sous-ensemble valable en 1D, 2D et 3D, et l'avons appliquée avec `apply_op`.

## Pour aller plus loin

- {ref}`AlgebraOfSet` liste les opérations ensemblistes et explique comment {{ project }} parcourt une expression ensembliste.
- Les {doc}`tutoriels sur la graduation <graduation>` utilisent des expressions ensemblistes pour trouver les cellules qui rompent la graduation d'un maillage.
