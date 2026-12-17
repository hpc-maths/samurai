# Algèbre d'ensembles dynamique

Cette page documente l'algèbre d'ensembles dynamique de {{ project }} : le descripteur `samurai::DynamicSet` et les fonctions de l'espace de noms `samurai::dyn` qui le construisent.
L'algèbre d'ensembles statique de {doc}`subset` fixe la forme d'une expression dans son type C++ ; l'algèbre dynamique construit les mêmes expressions à l'exécution, par exemple l'union d'opérandes dont le nombre n'est connu qu'à l'exécution.
Un `DynamicSet<dim, TInterval>` est un descripteur d'une expression construite à l'exécution, où `TInterval` est le type d'intervalle des tableaux de cellules d'un niveau (level cell array), par exemple `samurai::LevelCellArray<dim>::interval_t`.
Incluez `samurai/subset/dynamic/dynamic.hpp` pour disposer de l'ensemble de ces outils.
Les opérations, leurs limites et un exemple avec des threads sont présentés dans la section « Algèbre d'ensembles dynamique » de la {doc}`référence de l'algèbre d'ensembles <../reference/subset>`.

## Descripteur

`DynamicSet` reprend une partie de l'interface statique : `level()`, `on(level)`, le parcours `operator()(func)` et `to_lca()`.
Il ne possède pas de membre `apply_op`, `exist()` ou `empty()` : appelez-les sur `as_static_set(set.ptr())` ou sur `set.ptr()`.
Une copie d'un `DynamicSet` partage l'expression et la mémoire de travail de son parcours : deux threads ne doivent donc pas parcourir la même expression en même temps, et chaque thread doit recevoir son propre `clone()`.

```{doxygenclass} samurai::DynamicSet
:members:
:undoc-members:
```

## Opérations

Les fonctions de `samurai::dyn` reprennent les fonctions statiques et renvoient un `DynamicSet` :

| Fonction | Résultat |
| --- | --- |
| `self(lca)` | les cellules du tableau de cellules d'un niveau `lca` |
| `box(level, box)` | les cellules de `box` au niveau `level` |
| `union_(sets)`, `union_(a, ...)` | l'union d'un `std::vector<DynamicSet>` ou d'arguments `DynamicSet` |
| `intersection(sets)`, `intersection(a, b, ...)` | l'intersection d'au moins deux ensembles |
| `difference(sets)`, `difference(a, b, ...)` | les cellules du premier ensemble qui n'appartiennent à aucun des autres, avec au moins deux ensembles |
| `translate(set, t)` | `set` translaté de `t` |
| `expand(set, width)` | `set` élargi de `width` cellules dans toutes les directions |
| `contract(set, width)`, `contract(set, width, directions)` | `set` contracté de `width` cellules, dans toutes les directions ou dans celles qui sont sélectionnées |
| `on(set, level)` | `set` ramené au niveau `level`, comme `set.on(level)` |

`self` et `box` conservent un pointeur vers leur argument : le tableau de cellules d'un niveau ou la boîte doit survivre à l'expression.
Les surcharges variadiques prennent des opérandes du même type `DynamicSet` et en construisent le `std::vector` passé à la surcharge correspondante.

```{doxygennamespace} samurai::dyn
:content-only:
:members:
:undoc-members:
```

## Interface d'exécution

Un `DynamicSet` pointe vers un `samurai::ISet`, l'interface abstraite qu'implémente chaque nœud d'une expression construite à l'exécution, et `ptr()` renvoie ce pointeur.
`as_static_set` enveloppe un `ISet` dans un `samurai::DynamicSetAdaptor`, qui dérive de {cpp:class}`samurai::SetBase` : le résultat accepte toutes les opérations et tous les membres statiques, et peut servir d'opérande dans une expression ensembliste statique.

```{doxygenclass} samurai::ISet
:members:
:undoc-members:
```

```{doxygenfunction} samurai::as_static_set
```

```{doxygenclass} samurai::DynamicSetAdaptor
```
