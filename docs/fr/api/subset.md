# Algèbre d'ensembles

Cette page documente l'algèbre d'ensembles de {{ project }} : la classe de base `samurai::SetBase`, les fonctions libres qui construisent des expressions ensemblistes (`union_`, `intersection`, `difference`, `translate`, `expand`, `contract`) et les classes d'expression que renvoient ces fonctions.
Une expression ensembliste est paresseuse : elle contient ses opérandes, et non des cellules, et ne produit des intervalles que lorsqu'on la parcourt avec `operator()`, `apply_op` ou `samurai::apply`.
Les opérandes sont des niveaux d'un tableau de cellules (`LevelCellArray`) ou d'autres expressions ensemblistes, et `on(level)` ramène le résultat à un niveau donné.
Toutes ces entités sont déclarées dans les en-têtes de `include/samurai/subset/`.
Pour un exemple guidé, consultez le {doc}`tutoriel sur l'application d'un opérateur sur sous-ensemble à une expression ensembliste <../tutorial/operator_on_subset>` ; pour une description illustrée de chaque opération, consultez la {doc}`référence de l'algèbre d'ensembles <../reference/subset>`.

## Classe de base

Toute expression ensembliste dérive de `samurai::SetBase`, qui fournit les membres communs à toutes : le niveau du résultat, le changement de niveau avec `on`, le parcours et la conversion en `LevelCellArray` avec `to_lca`.

```{doxygenclass} samurai::SetBase
:members:
:undoc-members:
```

## Opérations ensemblistes

`union_` prend un ou plusieurs ensembles ; `intersection` et `difference` en prennent au moins deux.
Le résultat de ces trois fonctions est au niveau le plus fin de leurs opérandes.

```{doxygenfunction} samurai::union_
```

```{doxygenfunction} samurai::intersection
```

```{doxygenfunction} samurai::difference
```

```{doxygenfunction} samurai::translate
```

`expand` élargit un ensemble d'une même largeur dans toutes les directions, d'une largeur par direction, ou d'une largeur dans les directions choisies :

```{doxygenfunction} samurai::expand(const Set &set, const typename Expansion<std::decay_t<decltype(self(set))>>::expansion_t &expansions)
```

```{doxygenfunction} samurai::expand(const Set &set, const typename Expansion<std::decay_t<decltype(self(set))>>::value_t &expansion)
```

```{doxygenfunction} samurai::expand(const Set &set, const typename Expansion<std::decay_t<decltype(self(set))>>::value_t &expansion, const typename Expansion<std::decay_t<decltype(self(set))>>::do_expansion_t &do_expansion)
```

```{doxygenfunction} samurai::contract(const SubsetOrLCA &set, std::size_t width)
```

```{doxygenfunction} samurai::contract(const SubsetOrLCA &set, std::size_t width, const std::array<bool, SubsetOrLCA::dim> &contract_directions)
```

## Parcours

`samurai::apply` parcourt une expression ensembliste et appelle une fonction sur chaque intervalle qu'elle produit selon x, avec l'intervalle et les indices selon les autres directions.
`SetBase::operator()` appelle `apply` sur l'expression elle-même, et `SetBase::apply_op` appelle chacune des fonctions qu'il reçoit avec le niveau, l'intervalle et les indices.

```{doxygenfunction} samurai::apply
```

## Classes d'expression

Les opérations ensemblistes renvoient les classes ci-dessous.
`union_`, `intersection` et `difference` renvoient un `NArySetOperator` étiqueté par un `SetOperator`, `translate` renvoie une `Translation`, `expand` une `Expansion` et `SetBase::on` une `Projection`.
`contract` renvoie l'intersection de copies translatées de l'ensemble, c'est-à-dire un `NArySetOperator` ; aucune fonction libre ne renvoie de `Contraction`.

```{doxygenenum} samurai::SetOperator
```

```{doxygenclass} samurai::NArySetOperator
```

```{doxygenclass} samurai::Translation
```

```{doxygenclass} samurai::Expansion
```

```{doxygenclass} samurai::Contraction
```

```{doxygenclass} samurai::Projection
```
