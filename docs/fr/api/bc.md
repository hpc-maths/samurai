# Conditions aux limites

Cette page documente les conditions aux limites de {{ project }} : les types `samurai::Dirichlet` et `samurai::Neumann`, la `samurai::PolynomialExtrapolation`, qui remplit les cellules fantômes extérieures qu'aucune condition aux limites n'atteint, et le contenu de `samurai/bc/bc.hpp`, qui regroupe `samurai::make_bc`, la classe de base `samurai::Bc`, les valeurs au bord et les régions du bord.
`make_bc<Type>(field, ...)` associe une condition aux limites à un champ et renvoie un pointeur vers celle-ci ; `->on(...)` la restreint ensuite à une région du bord.
Incluez `samurai/bc.hpp` pour disposer de l'ensemble.
Pour des exemples de chaque usage, consultez la {doc}`référence des conditions aux limites <../reference/bc>`.

## Types de conditions aux limites

| Type | Ordres | Taille du stencil |
| --- | --- | --- |
| `samurai::Dirichlet<order>` | 1 (par défaut) à 4 | `2 * order` |
| `samurai::Neumann<order>` | 1 (par défaut) | `2 * order` |
| `samurai::PolynomialExtrapolation<Field, stencil_size>` | - | 2, 4 ou 6 |

`Dirichlet` et `Neumann` se passent à `make_bc` comme argument template, par exemple `samurai::make_bc<samurai::Dirichlet<2>>(u, 0.)`.
Leur membre `impl_t` est la classe de condition aux limites que `make_bc` construit pour le champ.
`make_bc` lève `std::invalid_argument` lorsque la taille du stencil dépasse la taille de stencil maximale du maillage.

```{doxygenstruct} samurai::Dirichlet
:members:
:undoc-members:
```

```{doxygenstruct} samurai::Neumann
:members:
:undoc-members:
```

{{ project }} applique lui-même `PolynomialExtrapolation`, sans appel à `make_bc` : elle remplit les couches de cellules fantômes extérieures situées au-delà de celles que remplit la condition aux limites du champ, ainsi que les cellules fantômes extérieures aux coins du domaine.

```{doxygenstruct} samurai::PolynomialExtrapolation
:members:
```

## make_bc, valeurs et régions

La valeur d'une condition aux limites dépend des arguments passés à `make_bc` après le champ :

- aucun : la constante 0 sur chaque composante ;
- une valeur par composante du champ : une constante ;
- une fonction de la direction sortante, de la cellule de bord et du centre de la face de bord : une valeur qui varie le long du bord.

`Bc::on` accepte un ou plusieurs vecteurs de direction, une expression ensembliste, un prédicat sur les coordonnées des centres de faces, ou une région construite par `make_bc_region`.
Pour sélectionner les faces de bord d'après leurs coordonnées, passez un prédicat `func` qui renvoie `true` pour les centres de faces situés dans la région ; `->on(func)` équivaut à `->on(samurai::make_bc_region(mesh, func))`.

```{doxygenfile} bc.hpp
```
