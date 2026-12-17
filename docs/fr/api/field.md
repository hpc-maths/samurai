# Champs

Cette page documente les champs de {{ project }} : `samurai::ScalarField`, qui stocke une valeur par cellule, `samurai::VectorField`, qui stocke un nombre fixe de composantes par cellule, ainsi que les fonctions `samurai::make_scalar_field` et `samurai::make_vector_field` qui les créent.
Un champ est dimensionné sur l'identifiant de maillage (mesh id) `reference` de son maillage : il contient donc une valeur pour chaque cellule réelle et chaque cellule fantôme.
Incluez `samurai/field.hpp` pour disposer de l'ensemble.
Pour savoir comment créer et initialiser un champ, consultez le {doc}`guide pratique sur les champs <../howto/field>`.

## Créer un champ

Chaque fonction prend un nom et un maillage, suivis d'un initialiseur facultatif :

- rien : les valeurs sont allouées mais pas initialisées ;
- une valeur : toutes les valeurs du champ, cellules fantômes comprises, la reçoivent ;
- une fonction des coordonnées du centre de la cellule : chaque cellule réelle reçoit la valeur de la fonction en son centre, et les cellules fantômes sont mises à 0 ;
- une fonction et un objet `samurai::GaussLegendre<degree>` : chaque cellule réelle reçoit la moyenne de la fonction sur la cellule, et les cellules fantômes sont mises à 0.

Le type des valeurs est `double` par défaut.
`make_vector_field` prend le nombre de composantes comme argument template, après le type des valeurs si vous le précisez : `make_vector_field<double, 3>("v", mesh)` et `make_vector_field<3>("v", mesh)` construisent le même champ.

### Champs scalaires

```{doxygenfile} scalar_field.hpp
:sections: innernamespace func
```

### Champs vectoriels

```{doxygenfile} vector_field.hpp
:sections: innernamespace func
```

## Classes de champs

`samurai::ScalarField<mesh_t, value_t>` et `samurai::VectorField<mesh_t, value_t, n_comp>` ont la même interface.
L'essentiel provient de classes de base de l'espace de noms `samurai::detail`, que cette référence n'affiche pas :

| Membre | Effet |
| --- | --- |
| `name()` | Le nom donné à la construction ; `samurai::save` écrit le champ sous ce nom. |
| `mesh()` | Le maillage sur lequel le champ est défini. |
| `field[cell]` | La valeur d'une cellule ; pour un champ vectoriel, une vue sur ses `n_comp` composantes. |
| `field(level, interval, index...)` | Les valeurs d'un intervalle de cellules à un niveau donné, pour les coordonnées restantes `index...`. |
| `field(item, level, interval, index...)` | Champ vectoriel uniquement : la composante `item` sur un intervalle de cellules. |
| `fill(value)` | Affecte toutes les valeurs, cellules fantômes comprises. |
| `resize()` | Redimensionne le stockage au nombre de cellules du maillage, après une modification du maillage. |
| `array()` | Le conteneur qui stocke les valeurs. |
| `ghosts_updated()` | Indique si les cellules fantômes contiennent des valeurs à jour ; `fill` et `resize` le mettent à `false`. |
| `get_bc()` | Les conditions aux limites attachées par `samurai::make_bc`. |

`samurai::swap(u1, u2)` échange les valeurs de deux champs, ainsi que leurs indicateurs `ghosts_updated()`, sans copier les valeurs.
Pour les conditions aux limites, consultez l'{doc}`API des conditions aux limites <bc>`.

## Concepts de champ scalaire et de champ vectoriel

`samurai::scalar_field<T>` et `samurai::vector_field<T>` distinguent les deux dispositions à la compilation.
Incluez `samurai/field/concepts.hpp`, ou `samurai/field.hpp`, pour en disposer.

- `scalar_field<T>` est satisfait par un `ScalarField` : une valeur par cellule, sans axe de composantes.
- `vector_field<T>` est satisfait par un `VectorField`, quel que soit son nombre de composantes : un `VectorField<mesh_t, value_t, 1>` est un champ vectoriel, pas un champ scalaire.
- Les deux ignorent les références et les qualificatifs cv : `scalar_field<const F&>` équivaut donc à `scalar_field<F>`.
- Les deux lisent le membre `static constexpr bool is_scalar` du type.
  Les autres types analogues à des champs qui le déclarent, comme les grandeurs passées à `samurai::save`, les satisfont aussi.
  Un type dépourvu de ce membre, ou dont le membre n'est pas un `bool` constant, ne satisfait ni l'un ni l'autre.

Ils permettent de choisir un chemin de code selon la disposition, par exemple dans une fonction qui accepte l'un ou l'autre type de champ :

```c++
template <class Field>
void set_first_component(Field& f, const typename Field::cell_t& cell, double value)
{
    if constexpr (samurai::scalar_field<Field>)
    {
        f[cell] = value;
    }
    else
    {
        f[cell][0] = value;
    }
}
```

```{doxygenclass} samurai::ScalarField
:members: ScalarField, n_comp, is_scalar
:undoc-members:
```

```{doxygenclass} samurai::VectorField
:members: VectorField, n_comp, is_scalar
:undoc-members:
```
