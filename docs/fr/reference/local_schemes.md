# Schémas locaux

Un schéma local est un opérateur discret dont la valeur dans une cellule ne dépend que du champ d'entrée dans cette cellule, comme un terme de réaction ou un changement de variables.
{{ project }} l'implémente sous la forme d'un *schéma par cellule* : un schéma évalué cellule par cellule, sans flux entre les cellules.
Un schéma par cellule peut aussi lire un stencil en étoile autour de la cellule, comme décrit dans [Schémas par cellule à stencil](#stencil-based-cell-schemes).
Les schémas construits à partir des flux entre cellules voisines sont décrits dans la {doc}`référence des schémas volumes finis <finite_volume_schemes>`,
et le {doc}`tutoriel réaction-diffusion <../tutorial/reaction_diffusion>` utilise un schéma local non linéaire dans un programme complet.

Les schémas par cellule font partie du module volumes finis :

```c++
#include <samurai/schemes/fv.hpp>
```

Les exemples de cette page utilisent un maillage 1D de quatre cellules de longueur $h = 1/4$ sur $[0, 1)$ et un champ `u` égal au centre de la cellule :

```c++
static constexpr std::size_t dim = 1;
samurai::Box<double, dim> box({0.}, {1.});
auto config = samurai::mesh_config<dim>().min_level(2).max_level(2);
auto mesh   = samurai::mra::make_mesh(box, config);

auto u = samurai::make_scalar_field<double>("u", mesh);
samurai::for_each_cell(mesh,
                       [&](const auto& cell)
                       {
                           u[cell] = cell.center(0);
                       });
```

## Implémenter un schéma local

Soit un opérateur discret local $\mathcal{A}$ appliqué à un champ $u$, et notons $v$ le champ résultant :

$$
v = \mathcal{A}(u).
$$

### Configuration statique

La structure du schéma se déclare d'abord, dans un type `samurai::LocalCellSchemeConfig`.
Ses paramètres template sont, dans cet ordre :

1. `scheme_type` : l'une des valeurs de `samurai::SchemeType` :

   ```c++
   enum class SchemeType
   {
       NonLinear,
       LinearHeterogeneous,
       LinearHomogeneous
   };
   ```

   Les schémas par cellule acceptent `SchemeType::NonLinear` et `SchemeType::LinearHomogeneous`.
   `SchemeType::LinearHeterogeneous` n'a pas d'implémentation par cellule : avec lui, `make_cell_based_scheme` ne compile pas (voir [Erreurs](#errors)).
2. `output_field_type` : le type C++ du champ résultant $v$.
3. `input_field_type` : le type C++ du champ $u$.

```c++
using cfg = samurai::LocalCellSchemeConfig<
    samurai::SchemeType::NonLinear, // scheme_type
    decltype(u),                    // output_field_type (same as input)
    decltype(u)>;                   // input_field_type
```

Les types des champs de sortie et d'entrée peuvent différer, par exemple pour associer un champ vectoriel à un champ scalaire.

### Création et utilisation de l'opérateur discret

L'opérateur discret se crée à partir de `cfg`, avec un nom facultatif :

```c++
auto A = samurai::make_cell_based_scheme<cfg>("A");
```

Sans nom, l'opérateur discret s'appelle « (unnamed) » ; `A.set_name("...")` permet de le nommer ensuite.
Le nom apparaît dans les messages d'erreur, dans les chronomètres et dans le nom du champ de sortie.
La fonction qui définit $\mathcal{A}$ dépend du type de schéma :

| Type de schéma | Définition | Section |
| --- | --- | --- |
| `SchemeType::LinearHomogeneous` | `A.set_coefficients_func(...)` | [Schémas locaux linéaires homogènes](#linear-homogeneous-local-schemes) |
| `SchemeType::NonLinear` | `A.set_scheme_function(...)`, et `A.set_jacobian_function(...)` si `A` est résolu implicitement | [Schémas locaux non linéaires](#non-linear-local-schemes) |

Une fois défini, l'opérateur discret s'utilise dans un contexte explicite

```c++
auto v = A(u); // a new field, named "A(u)"
```

ou dans un contexte implicite

```c++
samurai::petsc::solve(A, x, b); // solves the equation A(x) = b
```

`samurai::petsc::solve` nécessite `SAMURAI_WITH_PETSC` et choisit le solveur selon le type de schéma :

- `SchemeType::LinearHomogeneous` : un solveur linéaire, qui assemble la matrice de $\mathcal{A}$ ;
- `SchemeType::NonLinear` : une résolution de Newton indépendante par cellule, de taille égale au nombre de composantes du champ.
  L'estimation initiale est la valeur de `x` dans la cellule, et chaque résolution locale utilise LU par défaut.
  Les options PETSc de la ligne de commande (`-snes_monitor`, `-snes_rtol`...) s'appliquent à chaque résolution locale.

Un schéma local ne lit aucune cellule fantôme : ni son application explicite ni sa résolution implicite ne nécessitent de conditions aux limites sur le champ d'entrée.

## Schémas locaux linéaires homogènes

Un schéma local linéaire homogène est donné par une matrice $C$ qui ne dépend pas de la cellule :

$$
v_{|V} = C\, u_{|V} \qquad \text{for every cell } V.
$$

Sa fonction de coefficients remplit $C$ et a pour signature

```c++
void(samurai::StencilCoeffs<cfg>& coeffs, double h)
```

où `h` est la longueur de la cellule.
Les coefficients sont calculés une fois par niveau du maillage et réutilisés pour toutes les cellules de ce niveau.
Ils peuvent dépendre de `h` et de paramètres capturés par la fonction lambda, mais pas des valeurs dans les cellules.
`set_coefficients_func` définit la fonction de coefficients ; `coefficients_func()` en renvoie une référence, à laquelle on peut aussi affecter une fonction.

Pour un schéma local, `samurai::StencilCoeffs<cfg>` est une matrice de taille `output_n_comp x input_n_comp`,
où `output_n_comp` (resp. `input_n_comp`) est le nombre de composantes de `output_field_type` (resp. `input_field_type`).
C'est une matrice `xtensor`, dont le coefficient d'indices $(k, l)$ est `coeffs(k, l)`.
Lorsque les deux champs sont scalaires, elle se réduit à un type scalaire (typiquement `double`).

L'opérateur discret scalaire $\mathcal{L}(u) = a u$ s'écrit

```c++
double a = 3;

using cfg = samurai::LocalCellSchemeConfig<
    samurai::SchemeType::LinearHomogeneous, decltype(u), decltype(u)>;

auto L = samurai::make_cell_based_scheme<cfg>("L");

L.set_coefficients_func(
    [a](samurai::StencilCoeffs<cfg>& coeffs, double /* h */)
    {
        coeffs = a; // L(u) = a * u
    });

auto v = L(u);
```

et donne, dans les quatre cellules,

```text
u = 0.125, L(u) = 0.375
u = 0.375, L(u) = 1.125
u = 0.625, L(u) = 1.875
u = 0.875, L(u) = 2.625
```

`samurai::petsc::solve(L, x, v)`, avec `x` initialisé à 0, renvoie `x` égal à `u`.

Avec un champ d'entrée scalaire et un champ de sortie à 2 composantes, `coeffs` est une matrice $2 \times 1$ :

```c++
auto w = samurai::make_vector_field<double, 2>("w", mesh);

using cfg2 = samurai::LocalCellSchemeConfig<
    samurai::SchemeType::LinearHomogeneous, decltype(w), decltype(u)>;

auto B = samurai::make_cell_based_scheme<cfg2>("B");

B.set_coefficients_func(
    [](samurai::StencilCoeffs<cfg2>& coeffs, double)
    {
        coeffs(0, 0) = 1;
        coeffs(1, 0) = -2;
    });

auto Bu = B(u); // 2-component field
```

```text
B(u) = { 0.125, -0.25 }
B(u) = { 0.375, -0.75 }
B(u) = { 0.625, -1.25 }
B(u) = { 0.875, -1.75 }
```

Les opérateurs discrets identité, nul et de flottabilité du module volumes finis sont des schémas locaux linéaires homogènes (voir {doc}`finite_volume_schemes`).

## Schémas locaux non linéaires

La formule d'un schéma local non linéaire est une fonction lambda, passée à `set_scheme_function` :

```c++
double k = 10;

using cfg = samurai::LocalCellSchemeConfig<
    samurai::SchemeType::NonLinear, // scheme_type
    decltype(u),                    // output_field_type
    decltype(u)>;                   // input_field_type

auto R = samurai::make_cell_based_scheme<cfg>("reaction");

R.set_scheme_function(
    [&](samurai::SchemeValue<cfg>& value,
        const auto& cell,
        const auto& field)
    {
        auto v = field[cell];
        value  = k * v * v * (1 - v);
    });
```

Les paramètres de la fonction sont :

- `value` : la valeur de l'opérateur discret dans la cellule, à remplir ;
- `cell` : la cellule courante ;
- `field` : le champ d'entrée.

`samurai::SchemeValue<cfg>` est un tableau de taille `output_field_type::n_comp`, fondé sur `xtensor` : sa $i$-ième composante est `value(i)`.
Si `output_field_type` est un champ scalaire, il se réduit à un type scalaire (typiquement `double`).

`field` doit être déclaré `const auto&`.
`set_scheme_function` stocke la fonction deux fois :
une fois pour le type du champ d'entrée, utilisée par les applications explicites,
et une fois pour `samurai::LocalField<input_field_type>`, une vue sur la valeur d'une seule cellule, utilisée par la résolution implicite cellule par cellule.
Une fonction déclarée avec le type du champ d'entrée ne se convertit pas vers la seconde forme et ne compile pas (voir [Erreurs](#errors)).

`R(u)` donne, dans les quatre cellules,

```text
u = 0.125, R(u) = 0.136719
u = 0.375, R(u) = 0.878906
u = 0.625, R(u) = 1.46484
u = 0.875, R(u) = 0.957031
```

### Fonction jacobienne

Une résolution implicite nécessite la matrice jacobienne du schéma par rapport à la valeur dans la cellule.
Elle est fournie par `set_jacobian_function` ; une application explicite ne l'utilise pas.

```c++
R.set_jacobian_function(
    [&](samurai::JacobianMatrix<cfg>& jac,
        const auto& cell,
        const auto& field)
    {
        auto v = field[cell];
        jac    = k * (2 * v * (1 - v) - v * v);
    });
```

`samurai::JacobianMatrix<cfg>` est une matrice de taille `output_n_comp x input_n_comp` : `jac(k, l)` est la dérivée de `value(k)` par rapport à la $l$-ième composante du champ d'entrée.
Si `output_field_type` et `input_field_type` sont tous deux des champs scalaires, elle se réduit à un type scalaire (typiquement `double`).
Comme pour la fonction du schéma, `field` doit être déclaré `const auto&`.

```{important}
La résolution implicite d'un schéma local non linéaire ne compile pas lorsque l'inconnue est un champ scalaire :
le solveur cellule par cellule lit la jacobienne comme une matrice, `jac(i, j)`, ce qu'un `double` ne permet pas.
Utilisez plutôt un champ vectoriel à une composante, `samurai::make_vector_field<double, 1>`, comme le fait la démo Nagumo.
```

### Exemple avec un champ vectoriel

Pour un champ `u` à 2 composantes, l'opérateur discret $\mathcal{A}(u) = (u_0 u_1,\; u_0 + u_1^2)$ et sa jacobienne s'écrivent

```c++
using cfg = samurai::LocalCellSchemeConfig<
    samurai::SchemeType::NonLinear, decltype(u), decltype(u)>;

auto A = samurai::make_cell_based_scheme<cfg>("A");

A.set_scheme_function(
    [](samurai::SchemeValue<cfg>& value,
       const auto& cell,
       const auto& field)
    {
        auto v   = field[cell];
        value(0) = v(0) * v(1);
        value(1) = v(0) + v(1) * v(1);
    });

A.set_jacobian_function(
    [](samurai::JacobianMatrix<cfg>& jac,
       const auto& cell,
       const auto& field)
    {
        auto v    = field[cell];
        jac(0, 0) = v(1); // d(value(0)) / d(v(0))
        jac(0, 1) = v(0); // d(value(0)) / d(v(1))
        jac(1, 0) = 1;
        jac(1, 1) = 2 * v(1);
    });
```

Avec $u = (x, 1 + x)$ dans chaque cellule de centre $x$, `auto b = A(u)` donne

```text
A(u) = { 0.140625,  1.390625}
A(u) = { 0.515625,  2.265625}
A(u) = { 1.015625,  3.265625}
A(u) = { 1.640625,  4.390625}
```

et `samurai::petsc::solve(A, x, b)`, à partir de l'estimation initiale $x = (1, 1)$, retrouve $u$ :

```text
x = { 0.125   ,  1.125   }
x = { 0.375   ,  1.375   }
x = { 0.625   ,  1.625   }
x = { 0.875   ,  1.875   }
```

## Schémas par cellule à stencil

Un schéma par cellule peut aussi lire les cellules d'un stencil en étoile autour de la cellule qu'il écrit :
la cellule elle-même et, dans chaque direction cartésienne, ses voisines jusqu'à un rayon du stencil donné.
Le type de configuration est `samurai::StarStencilSchemeConfig`, dont les paramètres template sont le type de schéma, le rayon du stencil (1 ou 2), le type du champ de sortie et le type du champ d'entrée.
`samurai::LocalCellSchemeConfig` est le même type avec un rayon du stencil égal à 0.

```c++
using cfg = samurai::StarStencilSchemeConfig<
    samurai::SchemeType::LinearHomogeneous, 1, decltype(u), decltype(u)>;
```

La configuration fournit `cfg::stencil_size`, égal à $1 + 2\,\text{dim}\times\text{radius}$, et `cfg::center_index`, la position de la cellule elle-même dans le stencil.
Les cellules du stencil sont rangées dans cet ordre :

| Dimension | Rayon 1 | Rayon 2 |
| --- | --- | --- |
| 1 | gauche, centre, droite | gauche2, gauche, centre, droite, droite2 |
| 2 | gauche, centre, droite, bas, haut | gauche2, gauche, centre, droite, droite2, bas2, bas, haut, haut2 |
| 3 | gauche, centre, droite, avant, arrière, bas, haut | gauche2, gauche, centre, droite, droite2, avant2, avant, arrière, arrière2, bas2, bas, haut, haut2 |

`center_index` est égal au rayon.
L'indice d'une cellule dans cet ordre est l'indice `i` de `coeffs[i]`, `jac[i]` et `cells[i]` dans les fonctions ci-dessous.

```{diagram}
:figure: star_stencils

Les stencils d'un schéma par cellule en 2D, pour les rayons 0, 1 et 2.
Chaque cellule porte son indice dans le stencil, son nom et son vecteur de direction ; la cellule d'indice `center_index`, grisée et hachurée en rouge le long de ses côtés, est celle que le schéma écrit.
Le stencil de rayon 0 ne contient que cette cellule : un schéma local ne lit aucune cellule fantôme.
```

Un schéma de rayon 1 ou 2 lit les cellules fantômes du champ d'entrée, qui doit donc être muni de conditions aux limites.
L'application explicite commence par mettre à jour ces cellules fantômes si elles ne sont plus à jour.

### Linéaires homogènes

La fonction de coefficients a la même signature que pour un schéma local,
mais `samurai::StencilCoeffs<cfg>` est désormais un tableau de `stencil_size` matrices : `coeffs[i]` multiplie la valeur de la $i$-ième cellule du stencil.
L'opérateur discret 1D $-u''$, avec des conditions de Dirichlet sur `u`, s'écrit

```c++
samurai::make_bc<samurai::Dirichlet<1>>(u, 0.);

// Star stencil of radius 1: in 1D, {left, center, right}
using cfg = samurai::StarStencilSchemeConfig<
    samurai::SchemeType::LinearHomogeneous, 1, decltype(u), decltype(u)>;

auto D = samurai::make_cell_based_scheme<cfg>("D");

D.set_coefficients_func(
    [](samurai::StencilCoeffs<cfg>& coeffs, double h)
    {
        coeffs[0] = -1 / (h * h); // left
        coeffs[1] = 2 / (h * h);  // center
        coeffs[2] = -1 / (h * h); // right
    });
```

`samurai::make_diffusion_cell_based` implémente cet opérateur discret en toute dimension.

### Non linéaires

La fonction du schéma reçoit le tableau des cellules du stencil, `samurai::StencilCells<cfg>`, à la place de la cellule seule.
La fonction jacobienne remplit `samurai::StencilJacobian<cfg>`, un tableau de `stencil_size` matrices : `jac[i]` est la dérivée par rapport à la valeur de la $i$-ième cellule du stencil.
La version non linéaire de `D` s'écrit

```c++
using nl_cfg = samurai::StarStencilSchemeConfig<
    samurai::SchemeType::NonLinear, 1, decltype(u), decltype(u)>;

auto N = samurai::make_cell_based_scheme<nl_cfg>("N");

N.set_scheme_function(
    [](samurai::SchemeValue<nl_cfg>& value,
       const samurai::StencilCells<nl_cfg>& cells,
       const decltype(u)& field)
    {
        static constexpr std::size_t left   = 0;
        static constexpr std::size_t center = nl_cfg::center_index;
        static constexpr std::size_t right  = 2;

        double h = cells[center].length;
        value    = (2 * field[cells[center]] - field[cells[left]]
                    - field[cells[right]]) / (h * h);
    });

N.set_jacobian_function(
    [](samurai::StencilJacobian<nl_cfg>& jac,
       const samurai::StencilCells<nl_cfg>& cells,
       const auto& /* field */)
    {
        double h = cells[nl_cfg::center_index].length;
        jac[0]   = -1 / (h * h); // derivative w.r.t. the left value
        jac[1]   = 2 / (h * h);  // derivative w.r.t. the center value
        jac[2]   = -1 / (h * h); // derivative w.r.t. the right value
    });
```

La fonction du schéma peut déclarer `field` avec le type du champ d'entrée, car la résolution cellule par cellule ne concerne que les schémas locaux.
La fonction jacobienne ne le peut pas : `set_jacobian_function` stocke toujours aussi la forme `samurai::LocalField`, donc `field` doit être déclaré `const auto&`.

Avec $u = x^2$, `D(u)` et `N(u)` donnent les mêmes valeurs :

```text
u = 0.015625, D(u) = -1.5, N(u) = -1.5
u = 0.140625, D(u) = -2, N(u) = -2
u = 0.390625, D(u) = -2, N(u) = -2
u = 0.765625, D(u) = 30.5, N(u) = 30.5
```

Les deux cellules intérieures donnent la valeur exacte $-2$ ; les cellules du bord lisent les cellules fantômes de Dirichlet.
`samurai::petsc::solve` utilise un solveur linéaire sur `D`, et sur `N` un solveur de Newton sur tout le maillage, comme pour un schéma par flux ;
l'inconnue doit être munie de conditions aux limites dans les deux cas.

La réinitialisation de la level-set du {doc}`tutoriel level-set <../tutorial/level_set>` est un schéma par cellule non linéaire sur un stencil en étoile de rayon 2.

## Combiner des schémas par cellule

Les schémas par cellule se combinent par la multiplication par un scalaire, `+` et `-` :

| Expression | Résultat |
| --- | --- |
| `s * A`, avec `s` un `double` | un schéma par cellule du même type, nommé `"s * A"` |
| `-A` | `(-1) * A` |
| `L + R`, `L - R`, avec `L` linéaire homogène et `R` non linéaire, tous deux locaux | un unique schéma local non linéaire, avec une fonction jacobienne si `R` en a une |
| deux schémas par cellule de configurations différentes, dans les autres cas | un `samurai::OperatorSum` |
| un schéma par cellule et un schéma par flux | un `samurai::OperatorSum` |
| deux schémas par cellule de même configuration, comme `L + L` ou `R - R` | ne compile pas |

Un `samurai::OperatorSum` applique ses opérateurs discrets l'un après l'autre et, dans un contexte implicite, ajoute leurs contributions à la même matrice (voir {doc}`finite_volume_schemes`).
Avec l'identité `id = samurai::make_identity<decltype(u)>()`, la réaction $\mathcal{R}(u) = u^2$ et `dt = 0.5`, les applications explicites donnent

```text
2*R [2 * R]: 0.03125 0.28125 0.78125 1.53125
id + R [Identity + R]: 0.140625 0.515625 1.01562 1.64062
id - dt*R [Identity + -1 * 5.0e-01 * R]: 0.117188 0.304688 0.429688 0.492188
R + id [[ R + Identity ]]: 0.140625 0.515625 1.01562 1.64062
```

où les crochets contiennent le nom de l'opérateur discret.
`id + R` est un unique schéma par cellule, alors que `R + id` est un `samurai::OperatorSum`, dont le nom énumère les termes entre crochets.
L'ordre compte pour la résolution implicite : `id - dt * R` se résout cellule par cellule, comme dans le {doc}`tutoriel réaction-diffusion <../tutorial/reaction_diffusion>`.

## Erreurs

`make_cell_based_scheme` avec `SchemeType::LinearHeterogeneous` échoue à la compilation :

```text
static assertion failed: Either the required file has not been included, or the CellBasedScheme class has not been specialized for this type of scheme.
```

Une fonction de schéma ou une fonction jacobienne d'un schéma local dont le paramètre `field` n'est pas `const auto&` échoue à la compilation dans `set_scheme_function` ou `set_jacobian_function`, avec `no match for 'operator='` sur une `std::function` qui prend un `samurai::LocalField`.

Un schéma local non linéaire sans fonction jacobienne est résolu implicitement (`std::runtime_error`) :

```text
The function 'local_jacobian_function' of operator 'reaction' has not been implemented.
```

Un schéma local non linéaire dont la fonction a été affectée avec `scheme_function() = ...` au lieu de `set_scheme_function` est résolu implicitement (`std::runtime_error`) :

```text
The scheme function 'local_scheme_function' of operator 'reaction' has not been implemented.
```

Une affectation à `scheme_function()` ne stocke que la forme pour le type du champ d'entrée ; `set_scheme_function` stocke les deux.

Un schéma à stencil non linéaire sans fonction jacobienne est résolu implicitement (`std::runtime_error`, levée à l'assemblage de la matrice jacobienne) :

```text
The jacobian function of operator 'N' has not been implemented.
Use option -snes_mf or -snes_fd for an automatic computation of the jacobian matrix.
```
