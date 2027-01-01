# Conditions aux limites

Une condition aux limites attachée à un champ fournit les valeurs des cellules fantômes de ce champ situées hors du domaine.
{{ project }} fournit des conditions de Dirichlet et de Neumann, applique une extrapolation polynomiale aux cellules fantômes qu'aucune condition n'atteint et accepte des conditions définies par l'utilisateur.
Une direction périodique n'a pas de condition aux limites : la périodicité est une propriété du maillage.
{doc}`../howto/bc` montre comment définir chaque type de condition, avec des exemples qui affichent les valeurs des cellules fantômes.

Les conditions sont déclarées dans `<samurai/bc.hpp>`.
Les conditions de Boltzmann sur réseau sont déclarées dans `<samurai/schemes/lbm/boundary.hpp>`.

## Rattachement à un champ

{cpp:func}`samurai::make_bc` construit une condition et l'attache à un champ.
Le type de la condition est un argument template ; la valeur vient après le champ.

| Appel | Valeur imposée |
| --- | --- |
| `samurai::make_bc<BC>(u)` | 0 pour chaque composante |
| `samurai::make_bc<BC>(u, v1, ..., vn)` | les constantes `v1` à `vn`, une par composante |
| `samurai::make_bc<BC>(u, f)` | la valeur renvoyée par la fonction `f` |

`BC` est soit une étiquette comme `samurai::Dirichlet<1>`, qui expose la classe de la condition par un alias template membre `impl_t<Field>`, soit un template de classe à un seul paramètre `Field` (voir {ref}`reference-bc-custom`).

```c++
auto u = samurai::make_scalar_field<double>("u", mesh);
samurai::make_bc<samurai::Dirichlet<1>>(u, 0.);

auto v = samurai::make_vector_field<double, 3>("v", mesh);
samurai::make_bc<samurai::Dirichlet<1>>(v, 1., 2., 3.);
```

### Valeurs constantes

Le nombre de constantes doit être égal au nombre de composantes du champ, et leur type commun doit être le type des valeurs du champ.
Ces deux règles sont vérifiées à la compilation.

### Fonction de valeur

La fonction a pour signature

```c++
value_t f(const samurai::DirectionVector<dim>& direction, const cell_t& cell_in, const coords_t& coords);
```

- `direction` est le vecteur unitaire sortant de la frontière, par exemple `{-1, 0}` pour la frontière gauche en 2D.
- `cell_in` est la {cpp:class}`samurai::Cell` intérieure au domaine qui touche la frontière.
- `coords` est un `xt::xtensor_fixed<double, xt::xshape<dim>>` qui contient le centre de la face frontière de `cell_in` dans la direction `direction`.
- La valeur de retour est du type des valeurs du champ pour un champ scalaire, et un `samurai::Array<value_type, n_comp>` pour un champ vectoriel.
  Un champ vectoriel à une seule composante ne fait pas exception : la fonction renvoie un `samurai::Array<value_type, 1>`, et non un `value_type`.
  Dans les deux cas, le type est `typename Field::local_data_type`.

La fonction est évaluée à chaque remplissage des cellules fantômes : elle peut donc capturer des variables comme le temps courant.

```c++
samurai::make_bc<samurai::Dirichlet<1>>(u,
                                        [](const auto&, const auto&, const auto& x)
                                        {
                                            return x[0] * x[0];
                                        });
```

Pour un champ vectoriel, construisez le tableau des composantes :

```c++
auto v = samurai::make_vector_field<double, 1>("v", mesh);
samurai::make_bc<samurai::Dirichlet<1>>(v,
                                        [](const auto&, const auto&, const auto& x)
                                        {
                                            return samurai::Array<double, 1>{x[0] * x[0]};
                                        });
```

### Valeur de retour et erreurs

{cpp:func}`samurai::make_bc` renvoie un pointeur vers la condition stockée dans le champ, de type `samurai::Bc<Field>*`.
Le champ possède la condition ; le pointeur sert à la restreindre à une région avec `->on(...)`.

Une condition remplit `stencil_size / 2` couches de cellules fantômes.
Si la taille de son stencil dépasse le `max_stencil_size` de la configuration du maillage, {cpp:func}`samurai::make_bc` lève `std::invalid_argument` :

```text
The stencil size required by this boundary condition (6) is larger than the max_stencil_size parameter of the mesh (4).
You can set it with mesh_config.max_stencil_radius(3) or mesh_config.max_stencil_size(6).
```

### Plusieurs conditions sur un même champ

Un champ contient une liste de conditions.
Chaque appel à {cpp:func}`samurai::make_bc` en ajoute une.
Elles sont appliquées dans l'ordre où elles ont été attachées : là où deux régions se recouvrent, c'est la dernière condition attachée qui fixe les valeurs des cellules fantômes.

Copier un champ ou affecter un champ à un autre copie ses conditions.
`u.copy_bc_from(other)` ajoute des copies des conditions de `other` à celles de `u`.
`u.get_bc()` renvoie la liste.

## Conditions fournies

| Condition | Ordres | Taille du stencil | Couches de cellules fantômes remplies |
| --- | --- | --- | --- |
| `samurai::Dirichlet<order>` | 1 à 4 | `2 * order` | `order` |
| `samurai::Neumann<order>` | 1 | 2 | 1 |

`order` vaut 1 par défaut.
Un ordre hors de ces plages provoque une erreur de compilation par un `static_assert`.

Avec la configuration de maillage par défaut, `max_stencil_size` vaut 4 : `samurai::Dirichlet<1>`, `samurai::Dirichlet<2>` et `samurai::Neumann<1>` y tiennent.
`samurai::Dirichlet<3>` et `samurai::Dirichlet<4>` nécessitent `mesh_config.max_stencil_radius(order)`.

### samurai::Dirichlet

`samurai::Dirichlet<order>` impose la valeur {math}`v` du champ sur la face frontière.
Elle construit le polynôme {math}`p` de degré `order` qui prend les valeurs des `order` cellules intérieures voisines de la frontière en leurs centres et la valeur {math}`v` sur la face frontière.
Chaque cellule fantôme reçoit la valeur de {math}`p` en son centre.
Sur la frontière droite, la condition lit et écrit les cellules aux décalages `[-order + 1, order + 1)` par rapport à la cellule de bord : `order` cellules intérieures, puis `order` cellules fantômes.

```{diagram}
:figure: dirichlet_order_2

`samurai::Dirichlet<2>` sur la frontière droite.
La parabole $p$ passe par les valeurs $u_{-1}$ et $u_0$ aux centres des deux cellules intérieures et par la valeur $v$ sur la face frontière.
Les deux cellules fantômes, en pointillés, reçoivent la valeur de $p$ en leurs centres (cercles vides).
```

Pour `order = 1`, avec {math}`u_0` la cellule de bord et {math}`u_g` la cellule fantôme,

$$
u_g = 2v - u_0.
$$

```{remark}
La construction traite les valeurs des cellules comme des valeurs ponctuelles en leurs centres.
Un champ volumes finis stocke des moyennes sur les cellules : sur des moyennes de cellule, `samurai::Dirichlet<order>` ne reproduit exactement que les polynômes de degré 1, quel que soit l'ordre.
`tests/test_bc_ghost_values.cpp` vérifie les deux conventions.
```

### samurai::Neumann

`samurai::Neumann<1>` impose la dérivée {math}`v` du champ selon la normale **sortante** {math}`\mathbf{n}` :

$$
v = \frac{\partial u}{\partial \mathbf{n}}, \qquad u_g = u_0 + \Delta x \, v,
$$

où {math}`\Delta x` est la longueur de la cellule.
Sur la frontière gauche d'un domaine 1D, {math}`\mathbf{n} = -\mathbf{e}_x` et {math}`v = -\partial u / \partial x`.
Pour {math}`u(x) = x` sur {math}`[0, 1]`, la valeur compatible avec la solution est {math}`v = -1` sur la frontière gauche et {math}`v = 1` sur la frontière droite.
`samurai::make_bc<samurai::Neumann<1>>(u)` impose une dérivée normale nulle.

### Conditions de Boltzmann sur réseau

`samurai::BounceBack`, `samurai::AntiBounceBack` et `samurai::ImposedDistribution` sont des conditions pour les fonctions de distribution d'un schéma de Boltzmann sur réseau.
Leurs surcharges de `make_bc` prennent les vitesses du réseau ou la distribution imposée ; leurs paramètres sont documentés dans `include/samurai/schemes/lbm/boundary.hpp`.

## Régions

Par défaut, une condition s'applique à toute la frontière.
`->on(...)`, appelé sur le pointeur renvoyé par {cpp:func}`samurai::make_bc`, la restreint à une région et renvoie le même pointeur.

| Argument de `on` | Région |
| --- | --- |
| un ou plusieurs `samurai::DirectionVector<dim>` | les faces frontières dont la normale sortante est l'une des directions données |
| un `std::array` de `samurai::DirectionVector<dim>` | idem, à partir d'un tableau |
| une expression ensembliste | les cellules de l'ensemble qui touchent la frontière, dans chaque direction cartésienne où elles la touchent |
| un prédicat | les faces frontières, dans les directions cartésiennes, dont le centre `x` vérifie `predicate(x)` |
| `samurai::make_bc_region(mesh, predicate)` | idem, sous forme d'objet région |

Le prédicat prend un `xt::xtensor_fixed<double, xt::xshape<dim>>` et renvoie un `bool`.
Une direction diagonale comme `{-1, -1}` (le coin inférieur gauche) est acceptée ; elle n'a d'effet que sur une condition qui remplit les directions diagonales (voir [Cellules fantômes au-delà de la condition](#ghosts-beyond-the-condition)).

La démo `demos/FiniteVolume/diff_heated_cavity.cpp` utilise des directions :

```{literalinclude} ../../../demos/FiniteVolume/diff_heated_cavity.cpp
  :language: c++
  :start-at: samurai::DirectionVector<dim> left
  :end-at: ->on(top, bottom);
  :dedent:
```

Un prédicat sélectionne la moitié supérieure de la frontière :

```c++
samurai::make_bc<samurai::Dirichlet<1>>(u, 1.)->on(
    [](const auto& x)
    {
        return x[1] > 0.5;
    });
```

Une expression ensembliste sélectionne les cellules de la frontière gauche :

```c++
const samurai::DirectionVector<dim> left = {-1, 0};
auto left_cells = samurai::difference(mesh.domain(), samurai::translate(mesh.domain(), -left));
samurai::make_bc<samurai::Neumann<1>>(u, 0.)->on(left_cells);
```

Les cellules de coin de `left_cells` touchent aussi les frontières inférieure et supérieure : la condition s'y applique donc également.

## Périodicité

Une direction périodique se définit dans la configuration du maillage, et non par une condition aux limites :

```c++
auto config   = samurai::mesh_config<dim>().periodic(true);          // every direction
auto config_x = samurai::mesh_config<dim>().periodic({true, false}); // x only
```

Les cellules fantômes d'une direction périodique prennent les valeurs des cellules situées du côté opposé du domaine.
Une condition attachée au champ ne s'applique pas dans une direction périodique, ni dans une direction diagonale dont une composante est périodique.

## Cellules fantômes au-delà de la condition

La largeur de fantômes d'un maillage peut dépasser le nombre de couches que remplit une condition : elle est fixée par le rayon de stencil maximal du maillage, porté à 2 sauf si la configuration du maillage appelle `disable_minimal_ghost_width()`.
{{ project }} remplit les cellules fantômes restantes par extrapolation polynomiale, implémentée par `samurai::PolynomialExtrapolation<Field, stencil_size>`.

Les couches situées au-delà du plus grand `stencil_size / 2` des conditions attachées sont remplies une par une, de la plus proche à la plus éloignée.
Le stencil de la couche {math}`k` se termine sur la cellule fantôme à remplir et compte {math}`\min(2k, 6)` cellules : il s'élargit avec la couche jusqu'à 6 cellules (un polynôme de degré 4), puis glisse vers l'extérieur à taille constante en utilisant les cellules fantômes déjà remplies.
L'extrapolation atteint 5 couches de cellules fantômes.
Un maillage dont la largeur de fantômes est plus grande lève `std::runtime_error` lors de la mise à jour de ses cellules fantômes.

```{diagram}
:figure: ghost_layers

Une largeur de fantômes de 3 avec `samurai::Dirichlet<1>`.
La condition remplit la couche 1 ; l'extrapolation remplit les couches 2 et 3, chacune à partir du stencil qui se termine sur sa cellule fantôme.
Chaque stencil, sous son accolade, lit les cellules grisées et écrit la cellule fantôme rouge.
```

Les cellules fantômes des directions diagonales (les coins en 2D, les arêtes et les coins en 3D) reçoivent l'image miroir des cellules diagonales intérieures par rapport au coin.
Les autres cellules fantômes du bloc de coin copient la cellule fantôme diagonale qui a le même décalage selon le premier axe de la direction diagonale, x en 2D.
Une condition ne remplace ce traitement que si elle remplit elle-même les directions diagonales (`fills_diagonal_directions()` renvoie `true`), comme le font les réflexions de Boltzmann sur réseau pour les jeux de vitesses comportant des vitesses diagonales.

```{diagram}
:figure: corner_ghosts

Le coin supérieur droit d'un maillage de niveau 3 avec une largeur de fantômes de 3, pour $u = 10 i + j$, après une mise à jour des cellules fantômes.
Les cellules fantômes diagonales hachurées sont l'image miroir des cellules diagonales intérieures (contour rouge) par rapport au coin (point rouge).
Toutes les autres cellules fantômes du bloc de coin copient la cellule fantôme diagonale de leur colonne.
Les cellules fantômes le long des frontières, remplies par la condition et l'extrapolation, sont laissées vides.
```

`samurai::PolynomialExtrapolation` ne s'attache pas avec {cpp:func}`samurai::make_bc` : elle a deux paramètres template, et {{ project }} l'applique d'elle-même.

## Application des conditions

Les conditions remplissent les cellules fantômes lors d'une mise à jour des cellules fantômes : {cpp:func}`samurai::update_ghost_mr`, {cpp:func}`samurai::update_ghost` et {cpp:func}`samurai::update_outer_ghosts`.
Les schémas volumes finis explicites appellent `samurai::update_ghost_if_needed` sur leur champ d'entrée avant de l'évaluer.

Sur un maillage adapté, une mise à jour des cellules fantômes applique les conditions à chaque niveau qui contient des cellules.
Les cellules fantômes extérieures d'un niveau sont aussi remplies depuis le niveau plus fin, par la moyenne de leurs enfants, et depuis le niveau plus grossier par copie de la valeur du parent, c'est-à-dire la prédiction de rayon du stencil 0 (ordre 1).
Ces deux étapes dépendent de la largeur de fantômes du maillage, et non de la condition : la projection de champ remplit la moitié de la largeur de fantômes, et la prédiction remplit les cellules fantômes situées dans la largeur de fantômes des faces à partir des parents situés dans la moitié de la largeur de fantômes.

Là où un bord coupe une cellule d'un niveau (voir `incomplete_domain_cells` dans {doc}`../api/mesh`), certaines cellules fantômes extérieures de ce niveau n'ont qu'une partie de leurs enfants, ou aucun :

- une cellule fantôme sans enfant est extrapolée linéairement à partir des deux cellules qui la précèdent, du côté du domaine, ou reçoit une copie de la cellule qui la précède là où le domaine n'a qu'une cellule d'épaisseur ;
- une cellule fantôme qui n'a qu'une partie de ses enfants reçoit leur moyenne, centrée sur ces enfants et non sur la cellule fantôme : elle n'est pas exacte pour un champ affine. Au bord des couches de cellules fantômes, cela se produit aussi sur un domaine qu'aucun bord ne coupe.

### Domaines qui ne sont pas une boîte

Un domaine n'est pas une boîte lorsqu'il est construit à partir d'un `samurai::DomainBuilder` comportant des trous ou des boîtes retirées, ou à partir d'une liste de cellules (cell list) dont les cellules ne remplissent pas une boîte.
Hors d'un tel domaine, les couches extérieures de plusieurs directions se chevauchent aux coins rentrants, et chacune de ces directions peut écrire une même cellule fantôme située à ces coins.
À chaque niveau, du niveau minimal au niveau maximal, `samurai::update_outer_ghosts` remplit d'abord les cellules fantômes de coin par extrapolation polynomiale et les copie sur les deux niveaux plus grossiers.
Elle traite ensuite les directions cartésiennes l'une après l'autre et, pour chaque direction :

1. sous le niveau maximal, elle projette la condition depuis le niveau plus fin ;
2. à partir du niveau minimal, elle applique la condition ;
3. à partir du niveau minimal, elle extrapole les couches situées au-delà de celles que remplit la condition ;
4. à partir du niveau minimal et sous le niveau maximal, elle prédit les cellules fantômes du niveau plus fin à partir de celles du niveau courant.

Sous le niveau minimal, aux niveaux `min_level - 1` et `min_level - 2`, où la prédiction des cellules du niveau minimal place des cellules fantômes, seule la projection de champ de l'étape 1 écrit les cellules fantômes de face, à partir de leurs enfants, et les cellules fantômes de coin contiennent les copies des cellules fantômes de coin du niveau minimal et du niveau immédiatement supérieur.

Une cellule fantôme située au-delà de plusieurs faces prend la valeur de la dernière direction qui l'écrit.
Comme la projection de champ et la prédiction couvrent les mêmes couches quel que soit le nombre de couches que remplit la condition, c'est la même direction qui fixe une cellule fantôme donnée pour tous les champs.
En MPI, le rang qui traite cette direction calcule la cellule fantôme et l'envoie aux autres rangs.
Les tests MPI des cellules fantômes extérieures (`tests/mpi/test_outer_ghosts.cpp`) vérifient qu'un découpage en colonnes sur 2 rangs, ainsi que des découpages qui dispersent les cellules sur 2, 3 et 4 rangs, donnent les mêmes valeurs qu'un seul processus, autour d'un trou dont une face est raffinée sur quatre niveaux et autour d'un trou cubique en 3D.

```{note}
Jusqu'à la version 0.36, toutes les conditions d'un niveau s'exécutaient avant toutes les extrapolations, et la prédiction depuis le niveau plus grossier venait après les unes et les autres : la valeur d'une cellule fantôme de coin dépendait du nombre de couches que remplit la condition.
Sur un domaine qui n'est pas une boîte, une condition qui remplit moins de couches que la largeur de fantômes (`samurai::Dirichlet<1>` avec la largeur de fantômes par défaut de 2) donne désormais d'autres valeurs aux coins des trous, et le maillage adapté peut changer : le maillage final de la démo `finite-volume-linear-convection-obstacle` passe de 4032 à 3966 cellules.
Les domaines en forme de boîte ne changent pas : leurs couches extérieures ne se chevauchent pas.
```

Les schémas implicites assemblés avec PETSc lisent les conditions pour écrire les équations de bord dans la matrice.
Ils n'assemblent que `samurai::Dirichlet` et `samurai::Neumann`, avec un ordre égal au nombre de cellules fantômes de bord du schéma.
Toute autre condition est ignorée avec le message `Unknown boundary condition type. Only Dirichlet and Neumann are implemented at the moment.`

(reference-bc-custom)=

## Conditions personnalisées

Une condition est une classe dérivée de {cpp:class}`samurai::Bc` qui définit :

- `get_stencil` : les cellules que la condition lit et écrit, pour la frontière droite (direction {math}`+\mathbf{e}_x`). {{ project }} le fait pivoter pour les autres directions. L'origine `{0, ..., 0}` est la cellule de bord ; par défaut, le stencil est `samurai::line_stencil<dim, 0, stencil_size>()`, qui va de `-stencil_size / 2 + 1` à `stencil_size / 2`.
- `get_apply_function` : une fonction qui reçoit le champ, le `std::array` des cellules capturées par le stencil et la valeur de la condition, et qui écrit les cellules fantômes.

La macro `INIT_BC(Name, stencil_size)` déclare les constructeurs et les types `stencil_t`, `constant_stencil_size_t`, `stencil_cells_t`, `apply_function_t`, `value_t` et `direction_t`.
La taille du stencil est comprise entre 1 et 10.

Les conditions fournies associent un template de classe d'implémentation à une étiquette.
L'exemple ci-dessous suit la même conception : la cellule fantôme reçoit la valeur de la cellule de bord augmentée de la valeur de la condition.

```c++
template <class Field>
struct ExtrapolationImpl : public samurai::Bc<Field>
{
    INIT_BC(ExtrapolationImpl, 2)

    stencil_t get_stencil(constant_stencil_size_t) const override
    {
        return samurai::line_stencil<dim, 0>(0, 1);
    }

    apply_function_t get_apply_function(constant_stencil_size_t, const direction_t&) const override
    {
        return [](Field& u, const stencil_cells_t& cells, const value_t& value)
        {
            u[cells[1]] = u[cells[0]] + value;
        };
    }
};

struct Extrapolation
{
    template <class Field>
    using impl_t = ExtrapolationImpl<Field>;
};

samurai::make_bc<Extrapolation>(u, 0.);
```

`samurai::line_stencil<dim, 0>(0, 1)` capture la cellule de bord (`cells[0]`) et la cellule fantôme à sa droite (`cells[1]`).
Le second argument de `get_apply_function` est la direction sortante de la frontière en cours de remplissage.
La section {ref}`configuration du stencil <stencil-configuration>` de la référence volumes finis décrit les stencils plus en détail.

{cpp:func}`samurai::make_bc` accepte aussi directement le template de classe d'implémentation, comme `samurai::make_bc<Mybc>(u, 0.)` dans la démo {download}`advection_2d_user_bc.cpp <../../../demos/FiniteVolume/advection_2d_user_bc.cpp>`.
