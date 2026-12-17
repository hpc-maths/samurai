# Schémas de Boltzmann sur réseau

Cette page documente les schémas de Boltzmann sur réseau de {{ project }}.
Un `samurai::LBMScheme` est une liste de schémas élémentaires en vitesses (`samurai::VelocityScheme`), chacun regroupant des vitesses du réseau avec ses matrices des moments, ses taux de relaxation et son équilibre.
Le schéma travaille sur deux champs vectoriels portés par le même maillage : les distributions `f`, qui sont les inconnues, et les moments `m`, sur lesquels le maillage est adapté et les résultats sont sauvegardés.
Les conditions aux limites de paroi `samurai::BounceBack`, `samurai::AntiBounceBack` et `samurai::ImposedDistribution` s'attachent à `f` avec `samurai::make_bc`, comme les conditions aux limites des volumes finis.
Incluez `samurai/schemes/lbm.hpp` pour en disposer.
Pour un schéma écrit pas à pas, consultez le {doc}`guide des schémas LBM <../LBM/schemes>` ; pour les programmes de `demos/LBM`, consultez les {doc}`cas tests LBM <../LBM/test_cases>`.

## Schémas en vitesses

`samurai::VelocityScheme<dim, q>` contient `q` vitesses en dimension `dim` :

| Membre | Contenu |
| --- | --- |
| `velocities` | les vitesses du réseau, sous forme de vecteurs d'entiers |
| `M` | la matrice qui envoie les distributions sur les moments, stockée par lignes |
| `invM` | l'inverse de `M` |
| `s` | le taux de relaxation de chaque moment, 0 pour un moment conservé |
| `equilibrium` | la fonction `void(moments_t& meq, std::span<const double> m_all)` qui remplit les `q` moments d'équilibre de ce bloc |

`equilibrium` reçoit les moments de tous les blocs du schéma, mis bout à bout, de sorte que l'équilibre d'un bloc peut dépendre des moments conservés des autres.
`velocity_scheme<dim, q>(velocities, M, invM, s, equilibrium)` construit un `VelocityScheme`.

```{doxygenstruct} samurai::VelocityScheme
:members:
:undoc-members:
```

```{doxygenfunction} samurai::velocity_scheme
```

## Schéma

`make_lbm_scheme<Field>(name, lambda, blocks...)` construit un `LBMScheme` à partir d'un ou plusieurs schémas en vitesses.
`Field` est le type de `f` et de `m` : la dimension de chaque bloc doit être celle du champ, et la somme des `q` des blocs doit être égale au nombre de composantes du champ.
Le schéma conserve la vitesse du réseau `lambda` et la renvoie avec `lambda()` ; le pas de temps ne la lit pas.

`init_equilibrium(f, m)` place dans `f` la distribution d'équilibre des moments de `m` : elle conserve les moments conservés de `m` et remplace les autres par leur valeur d'équilibre.
Un appel `scheme(f, m, dt)` avance d'un pas de temps :

1. il met à jour les cellules fantômes de `f` avec `samurai::update_ghost_mr`, qui applique les conditions aux limites ;
2. il effectue le transport de `f` sur chaque niveau du maillage adapté ;
3. il calcule les moments, relaxe chacun vers son équilibre par `m_k += s_k (meq_k - m_k)`, applique le terme source s'il y en a un, puis recalcule `f` à partir des moments ;
4. il stocke les moments dans `m`.

`set_source(source)` enregistre un terme source, comme la gravité, appelé sur les moments de chaque cellule avec `dt` après la relaxation.
`dt` ne sert qu'au terme source et vaut 0 par défaut.

```{doxygenclass} samurai::LBMScheme
:members:
:undoc-members:
```

```{doxygenfunction} samurai::make_lbm_scheme
```

## Conditions aux limites

Les trois conditions aux limites remplissent la cellule fantôme extérieure voisine du bord, que le transport lit ensuite.
Chacune est une étiquette (tag) passée en argument template à `make_bc` :

| Étiquette | Valeur de la cellule fantôme | Effet |
| --- | --- | --- |
| `BounceBack` | `f_inner(opposite[a]) + rhs(a)` | Impose les moments impairs, comme la quantité de mouvement : une paroi adhérente, ou une paroi mobile avec `rhs`. |
| `AntiBounceBack` | `-f_inner(opposite[a]) + rhs(a)` | Impose les moments pairs, comme la densité, la pression ou la hauteur d'eau. |
| `ImposedDistribution` | une distribution fixée | Fait entrer cette distribution dans le domaine : une condition d'entrée. |

`opposite[a]` est l'indice de la vitesse opposée à la vitesse `a`, ou `a` lui-même pour la vitesse nulle.
`rhs` est nul lorsqu'aucun équilibre de paroi n'est fourni.
Étant donné une distribution d'équilibre `feq` autour de laquelle réfléchir, `rhs(a) = feq(a) - feq(opposite[a])` pour `BounceBack` et `rhs(a) = feq(a) + feq(opposite[a])` pour `AntiBounceBack`.

Les surcharges de `make_bc` pour `BounceBack` et `AntiBounceBack` prennent :

- les vitesses du réseau, la même liste que dans `velocity_scheme` ;
- éventuellement l'équilibre de paroi, soit une distribution constante comme `scheme.equilibrium_f(...)`, soit un objet appelable qui prend la distribution de la cellule intérieure et renvoie l'équilibre autour duquel réfléchir ;
- pour un schéma à plusieurs blocs, la taille des blocs et, pour chaque bloc, l'axe de la composante de quantité de mouvement qu'il porte, ou -1 pour un scalaire comme la densité ou l'énergie.
  La vitesse opposée est alors cherchée à l'intérieur de chaque bloc, et le bloc qui porte la quantité de mouvement normale à la paroi change de signe : c'est une paroi glissante.

`ImposedDistribution` utilise la surcharge qui prend un seul argument après le champ, la distribution à imposer.

Le programme de Saint-Venant `demos/LBM/new_D1Q3_shallow_waters_dam.cpp` ferme le côté gauche par une paroi et impose la hauteur d'eau `hR` sur le côté droit, avec un objet appelable qui conserve la quantité de mouvement de la cellule intérieure :

```{literalinclude} ../../../demos/LBM/new_D1Q3_shallow_waters_dam.cpp
:language: c++
:start-at: auto reservoir = [&scheme](double h_wall)
:end-at: ->on(right);
:dedent: 8
```

Le programme d'Euler `demos/LBM/new_D2Q4444_euler_implosion.cpp` comporte quatre blocs de quatre vitesses, pour la densité, les deux composantes de la quantité de mouvement et l'énergie, et place une paroi glissante sur chaque côté :

```{literalinclude} ../../../demos/LBM/new_D2Q4444_euler_implosion.cpp
:language: c++
:start-at: std::array<std::array<int, dim>, 16> velocities{};
:end-at: block_odd_axis);
:dedent: 4
```

Ces surcharges ne s'appliquent qu'aux étiquettes qui déclarent `lbm_bc_tag` : elles n'entrent donc jamais en concurrence avec le `make_bc` des conditions aux limites des volumes finis, qui s'appliquent aussi à `f` (voir {doc}`bc`).

```{doxygenfunction} samurai::make_bc(Field &field, const Vel &velocities)
```

```{doxygenfunction} samurai::make_bc(Field &field, const Vel &velocities, const Feq &f_wall)
```

```{doxygenfunction} samurai::make_bc(Field &field, const Vel &velocities, const std::vector<std::size_t> &block_sizes, const std::vector<int> &block_odd_axis)
```

```{doxygenfunction} samurai::make_bc(Field &field, const Vel &velocities, const Feq &f_wall, const std::vector<std::size_t> &block_sizes, const std::vector<int> &block_odd_axis)
```
