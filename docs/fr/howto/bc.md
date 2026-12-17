# Guide pratique : imposer des conditions aux limites sur un champ

Ce guide montre comment donner à un champ ses valeurs hors du domaine : une condition de Dirichlet ou de Neumann de valeur constante ou donnée par une fonction, une condition sur une partie du bord, une direction périodique, et une condition que vous écrivez vous-même.
Vous attachez chaque condition au champ avec `samurai::make_bc`, et {{ project }} l'applique aux cellules fantômes situées hors du domaine à chaque mise à jour de celles-ci.

## Avant de commencer

- Vous disposez d'un maillage et d'un champ défini sur ce maillage. Sinon, consultez le [guide pratique sur les maillages](mesh.md) et le [guide pratique sur les champs](field.md).
- Incluez `samurai/bc.hpp`.
- Une direction périodique se définit à la création du maillage, pas sur le champ : consultez [Rendre une direction périodique](#make-a-direction-periodic) avant de construire le maillage.

Les exemples de ce guide se trouvent dans `docs/source/howto/snippet/bc/`.
Chacun construit un maillage de 4 par 4 cellules sur le carré unité, attache des conditions, remplit les cellules fantômes et affiche la première couche de cellules fantômes le long de certains côtés du carré, avec le centre de chaque cellule fantôme et sa valeur.
Les cellules ont pour longueur $h = 0.25$ : les cellules fantômes du côté gauche ont donc leur centre en $x = -0.125$.

## Imposer une valeur : Dirichlet

Passez le type de condition en argument template et la valeur après le champ :

```{literalinclude} snippet/bc/bc_dirichlet_neumann.cpp
  :language: c++
  :start-at: // u = 0 on the left side
  :end-at: ->on(left);
  :dedent:
```

`samurai::Dirichlet<1>` fixe la valeur du champ sur la face de bord : la cellule fantôme reçoit $u_g = 2v - u_0$, où $v$ est la valeur imposée et $u_0$ la valeur de la cellule de bord, de sorte que la moyenne de $u_0$ et de $u_g$ vaut $v$.
Ici, `->on(left)` restreint la condition au côté gauche, comme l'explique [Appliquer une condition à une partie du bord](#apply-a-condition-to-part-of-the-boundary).
Sans `->on(...)`, la condition s'applique à tout le bord.

Pour un champ vectoriel, donnez une valeur par composante :

```{literalinclude} snippet/bc/bc_dirichlet_neumann.cpp
  :language: c++
  :start-at: // A vector field
  :end-at: (v, 0., 2.);
  :dedent:
```

Le nombre de valeurs doit être égal au nombre de composantes du champ ; dans le cas contraire, la compilation échoue.
`samurai::make_bc<samurai::Dirichlet<1>>(u)` sans valeur impose 0 sur chaque composante.

`samurai::Dirichlet<order>` accepte les ordres 1 à 4 et remplit `order` couches de cellules fantômes.
La configuration par défaut du maillage permet les ordres 1 et 2.
Pour l'ordre 3 ou 4, portez le rayon maximal du stencil du maillage à la valeur de l'ordre, avec `max_stencil_radius(3)` dans la configuration du maillage ou `--max-stencil-radius 3` en ligne de commande ; sinon, `make_bc` lève l'erreur décrite dans le [guide de dépannage](troubleshooting.md#boundary-condition-stencil-larger-than-the-mesh-allows).

## Imposer une valeur qui dépend de la position

Passez une fonction au lieu d'une constante.
Elle reçoit la normale sortante du bord, la cellule du domaine qui touche le bord et le centre de la face de bord, et renvoie la valeur :

```{literalinclude} snippet/bc/bc_dirichlet_neumann.cpp
  :language: c++
  :start-at: // u = y on the right side
  :end-at: ->on(right);
  :dedent:
```

Pour un champ vectoriel, la fonction renvoie un `samurai::Array<value_type, n_comp>`.

{{ project }} appelle la fonction pour chaque face de bord chaque fois qu'il remplit les cellules fantômes.
Pour imposer une valeur qui dépend du temps, capturez la variable de temps par référence, comme le fait `demos/FiniteVolume/heat_nonlinear.cpp` avec `[&]`.
Pour remplacer les conditions d'un champ, effacez-les avec `u.get_bc().clear()` puis attachez les nouvelles ; la même démo procède ainsi à chaque pas de temps.

## Imposer une dérivée normale : Neumann

`samurai::Neumann<1>` fixe la dérivée du champ selon la normale sortante du bord :

```{literalinclude} snippet/bc/bc_dirichlet_neumann.cpp
  :language: c++
  :start-at: // du/dn = 0
  :end-at: ->on(bottom, top);
  :dedent:
```

La cellule fantôme reçoit $u_g = u_0 + h\,v$, où $v$ est la valeur de la condition et $h$ la longueur de la cellule.
La dérivée est prise selon la normale **sortante** : pour $u(x) = x$ sur $[0, 1]$, les valeurs correspondantes sont $v = -1$ sur le côté gauche et $v = 1$ sur le côté droit.
Seul l'ordre 1 existe.

## Vérifier les valeurs des cellules fantômes

Remplissez les cellules fantômes avec `samurai::update_ghost_mr`, puis lisez-les sur les cellules `reference` du maillage, qui incluent les cellules fantômes.
La fonction `print_ghosts` des exemples affiche la première couche de cellules fantômes sur un côté du carré unité :

```{literalinclude} snippet/bc/print_ghosts.hpp
  :language: c++
  :start-at: // Print the first layer
```

Pour `bc_dirichlet_neumann.cpp`, où $u = 1$ et $\mathbf{v} = (1, 1)$ dans chaque cellule :

```bash
./bc_dirichlet_neumann
```

```{literalinclude} snippet/bc/bc_dirichlet_neumann_output.txt
  :language: text
```

Les mêmes valeurs sur le maillage, en regard de la condition de chaque côté :

```{diagram}
:figure: ghost_values

Les cellules fantômes que le programme affiche pour $u$ et $\mathbf{v}$ sur les 4 par 4 cellules.
Chaque face du bord, en [rouge]{.sm-red}, porte une condition qui écrit la cellule fantôme située au-delà, teintée de rouge.
`print_ghosts` ignore les cellules fantômes des coins, qui ne se trouvent sur aucun côté ; aucune condition ne les écrit, et la [référence des conditions aux limites](../reference/bc.md#ghosts-beyond-the-condition) explique comment elles sont remplies.
```

- Sur le côté gauche, $u_g = 2 \times 0 - 1 = -1$ : la valeur sur la face est 0.
- Sur le côté droit, $u_g = 2y - 1$ à la hauteur $y$ de chaque face.
- Sur les côtés inférieur et supérieur, la dérivée normale nulle recopie la valeur de la cellule, 1.
- Pour `v`, chaque composante suit sa propre valeur sur chaque côté : $2 \times 0 - 1 = -1$ et $2 \times 2 - 1 = 3$.

Vous n'avez pas à mettre à jour vous-même les cellules fantômes avant un schéma de volumes finis : un schéma explicite met à jour les cellules fantômes de son champ d'entrée lorsqu'elles ne sont plus à jour.
Avant une boucle de votre cru qui lit les cellules fantômes, appelez `samurai::update_ghost_mr`.
Sur un maillage adapté, la mise à jour applique les conditions à chaque niveau qui contient des cellules.

## Appliquer une condition à une partie du bord

`->on(...)`, appelé sur le pointeur que renvoie `make_bc`, restreint la condition à une région du bord.
La région peut être donnée de trois façons.

### Par côté

Passez une ou plusieurs normales sortantes, sous forme de valeurs `samurai::DirectionVector<dim>` : en 2D, `{-1, 0}` pour le côté gauche, `{1, 0}` pour le côté droit, `{0, -1}` pour le bas et `{0, 1}` pour le haut.
L'exemple ci-dessus utilise `->on(left)`, `->on(right)` et `->on(bottom, top)`.

### Par position

Passez un prédicat sur le centre des faces de bord : il prend les coordonnées `x` du centre d'une face et renvoie `true` pour les faces de la région.
`->on(samurai::make_bc_region(mesh, predicate))` est équivalent ; cette forme construit la région comme un objet que vous pouvez conserver et passer à plusieurs conditions.

```{literalinclude} snippet/bc/bc_regions.cpp
  :language: c++
  :start-at: // u = 0 on the whole boundary
  :end-at: ->on(upper);
  :dedent:
```

Les conditions d'un champ s'appliquent dans l'ordre où vous les attachez : là où deux régions se recouvrent, c'est la dernière condition attachée qui fixe les cellules fantômes.
Ici, la première condition couvre tout le bord et la seconde la remplace là où $y > 0.5$.
La sortie montre $u_g = 0$ sur la moitié inférieure du côté gauche et $u_g = 2 \times 1 - 0 = 2$ sur la moitié supérieure :

```{literalinclude} snippet/bc/bc_regions_output.txt
  :language: text
  :end-before: w, left
```

### Par cellules

Passez une expression ensembliste : la condition s'applique aux cellules de l'ensemble qui touchent le bord, sur chaque côté qu'elles touchent.
L'exemple sélectionne la colonne de cellules le long du côté gauche :

```{literalinclude} snippet/bc/bc_regions.cpp
  :language: c++
  :start-at: // w = 1 on the boundary
  :end-at: ->on(left_column);
  :dedent:
```

Les cellules en bas à gauche et en haut à gauche de la colonne touchent aussi les côtés inférieur et supérieur : la condition y remplit donc aussi leurs cellules fantômes :

```{literalinclude} snippet/bc/bc_regions_output.txt
  :language: text
  :start-at: w, left
```

```{diagram}
:figure: column_region

La région `left_column` est grisée.
Ses faces sur le bord, en [rouge]{.sm-red}, se trouvent sur les côtés gauche, inférieur et supérieur, et la condition écrit les cellules fantômes situées au-delà, teintées de rouge.
Les autres cellules fantômes gardent leur valeur, 0 ; les cellules fantômes des coins sont vides, comme dans le schéma précédent.
```

Les cellules fantômes hors de la région gardent leur valeur antérieure : aucune condition ne les écrit.
Couvrez tout le bord avec des conditions, comme le fait l'exemple précédent avec son premier `make_bc`, à moins que votre schéma ne lise jamais ces cellules fantômes.

## Rendre une direction périodique

La périodicité est une propriété du maillage.
Définissez-la dans la configuration du maillage, avant de créer celui-ci :

```{literalinclude} snippet/bc/bc_periodic.cpp
  :language: c++
  :start-at: // Periodic in x
  :end-at: make_mesh
  :dedent:
```

`periodic(true)` rend toutes les directions périodiques, et `periodic({true, false})` seulement la direction x.
Les cellules fantômes d'une direction périodique reçoivent les valeurs des cellules du côté opposé du domaine.
Une condition attachée au champ n'est pas appliquée dans une direction périodique : vous pouvez donc conserver un seul appel à `make_bc` pour tout le bord.
Avec $u = x$ et une condition de Dirichlet de valeur 0 :

```{literalinclude} snippet/bc/bc_periodic_output.txt
  :language: text
```

Les cellules fantômes de gauche contiennent la valeur de la dernière colonne ($x = 0.875$), celles de droite la valeur de la première colonne ($x = 0.125$), et celles du bas suivent la condition de Dirichlet, $u_g = -x$.

Un domaine construit à partir de plusieurs boîtes avec un `DomainBuilder` ne peut pas être périodique, comme l'explique le [guide de dépannage](troubleshooting.md).

## Écrire votre propre condition

Lorsque ni Dirichlet ni Neumann ne conviennent, écrivez une classe dérivée de `samurai::Bc<Field>`.
L'exemple implémente la condition de Robin $u + \partial u / \partial \mathbf{n} = g$, discrétisée sur la face de bord sous la forme

$$
\frac{u_0 + u_g}{2} + \frac{u_g - u_0}{h} = g.
$$

```{literalinclude} snippet/bc/bc_custom.cpp
  :language: c++
  :start-at: // Robin condition
  :end-before: int main
```

1. Commencez la classe par `INIT_BC(Name, stencil_size)`.
   Cette macro déclare les constructeurs et les types qu'utilisent les autres membres : `stencil_t`, `constant_stencil_size_t`, `stencil_cells_t`, `apply_function_t`, `value_t` et `direction_t`.
   La condition remplit `stencil_size / 2` couches de cellules fantômes, ici une seule.
2. Renvoyez le stencil depuis `get_stencil`, écrit pour le côté droit du domaine : `{0, 0}` est la cellule de bord et `{1, 0}` la cellule fantôme voisine.
   {{ project }} le fait pivoter pour les autres côtés.
   Gardez `{0, 0}` dans le stencil si la condition prend une valeur donnée par une fonction, car la fonction reçoit cette cellule.
3. Renvoyez depuis `get_apply_function` une fonction qui écrit les cellules fantômes.
   Elle reçoit le champ, les cellules du stencil dans l'ordre du stencil et la valeur de la condition sur cette face.
4. Déclarez une étiquette dotée d'un alias template membre `impl_t`, comme le fait `samurai::Dirichlet`, pour que `make_bc<Robin>` fonctionne comme `make_bc<samurai::Dirichlet<1>>`.
   Sans étiquette, passez directement le template de classe : `samurai::make_bc<RobinImpl>(u, g)`, comme le fait `demos/FiniteVolume/advection_2d_user_bc.cpp`.

Attachez-la comme n'importe quelle autre condition.
Avec $u = x$, la valeur $g = u + \partial u / \partial \mathbf{n}$ vaut $x + n_x$, où $n_x$ est la composante x de la normale sortante :

```{literalinclude} snippet/bc/bc_custom.cpp
  :language: c++
  :start-at: // g = u + du/dn
  :end-at: make_bc<Robin>
  :dedent:
```

La discrétisation est exacte pour une fonction linéaire : chaque cellule fantôme doit donc contenir $x$ en son propre centre :

```{literalinclude} snippet/bc/bc_custom_output.txt
  :language: text
```

```{important}
Les schémas implicites assemblés avec PETSc n'écrivent les équations de bord que pour `samurai::Dirichlet` et `samurai::Neumann`.
Ils ignorent toute autre condition avec le message `Unknown boundary condition type. Only Dirichlet and Neumann are implemented at the moment.`
Une condition que vous écrivez vous-même fonctionne avec les schémas explicites et avec les mises à jour des cellules fantômes, mais pas dans une matrice assemblée par `samurai::petsc::make_solver`.
```

## Voir aussi

- La {doc}`référence des conditions aux limites <../reference/bc>`, pour la liste complète des conditions, le traitement des coins et des cellules fantômes au-delà de la condition, et les conditions de Boltzmann sur réseau.
- L'{doc}`API des conditions aux limites <../api/bc>`, pour les classes et les fonctions.
- {doc}`petsc`, pour résoudre un schéma implicite, dont le champ inconnu exige des conditions de Dirichlet ou de Neumann.
- {doc}`fv_scheme`, pour écrire un schéma de volumes finis qui lit les cellules fantômes que remplissent ces conditions.
- {doc}`troubleshooting`, pour les erreurs portant sur la taille des stencils et les couches de cellules fantômes.
