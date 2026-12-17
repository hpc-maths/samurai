# Schémas volumes finis

Le module volumes finis de {{ project }} construit des schémas volumes finis sur des maillages adaptés.
Il fournit des opérateurs discrets prêts à l'emploi (diffusion, convection, gradient, divergence et d'autres, listés dans [Implémentations disponibles](#available-implementations)) et vous permet de définir vos propres fonctions de flux.
Pour écrire votre propre schéma pas à pas, suivez le {doc}`guide pratique sur les schémas volumes finis <../howto/fv_scheme>`.

Pour l'utiliser, incluez

```c++
#include <samurai/schemes/fv.hpp>
```

Les solveurs fondés sur PETSc (`samurai::petsc::solve`, `samurai::petsc::make_solver`) sont disponibles lorsque le programme est compilé avec `SAMURAI_WITH_PETSC` défini.

(fv-principle)=

## Principe des volumes finis

Dans la méthode des volumes finis (VF), les valeurs calculées sont des moyennes des grandeurs physiques sur des volumes de contrôle.
Le système d'équations est donc intégré sur chaque volume de contrôle $V$.
Soit $u$ un champ conservatif et $\mathcal{D}(u)$ un terme différentiel à intégrer sur $V$.
Pour garantir la conservation du flux, l'intégrale sur $V$ est réécrite comme une somme de flux à travers les faces de $V$ :

$$
\int_V \mathcal{D}(u) = \int_{\partial V} \mathcal{F}(u),
$$

où $\mathcal{F}$ est la fonction de flux associée au terme différentiel $\mathcal{D}$.
Pour chaque terme différentiel, l'expression de $\mathcal{F}$ découle du théorème de Green ou de l'un de ses corollaires.
Par exemple, si $\mathcal{D}(u) = \Delta u$, alors $\mathcal{F}(u) = \nabla u\cdot \mathbf{n}$,
où $\mathbf{n}$ est le vecteur unitaire normal à $\partial V$ sortant de $V$.
Dans le cadre discret, $\partial V$ est un ensemble de faces,
et sur chaque face $F$, le flux $\mathcal{F}(u)$ est approché par un équivalent discret $\mathcal{F}_h(u_h)$.
Cette approximation est constante sur chaque face, de sorte que l'intégrale devient

$$
\int_{\partial V} \mathcal{F}(u) = \sum_{F\subset \partial V}\int_F \mathcal{F}(u) \approx \sum_{F\subset \partial V} |F| \mathcal{F}_h(u_h)_{|F}.
$$

À partir d'un maillage {{ project }} et d'une implémentation de $\mathcal{F}_h(u_h)$, le module volumes finis construit un opérateur différentiel discret
qui peut être appelé comme une fonction dans un contexte explicite, ou passé à un solveur dans un contexte implicite.
À l'exécution, il parcourt toutes les interfaces $F$ entre cellules et calcule le flux $\mathcal{F}_h(u_h)_{|F}$ à travers chacune d'elles.

```{diagram}
:figure: face_fluxes

À gauche, la face $F$ entre deux cellules de même niveau, traversée par son flux.
À droite, un saut de niveau en 2D : la cellule $V_L$ de niveau $l$ fait face à deux cellules de niveau $l + 1$.
Chaque face fine a son propre flux, calculé entre la cellule fine $V_R$ et une cellule fantôme $G$ de niveau $l + 1$ contenue dans $V_L$.
```

Soient $V_L$ et $V_R$ les deux cellules qui partagent la face $F$, ordonnées selon la direction cartésienne correspondante
(dans la direction x, $V_L$ et $V_R$ sont les cellules de gauche et de droite).
Les contributions de la face à ces cellules sont

$$
\begin{aligned}
\mathcal{C}_L &:= \;\;\; \frac{|F|}{|V_L|} \mathcal{F}_h(u_h)_{|F}, \\
\mathcal{C}_R &:=      - \frac{|F|}{|V_R|} \mathcal{F}_h(u_h)_{|F}.
\end{aligned}
$$

Le flux $\mathcal{F}_h(u_h)_{|F}$ est calculé une seule fois et sert aux deux contributions.

```{remark}
La conservation du flux exige que le flux dans un sens soit l'opposé du flux dans l'autre sens.
{{ project }} accepte aussi deux flux $\mathcal{F}_h^+(u_h)_{|F}$ et $\mathcal{F}_h^-(u_h)_{|F}$ avec $\mathcal{F}_h^-(u_h)_{|F} \neq -\mathcal{F}_h^+(u_h)_{|F}$ :
voir {ref}`schémas non conservatifs <non_conservative_schemes>`.
```

Là où se produit un saut de niveau entre les niveaux $l$ et $l + 1$, le flux est calculé au niveau $l + 1$, de sorte qu'il est toujours calculé entre deux cellules de même longueur (à droite de la figure ci-dessus).
Chaque face d'une cellule fine est une face $F$, avec $|F| = h_{l+1}^{\mathrm{dim}-1}$, où $h_{l+1}$ est la longueur des cellules de niveau $l + 1$ et $\mathrm{dim}$ la dimension de l'espace.
Une cellule grossière fait donc face à deux faces fines en 2D et à quatre en 3D, et reçoit une contribution de chacune.
Le stencil est lu au niveau $l + 1$, son origine étant la cellule de niveau $l + 1$ à gauche de la face : du côté grossier, les cellules qu'il lit sont des cellules fantômes de niveau $l + 1$ contenues dans la cellule grossière.

$V_L$ et $V_R$ désignent toujours des cellules réelles dans les formules de $\mathcal{C}_L$ et $\mathcal{C}_R$.
Lorsque la cellule grossière est à gauche, la contribution de chaque face fine à cette cellule est

$$
\mathcal{C}_L = \frac{h_{l+1}^{\mathrm{dim}-1}}{h_l^{\mathrm{dim}}} \mathcal{F}_h(u_h)_{|F}.
$$

L'option de ligne de commande `--finer-level-flux`, qui vaut 0 par défaut, calcule les flux sur un niveau plus fin.
Avec une valeur $n > 0$, une face dont le côté le plus fin est au niveau $k$ est découpée en faces de niveau $\min(k + n, \mathrm{max\_level})$, et avec une valeur négative en faces du niveau maximal ; chacune de ces faces reçoit son propre flux, calculé à partir de valeurs du stencil prédites depuis les cellules de niveau $k$, et $|F|$ est sa mesure.
L'option s'applique aux faces intérieures de tous les niveaux, et uniquement aux schémas `SchemeType::NonLinear` : les types de schémas linéaires et les flux de bord l'ignorent.
Pour un schéma non linéaire, elle agit sur l'application explicite du schéma et sur le résidu d'une résolution implicite, que `samurai::petsc::solve` calcule avec cette application explicite.
L'assemblage de la matrice jacobienne l'ignore et calcule les flux sur les faces décrites plus haut.
Lorsque l'option est activée, la jacobienne n'est donc pas la dérivée du résidu, et l'itération de Newton perd sa convergence quadratique : sur un pas de diffusion non linéaire en 1D avec les niveaux 4 et 5, elle demande 52 itérations au lieu de 3, plus que la limite par défaut `-snes_max_it 50`.
L'option `-snes_mf` calcule la jacobienne à partir du résidu et ramène ce nombre à 3.
Un opérateur discret non linéaire `D` peut aussi la régler pour lui-même, avec `D.finer_level_flux() = n` ou `D.enable_max_level_flux(true)`.

```{remark}
Les contributions sont divisées par la mesure de la cellule correspondante.
Au lieu de $\int_V \mathcal{D}(u)$, l'opérateur discret calcule $\frac{1}{|V|} \int_V \mathcal{D}(u)$,
de sorte que les termes sources discrets n'ont pas à être multipliés par les mesures des cellules.
```

## Schémas fondés sur les flux

Un schéma fondé sur les flux est décrit par un type de schéma (`samurai::SchemeType`), une configuration statique (`samurai::FluxConfig`) et le flux à travers les faces de chaque direction cartésienne (`samurai::FluxDefinition`).
`samurai::make_flux_based_scheme` transforme la définition du flux en opérateur discret.
Le {doc}`guide pratique sur les schémas volumes finis <../howto/fv_scheme>` écrit de tels schémas pas à pas et les vérifie par comparaison avec ceux que fournit la bibliothèque.
La page {doc}`fonctionnement interne des schémas fondés sur les flux <flux_based_schemes>` décrit comment les classes de schémas évaluent les flux, avec ou sans tables de flux et noyaux de flux.

### samurai::SchemeType

```c++
enum class SchemeType
{
    NonLinear,
    LinearHeterogeneous,
    LinearHomogeneous
};
```

| Valeur | Flux | La fonction de flux renvoie | Solveur implicite |
| --- | --- | --- | --- |
| `LinearHomogeneous` | linéaire par rapport au champ, coefficients qui ne dépendent que de la longueur des cellules | les coefficients des valeurs du stencil | linéaire (KSP) |
| `LinearHeterogeneous` | linéaire par rapport au champ, coefficients variables en espace | les coefficients des valeurs du stencil | linéaire (KSP) |
| `NonLinear` | toute fonction des valeurs du stencil | la valeur du flux | Newton (SNES) |

Les coefficients d'un schéma `LinearHomogeneous` sont calculés une fois par niveau du maillage et réutilisés pour toutes les faces de ce niveau.
Les coefficients d'un schéma `LinearHeterogeneous` sont calculés pour chaque face.

### samurai::FluxConfig

```c++
template <SchemeType scheme_type,
          std::size_t stencil_size,
          class output_field_type,
          class input_field_type,
          class parameter_field_type = void*>
struct FluxConfig;
```

| Paramètre template | Signification |
| --- | --- |
| `scheme_type` | une valeur de `samurai::SchemeType` |
| `stencil_size` | le nombre de cellules que lit le flux d'une face, 2 pour un flux entre les deux cellules de la face |
| `output_field_type` | le type du champ que renvoie le schéma |
| `input_field_type` | le type du champ auquel s'applique le schéma |
| `parameter_field_type` | le type d'un champ que la fonction de flux lit en plus du champ d'entrée, par exemple un champ de vitesse ; `void*` s'il n'y en a pas. Voir [Champs de paramètres](#parameter-fields). |

`FluxConfig` expose ces paramètres sous les noms `scheme_type`, `stencil_size`, `output_field_t`, `input_field_t` et `parameter_field_t`, ainsi que `has_parameter_field` et la dimension de l'espace `dim`.
Les champs de sortie et d'entrée peuvent avoir des nombres de composantes différents : le gradient d'un champ scalaire a autant de composantes que la dimension de l'espace.

La taille du stencil borne le rayon du stencil pour lequel le maillage doit fournir des cellules fantômes.
Un opérateur discret dont le `stencil_size` dépasse le `max_stencil_size()` de la configuration du maillage échoue lors de son application (voir [Erreurs](#errors)).

(stencil-configuration)=

### Stencils

Le flux dans la direction `d` est calculé entre une cellule et sa voisine selon le vecteur unitaire cartésien de `d` : en 2D, de gauche à droite et de bas en haut.
Le stencil est un tableau de vecteurs de direction issus de la cellule d'origine.
La cellule d'origine est la cellule à gauche de la face dans la direction horizontale et la cellule du bas dans la direction verticale ; elle est représentée par le vecteur nul `{0,0}` (ou `{0,0,0}` en 3D).
Par exemple, dans la direction x, le stencil `{{0,0}, {1,0}}` désigne la cellule d'origine et sa voisine de droite.

```{diagram}
:figure: stencil_offsets

Un stencil de quatre cellules dans chaque direction, autour de la face rouge ; la cellule d'origine est grisée et hachurée en rouge le long de ses côtés.
```

Sur cette figure, le flux à la face rouge lit quatre cellules, et la flèche indique son orientation.
Chaque cellule est étiquetée par le vecteur de direction qui la désigne : les stencils sont `{{-1,0}, {0,0}, {1,0}, {2,0}}` dans la direction x et `{{0,-1}, {0,0}, {0,1}, {0,2}}` dans la direction y.
La fonction de flux reçoit les cellules et les valeurs du stencil dans l'ordre du stencil configuré.

Deux fonctions utilitaires construisent des stencils en ligne dans n'importe quelle direction :

| Fonction utilitaire | Stencil |
| --- | --- |
| `samurai::line_stencil<dim, d>(i_0, i_1, ...)` | les cellules situées aux décalages `i_0, i_1, ...` à partir de la cellule d'origine selon la direction `d` |
| `samurai::line_stencil_from<dim, d, size>(i_0)` | `size` cellules consécutives selon la direction `d`, à partir du décalage `i_0` |

`samurai::line_stencil<dim, 0>(-1, 0, 1, 2)` et `samurai::line_stencil_from<dim, 0, 4>(-1)` construisent tous deux le stencil de la direction x de la figure.

Si le stencil n'est pas défini, `FluxDefinition` utilise `samurai::line_stencil_from<dim, d, stencil_size>(-stencil_size / 2 + 1)`.
Si `stencil_size` est pair, les cellules sont réparties également de part et d'autre de la face ; s'il est impair, il y a une cellule de plus du côté positif.

```{diagram}
:figure: default_stencils

Les stencils par défaut de tailles 2, 3, 4 et 6 dans la direction x, avec la cellule d'origine en rouge et le rayon du stencil compté depuis la face.
```

Le rayon du stencil d'un stencil par défaut est `stencil_size / 2`, arrondi à l'entier supérieur : le rayon de stencil maximal du maillage doit valoir au moins cette valeur.

Si les cellules que lit un flux dépendent d'une valeur connue seulement à l'exécution (par exemple le signe de la vitesse dans les schémas décentrés amont ou WENO), le stencil contient toutes les cellules que le flux peut lire et la fonction de flux choisit celles qu'elle utilise.

### samurai::FluxDefinition

`samurai::FluxDefinition<cfg>` contient une définition du flux normal par direction cartésienne positive ; `flux[d]` est la définition dans la direction `d`.
Chacune possède les membres suivants :

| Membre | Types de schémas | Contenu |
| --- | --- | --- |
| `direction` | tous | le vecteur unitaire de la direction `d`, défini par le constructeur |
| `stencil` | tous | le stencil du flux, voir [Stencils](#stencils) |
| `cons_flux_function` | tous | la fonction de flux conservatif |
| `cons_jacobian_function` | `NonLinear` | la dérivée du flux conservatif par rapport aux valeurs du stencil |
| `flux_function` | `NonLinear` | la fonction de flux non conservatif, voir [Flux non conservatifs](#non-conservative-fluxes) |
| `jacobian_function` | `NonLinear` | la dérivée du flux non conservatif |

Le constructeur par défaut définit le stencil par défaut et aucune fonction.
`FluxDefinition<cfg>(f)` définit en plus `f` comme `cons_flux_function` dans chaque direction.

`samurai::make_flux_based_scheme` copie la définition du flux dans l'opérateur discret, si bien que l'opérateur discret peut survivre à l'objet `FluxDefinition`.
Les fonctions sont copiées elles aussi, avec ce qu'elles capturent : une fonction qui capture une variable locale par référence ne doit pas survivre à cette variable.

(lin_homog_operators)=

### Fonctions de flux

La signature de `cons_flux_function` dépend du type de schéma :

| Type de schéma | Signature |
| --- | --- |
| `LinearHomogeneous` | `void(samurai::FluxStencilCoeffs<cfg>& c, double h)` |
| `LinearHeterogeneous` | `void(samurai::FluxStencilCoeffs<cfg>& c, const samurai::StencilData<cfg>& data)` |
| `NonLinear` | `void(samurai::FluxValue<cfg>& flux, const samurai::StencilData<cfg>& data, const samurai::StencilValues<cfg>& u)` |

#### Schémas linéaires

Une fonction de flux linéaire ne calcule pas le flux lui-même : elle renvoie les coefficients $(c_i)_i$ de la combinaison linéaire

```{math}
:label: linear_comb

\mathcal{F}_h(u_h)_{|F} := \sum_i c_i u_i, \qquad \text{ where } u_i := (u_h)_{|V_i},
```

où $(V_i)_i$ sont les cellules du stencil.
Dans un contexte explicite, ce sont les coefficients de cette combinaison ; dans un contexte implicite, ils sont insérés dans la matrice du système linéaire.

`samurai::FluxStencilCoeffs<cfg>` est un tableau de taille fixe contenant un coefficient par cellule du stencil.
Chaque `c[i]` est une matrice `xtensor` de taille `output_n_comp x input_n_comp`, les nombres de composantes des champs de sortie et d'entrée : `c[i](k, l)` est le coefficient de la composante `l` de l'entrée dans la composante `k` du flux.
Lorsque les deux champs sont des champs scalaires, `c[i]` se réduit à un scalaire (typiquement `double`), sans accesseur ni fonction `xtensor`.

Une fonction de flux `LinearHomogeneous` reçoit la longueur des cellules `h`, seule grandeur dont ses coefficients peuvent dépendre.
Les autres paramètres constants sont capturés par la fonction.

(lin_heter_operators)=

#### Schémas linéaires hétérogènes

Une fonction de flux `LinearHeterogeneous` reçoit un `samurai::StencilData<cfg>` au lieu de la longueur des cellules :

| Membre de `StencilData` | Contenu |
| --- | --- |
| `cells` | les cellules du stencil de calcul, dans l'ordre du stencil configuré |
| `cell_length` | la longueur de ces cellules |

La fonction de flux lit ses paramètres dans ces cellules.

````{warning}
Les cellules sont celles du stencil *de calcul*, et non les deux cellules réelles de part et d'autre de la face.
Là où se produit un saut de niveau, au moins une des cellules de calcul est une cellule fantôme,
si bien que les paramètres doivent avoir des valeurs dans les cellules fantômes.
Un paramètre matériau peut être défini sur toutes les cellules, cellules fantômes comprises, par une boucle sur les cellules `reference` :

```c++
using mesh_id_t = decltype(mesh)::mesh_id_t;

auto set_param = [&](auto& cell)
{
    param[cell] = cell.center(0) < 0 ? 1. : 10.;
};
samurai::for_each_cell(mesh[mesh_id_t::reference], set_param);
```

Pour un champ calculé utilisé comme paramètre (par exemple un champ de vitesse calculé à partir des équations de Navier-Stokes),
mettez à jour ses cellules fantômes avec `samurai::update_ghost_mr(param);` (ou `samurai::update_ghost(param);` sur un maillage AMR),
ou déclarez-le comme [champ de paramètres](#parameter-fields) afin que l'opérateur discret les mette à jour.
````

#### Schémas non linéaires

Une fonction de flux `NonLinear` calcule le flux à partir des valeurs du stencil :

| Type | Contenu |
| --- | --- |
| `samurai::FluxValue<cfg>` | le flux, un tableau de `output_n_comp` valeurs, ou un scalaire si le champ de sortie est un champ scalaire |
| `samurai::StencilData<cfg>` | les cellules du stencil de calcul et leur longueur, comme pour les schémas hétérogènes |
| `samurai::StencilValues<cfg>` | les valeurs du champ d'entrée dans les cellules du stencil, dans l'ordre du stencil configuré |

### Fonction jacobienne

Un schéma non linéaire implicite est résolu par une méthode de Newton, qui a besoin de la matrice jacobienne du flux par rapport aux valeurs du stencil.
Elle est donnée par `cons_jacobian_function`, à côté de `cons_flux_function`.
Sa signature est

```c++
void(samurai::StencilJacobian<cfg>& jac,
     const samurai::StencilData<cfg>& data,
     const samurai::StencilValues<cfg>& field)
```

`jac[i]` est la dérivée du flux par rapport aux valeurs de la `i`-ème cellule du stencil :
une matrice de taille `output_n_comp x input_n_comp`, qui se réduit à un scalaire lorsque les deux champs sont des champs scalaires.
Sans fonction jacobienne, l'application explicite fonctionne, mais l'assemblage implicite échoue (voir [Erreurs](#errors)).
L'option PETSc `-snes_mf` (jacobienne sans matrice) permet de résoudre sans elle. `-snes_fd` (jacobienne par différences finies) ne fonctionne pas avec le solveur direct par défaut : le résidu ne dépend pas des inconnues des cellules fantômes, si bien que la matrice y a des lignes nulles et que la factorisation échoue sur un pivot nul ([#625](https://github.com/hpc-maths/samurai/issues/625)).

(parameter_field)=

### Champs de paramètres

Le cinquième paramètre template de `FluxConfig` déclare le type d'un champ de paramètres.
Une fois l'opérateur discret créé, `set_parameter_field` enregistre le champ lui-même :

```c++
auto conv = samurai::make_flux_based_scheme(upwind);
conv.set_parameter_field(a); // conv keeps the ghosts of a up to date
```

L'opérateur discret met alors à jour les cellules fantômes du champ de paramètres, si elles ne sont pas à jour, avant d'appliquer le schéma explicitement,
et avant l'assemblage implicite d'un schéma non linéaire ou hétérogène.
La mise à jour remplit les cellules fantômes à partir des valeurs des cellules et applique les conditions aux limites attachées au champ de paramètres.
Un opérateur discret a au plus un champ de paramètres.

(non_conservative_schemes)=

### Flux non conservatifs

Les simulations d'écoulements diphasiques fournissent des exemples de schémas non conservatifs : le schéma est conservatif dans chaque phase, mais des flux non conservatifs peuvent être calculés à l'interface entre les phases.
Les contributions d'une face $F$ à ses cellules $V_L$ et $V_R$ sont alors

$$
\begin{aligned}
\mathcal{C}_L &:= \frac{|F|}{|V_L|} \mathcal{F}_h^+(u_h)_{|F}, \\
\mathcal{C}_R &:= \frac{|F|}{|V_R|} \mathcal{F}_h^-(u_h)_{|F},
\end{aligned}
$$

où l'égalité $\mathcal{F}_h^-(u_h)_{|F} = -\mathcal{F}_h^+(u_h)_{|F}$ n'est pas nécessairement vérifiée.

Un schéma conservatif définit $\mathcal{F}_h(u_h)_{|F}$ par `cons_flux_function`.
Un schéma non conservatif définit à la fois $\mathcal{F}_h^+(u_h)_{|F}$ et $\mathcal{F}_h^-(u_h)_{|F}$ par `flux_function`, dont la signature est celle de `cons_flux_function` avec un `samurai::FluxValuePair<cfg>` au lieu d'un `samurai::FluxValue<cfg>` :
`flux[0]` est $\mathcal{F}_h^+(u_h)_{|F}$, ajouté à $V_L$, et `flux[1]` est $\mathcal{F}_h^-(u_h)_{|F}$, ajouté à $V_R$.
Les flux non conservatifs ne sont disponibles qu'avec `SchemeType::NonLinear` : les définitions de flux des types de schémas linéaires n'ont pas de membre `flux_function`.

Si `flux_function` n'est pas défini, il est déduit de `cons_flux_function`, avec `flux[1] = -flux[0]`.
Pour les schémas implicites, l'équivalent pour la jacobienne est `jacobian_function`, qui remplit un `samurai::StencilJacobianPair<cfg>` ;
s'il n'est pas défini, il est déduit de `cons_jacobian_function`.

### Création et utilisation de l'opérateur discret

`samurai::make_flux_based_scheme(flux_definition)` crée l'opérateur discret.
`samurai::make_divergence(flux_definition)` en est un alias, fourni pour la lisibilité lorsque le schéma est la divergence d'un flux, puisque

$$
\int_V \nabla\cdot f(u) = \int_{\partial V} f(u) \cdot \mathbf{n}.
$$

L'opérateur discret `D` s'applique dans un contexte explicite

```c++
auto v = D(u);
```

ou dans un contexte implicite

```c++
// Right-hand side
auto rhs = samurai::make_scalar_field<double>("rhs", mesh, 0.);
// Solves the equation D(u) = rhs
samurai::petsc::solve(D, u, rhs);
```

`samurai::petsc::solve` utilise un solveur linéaire pour les types de schémas linéaires et un solveur non linéaire (Newton) pour `SchemeType::NonLinear`.
Les deux solveurs exigent des conditions aux limites attachées au champ inconnu ; le {doc}`guide pratique PETSc <../howto/petsc>` décrit les solveurs.
L'opérateur discret s'appelle « (unnamed) » sauf si vous appelez `D.set_name("...")` ; ce nom apparaît dans les messages d'erreur et les chronomètres.

```{remark}
Les cellules et les valeurs de champ passées à la fonction de flux sont celles du stencil *de calcul*, et non les deux cellules réelles de part et d'autre de la face.
Là où se produit un saut de niveau, au moins une des cellules de calcul est une cellule fantôme.
Les cellules fantômes du champ d'entrée doivent donc avoir des valeurs.
`D(u)` les met à jour avant de calculer les flux, si elles ne sont pas à jour :
il appelle `samurai::update_ghost` sur un maillage AMR et `samurai::update_ghost_mr` sur les autres maillages.
L'assemblage implicite d'un schéma non linéaire ou hétérogène fait de même pour le champ inconnu.
Les cellules fantômes de tout autre champ lu par la fonction de flux ne sont mises à jour que si ce champ est déclaré comme [champ de paramètres](#parameter-fields).
```

(fv-available-implementations)=

## Implémentations disponibles

Les fonctions suivantes sont déclarées dans `samurai/schemes/fv.hpp` et dans les en-têtes qu'il inclut.
`Field` désigne le type du champ auquel s'applique l'opérateur discret.

| Fonction | Opérateur discret | Type de schéma | Taille du stencil |
| --- | --- | --- | --- |
| `make_flux_based_scheme(flux_definition)` | flux défini par l'utilisateur | donné par `cfg` | donnée par `cfg` |
| `make_divergence(flux_definition)` | alias de `make_flux_based_scheme` | donné par `cfg` | donnée par `cfg` |
| `make_cell_based_scheme<cfg>()` | schéma local défini par l'utilisateur (voir {doc}`local_schemes`) | donné par `cfg` | donnée par `cfg` |
| `make_diffusion_order2<Field>(...)` | $-\nabla\cdot(K\nabla u)$ | linéaire homogène ou hétérogène | 2 |
| `make_multi_diffusion_order2<Field>(K)` | $-\nabla\cdot(K_i\nabla u_i)$ par composante | linéaire homogène | 2 |
| `make_laplacian_order2<Field>()` | $\Delta u$ | linéaire homogène | 2 |
| `make_diffusion_cell_based<Field>()` | $-\Delta u$, par cellule | linéaire homogène | étoile, rayon 1 |
| `make_diffusion_cell_based_nonlin<Field>()` | $-\Delta u$, par cellule | non linéaire | étoile, rayon 1 |
| `make_convection_upwind<Field>(...)` | convection, décentrée amont | linéaire ou non linéaire | 2 |
| `make_convection_weno5<Field>(...)` | convection, WENO5 | non linéaire | 6 |
| `make_convection_smooth_rusanov_incompressible<Field>(...)` | convection, Rusanov lissé | non linéaire | 2 |
| `make_dual_convection_smooth_rusanov_incompressible<Field, VelocityField>(u)` | jacobienne de la convection de Rusanov lissé par rapport à la vitesse | non linéaire | 2 |
| `make_gradient_order2<Field>()` | $\nabla u$ | linéaire homogène | 2 |
| `make_divergence_order2<Field>()` | $\nabla\cdot\mathbf{u}$ | linéaire homogène | 2 |
| `make_identity<Field>()` | identité | linéaire homogène | 1 |
| `make_zero_operator<Field>()`, `make_zero_operator<OutputField, InputField>()` | nul | linéaire homogène | 1 |
| `make_buoyancy<VelocityField, TemperatureField>(factor)` | $T \mapsto -\text{factor}\, T\, \mathbf{e}_y$ | linéaire homogène | 1 |
| `make_operator_sum(operators...)` | somme d'opérateurs discrets qui ne peuvent pas être fusionnés | donné par les opérateurs discrets sommés | la plus grande parmi les opérateurs discrets sommés |
| `make_gradient<Field>()` | **obsolète** : utilisez `make_gradient_order2` | | |
| `make_divergence<Field>()` (sans argument) | **obsolète** : utilisez `make_divergence_order2` | | |

Toutes les fonctions sont dans l'espace de noms `samurai`.
Les sections suivantes donnent des détails et des exemples.

### Opérateurs de diffusion

`samurai::make_diffusion_order2` implémente l'opérateur de diffusion $-\nabla\cdot(K\nabla u)$ avec le schéma classique d'ordre 2.
Il s'applique aux champs scalaires et vectoriels.
La surcharge dépend du type de coefficient.

Coefficient homogène scalaire :

```c++
double K  = 10;
auto diff = samurai::make_diffusion_order2<FieldType>(K);
```

Sans argument, le coefficient vaut 1.

Coefficient homogène, tenseur diagonal :

```c++
static constexpr std::size_t dim = 2;

samurai::DiffCoeff<dim> K;
K(0) = 1; // x-direction
K(1) = 2; // y-direction

auto diff = samurai::make_diffusion_order2<FieldType>(K);
```

Coefficient hétérogène, tenseur diagonal, stocké dans un champ scalaire dont le type de valeur est `samurai::DiffCoeff<dim>` :

```c++
static constexpr std::size_t dim = 2;

using coeff_t   = samurai::DiffCoeff<dim>;
using mesh_id_t = decltype(mesh)::mesh_id_t;

auto K = samurai::make_scalar_field<coeff_t>("K", mesh);

auto set_K = [&](auto& cell)
{
    double x = cell.center(0);
    K[cell]  = x < 0 ? coeff_t{1, 2} : coeff_t{2, 1};
};
samurai::for_each_cell(mesh[mesh_id_t::reference], set_K);

auto diff = samurai::make_diffusion_order2<FieldType>(K);
```

Cet opérateur de diffusion est `SchemeType::LinearHeterogeneous` et ne déclare pas `K` comme champ de paramètres :
la boucle sur les cellules `reference` définit aussi `K` dans les cellules fantômes.
Sur chaque face, le schéma utilise la valeur de `K` dans la cellule de gauche (ou du bas, ou de l'arrière) du stencil.

Un coefficient par composante du champ, pour un champ vectoriel :

```c++
samurai::DiffCoeff<2> K;
K(0)      = 1;    // first component
K(1)      = 0.01; // second component
auto diff = samurai::make_multi_diffusion_order2<VectorFieldType>(K);
```

Opérateur laplacien, égal à l'opérateur de diffusion de signe opposé avec le coefficient 1 :

```c++
auto lap = samurai::make_laplacian_order2<FieldType>();
```

`samurai::make_diffusion_cell_based<FieldType>()` et `samurai::make_diffusion_cell_based_nonlin<FieldType>()` implémentent $-\Delta u$ sous forme de schéma par cellule sur un stencil en étoile de rayon 1,
avec le coefficient $2\,\text{dim}/h^2$ sur la cellule centrale et $-1/h^2$ sur ses voisines.
Le premier est linéaire, le second est non linéaire et fournit sa fonction jacobienne.

### Opérateurs de convection

Les opérateurs de convection s'appellent `samurai::make_convection_<scheme><FieldType>(...)`, où `<scheme>` est le schéma discret :

- `upwind` : schéma décentré amont d'ordre 1 ;
- `weno5` : schéma WENO d'ordre 5 de Jiang et Shu [(1996)](#references), avec un stencil de taille 6 ;
- `smooth_rusanov_incompressible` : schéma de Rusanov dont la viscosité numérique utilise une approximation lisse de la valeur absolue,
  $\lambda = \sqrt{v^2 + \varepsilon^2}$ avec $\varepsilon = 10^{-6}$, de sorte que le flux est dérivable.

L'opérateur discret implémenté est $\nabla \cdot (\mathbf{a} \otimes u)$, qui est égal à $\mathbf{a}\cdot\nabla u$ si $\mathbf{a}$ est à divergence nulle.

Convection linéaire à vitesse constante (`upwind` et `weno5`) :

```c++
samurai::VelocityVector<dim> a = {1, -2};

auto conv = samurai::make_convection_upwind<FieldType>(a);
```

Le schéma stocke une copie du vecteur vitesse : `a` peut être un temporaire, comme `{1, -2}`, ou une variable locale d'une fonction qui renvoie le schéma.

Convection linéaire avec un champ de vitesse (`upwind`, `weno5` et `smooth_rusanov_incompressible`) :

```c++
// One component per space dimension
auto a    = samurai::make_vector_field<double, dim>("a", mesh);
auto conv = samurai::make_convection_upwind<FieldType>(a);
```

Ces surcharges enregistrent le champ de vitesse comme {ref}`champ de paramètres <parameter_field>` : l'opérateur discret met à jour ses cellules fantômes.
Le schéma conserve une référence vers le champ de vitesse, qui doit lui survivre.

Convection non linéaire $\nabla \cdot (\mathbf{u} \otimes \mathbf{u})$ (`upwind`, `weno5` et `smooth_rusanov_incompressible`) :

```c++
auto conv = samurai::make_convection_upwind<VelocityField>();
```

Pour `upwind` et `weno5`, le champ doit être un champ scalaire ou avoir autant de composantes que la dimension de l'espace ;
`smooth_rusanov_incompressible` exige autant de composantes que la dimension de l'espace.

Tous les opérateurs de convection ne fournissent pas de fonction jacobienne, nécessaire à une résolution implicite (voir [Fonction jacobienne](#jacobian-function)) :

| Fonction | Arguments | Type de schéma | Fonction jacobienne |
| --- | --- | --- | --- |
| `make_convection_upwind` | vitesse constante | linéaire homogène | inutile |
| `make_convection_upwind` | champ de vitesse | linéaire hétérogène | inutile |
| `make_convection_upwind` | aucun | non linéaire | oui (champs vectoriels : seulement pour `dim <= 2`) |
| `make_convection_weno5` | vitesse constante | non linéaire | oui |
| `make_convection_weno5` | champ de vitesse | non linéaire | non |
| `make_convection_weno5` | aucun | non linéaire | non |
| `make_convection_smooth_rusanov_incompressible` | champ de vitesse | non linéaire | oui |
| `make_convection_smooth_rusanov_incompressible` | aucun | non linéaire | oui |

`samurai::make_dual_convection_smooth_rusanov_incompressible<FieldType, VelocityField>(u)` ne définit qu'une fonction jacobienne :
la dérivée de la convection de Rusanov lissé du champ scalaire `u` par rapport à la vitesse.
Elle remplit un bloc hors diagonale de la matrice jacobienne d'un opérateur par blocs non linéaire,
comme dans `demos/FiniteVolume/diff_heated_cavity.cpp`.

### Opérateur gradient

L'opérateur gradient n'est implémenté que pour les champs scalaires (champs à une composante), avec le schéma centré d'ordre 2.

```c++
auto grad = samurai::make_gradient_order2<FieldType>();
```

### Opérateur divergence

L'opérateur divergence n'est implémenté que pour les champs vectoriels ayant autant de composantes que la dimension de l'espace, avec le schéma centré d'ordre 2.

```c++
auto div = samurai::make_divergence_order2<VelocityField>();
```

### Opérateur identité

L'opérateur identité sert dans les schémas d'intégration en temps implicites.
Pour l'équation de la chaleur, avec un schéma d'Euler implicite :

```c++
auto u    = samurai::make_scalar_field<double>("u", mesh);
auto unp1 = samurai::make_scalar_field<double>("unp1", mesh);

auto diff = samurai::make_diffusion_order2<decltype(u)>();
auto id   = samurai::make_identity<decltype(u)>();

// Solves the linear equation [id + dt * diff](unp1) = u
samurai::petsc::solve(id + dt * diff, unp1, u);
```

Les opérateurs discrets se combinent avec `+`, `-` et la multiplication par un scalaire.
Deux schémas fondés sur les flux ayant la même configuration fusionnent en un seul ;
sinon, le résultat est un `samurai::OperatorSum`, tel que le construit `samurai::make_operator_sum`.

### Opérateur nul

L'opérateur nul remplit les blocs nuls des opérateurs par blocs.
`samurai::make_zero_operator<Field>()` envoie `Field` dans `Field` ; `samurai::make_zero_operator<OutputField, InputField>()` envoie `InputField` dans `OutputField`.
Pour le système de Stokes :

```c++
// Unknowns
auto velocity = samurai::make_vector_field<double, dim>("u", mesh);
auto pressure = samurai::make_scalar_field<double>("p", mesh);

// Stokes operator
auto diff = samurai::make_diffusion_order2<decltype(velocity)>();
auto grad = samurai::make_gradient_order2<decltype(pressure)>();
auto div  = samurai::make_divergence_order2<decltype(velocity)>();
auto zero = samurai::make_zero_operator<decltype(pressure)>();

auto stokes = samurai::make_block_operator<2, 2>(diff, grad,
                                                  -div, zero);
// Right-hand side
auto f = samurai::make_vector_field<double, dim>("f", mesh);
auto z = samurai::make_scalar_field<double>("z", mesh, 0.);

// Linear solver
auto stokes_solver = samurai::petsc::make_solver(stokes);
stokes_solver.set_unknowns(velocity, pressure);
stokes_solver.solve(f, z);
```

### Opérateur de flottabilité

`samurai::make_buoyancy<VelocityField, TemperatureField>(factor)` associe à un champ de température scalaire $T$ le champ de vitesse $-\text{factor}\, T\, \mathbf{e}_y$, où $\mathbf{e}_y$ est le vecteur unitaire de la direction y.
`factor` vaut 1 par défaut.
L'opérateur discret n'est pas implémenté en 1D.

```c++
auto buoyancy =
    samurai::make_buoyancy<VelocityField, TemperatureField>(9.81);
```

## Erreurs

Ces erreurs sont levées lors de l'application ou de l'assemblage d'un opérateur discret.

La taille du stencil du schéma dépasse la taille de stencil maximale du maillage, lorsque l'opérateur discret est appliqué explicitement (`std::invalid_argument`) :

```text
The stencil size required by the scheme 'convection' (6) is larger than the max_stencil_size parameter of the mesh (4).
You can set it with mesh_config.max_stencil_radius(3) or mesh_config.max_stencil_size(6).
```

La taille de stencil maximale d'un maillage est le double de son rayon de stencil maximal, qui vaut au moins 2 sauf si la configuration du maillage appelle `disable_minimal_ghost_width()`.
Réglez `max_stencil_radius` dans la configuration du maillage (ou `--max-stencil-radius` en ligne de commande) sur le rayon du stencil du schéma le plus large, 3 pour WENO5.

Un schéma non linéaire sans fonction jacobienne est résolu implicitement (`std::runtime_error`, levée lors de l'assemblage de la matrice jacobienne) :

```text
The jacobian function of operator 'burgers' has not been implemented.
Use option -snes_mf or -snes_fd for an automatic computation of the jacobian matrix.
```

Définissez `cons_jacobian_function` (ou `jacobian_function` pour un schéma non conservatif), ou passez `-snes_mf` au programme (le message mentionne aussi `-snes_fd`, qui échoue avec le solveur direct par défaut, voir [#625](https://github.com/hpc-maths/samurai/issues/625)).

Des types de champs incompatibles dans les opérateurs discrets prêts à l'emploi provoquent une erreur de compilation par un `static_assert`, par exemple
« The field type for the divergence operator must have a size equal to the space dimension. »

`make_flux_based_scheme` affiche aussi un avertissement lorsque la taille du stencil dépasse 4 en 2D ou en 3D, que l'option `--finer-level-flux` ne vaut pas 0 (flux calculés à des niveaux plus fins) et que l'option `--refine-boundary` n'est pas activée :

```text
Warning: for stencils larger than 4, computing fluxes at max_level may cause issues close to the boundary.
```

## Références

G.-S. Jiang and C.-W. Shu.
Efficient implementation of weighted ENO schemes.
*Journal of Computational Physics*, 126(1):202-228, 1996.
DOI: [10.1006/jcph.1996.0130](https://doi.org/10.1006/jcph.1996.0130).
