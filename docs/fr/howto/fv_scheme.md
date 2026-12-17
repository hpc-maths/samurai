# Guide pratique : écrire un schéma de volumes finis

Ce guide vous montre comment écrire votre propre schéma de volumes finis à base de flux, l'appliquer à un champ et vérifier qu'il calcule ce que vous attendez.
Vous décrivez le flux à travers une face dans une `samurai::FluxDefinition`, vous construisez le schéma avec `samurai::make_flux_based_scheme`, et {{ project }} applique le flux à chaque face du maillage, sauts de niveau compris.

## Avant de commencer

- Vous connaissez le schéma à implémenter, écrit comme un flux à travers les faces des cellules.
  La section {ref}`principe des volumes finis <fv-principle>` de la référence sur les volumes finis explique comment un terme différentiel devient une somme de flux, et quelle convention de signe {{ project }} utilise.
- Vous disposez d'un maillage et d'un champ, avec des conditions aux limites attachées au champ si le maillage n'est pas périodique dans toutes les directions. Sinon, consultez les guides pratiques sur le [maillage](mesh.md), les [champs](field.md) et les [conditions aux limites](bc.md).
- Incluez `samurai/schemes/fv.hpp`.
- Consultez d'abord les {ref}`implémentations disponibles <fv-available-implementations>` : la diffusion, la convection (décentrée amont et WENO5), le gradient, la divergence et l'identité existent déjà.

Les exemples de ce guide se trouvent dans `docs/source/howto/snippet/fv_scheme/`.
Chacun écrit un schéma sur un maillage 2D uniforme du carré unité et le compare à un schéma fourni ou à la dérivée exacte.

## Choisir le type de schéma

Le type de schéma indique à {{ project }} comment le flux dépend du champ, et fixe la signature de la fonction de flux que vous écrivez :

| Le flux est | Type de schéma | La fonction de flux renvoie |
| --- | --- | --- |
| linéaire en le champ, avec des coefficients qui ne dépendent que de la longueur des cellules | `SchemeType::LinearHomogeneous` | les coefficients des valeurs du stencil |
| linéaire en le champ, avec des coefficients qui varient en espace | `SchemeType::LinearHeterogeneous` | les coefficients des valeurs du stencil |
| non linéaire en le champ | `SchemeType::NonLinear` | la valeur du flux |

Un schéma linéaire donne son flux sous forme de coefficients plutôt que de valeur, afin que la même définition serve à une application explicite et à l'assemblage d'une matrice pour une résolution implicite.

## Écrire un schéma linéaire

L'exemple `fv_laplacian.cpp` écrit le laplacien $\Delta u$ comme la divergence du gradient normal, avec le flux $(u_R - u_L)/h$ à travers chaque face :

```{literalinclude} snippet/fv_scheme/fv_laplacian.cpp
  :language: c++
  :start-at: // Laplacian as the divergence
  :end-before: // Largest
```

1. Déclarez la configuration avec `samurai::FluxConfig` : le type de schéma, la taille du stencil (le nombre de cellules que lit le flux), le type du champ de sortie et le type du champ d'entrée.
   Les exemples écrivent `using samurai::SchemeType;` en tête de fichier pour abréger le type de schéma.
2. Créez une `samurai::FluxDefinition<cfg>` et donnez-lui la fonction de flux.
   Passer la fonction au constructeur la définit dans toutes les directions.
3. Construisez le schéma avec `samurai::make_flux_based_scheme`.
   `set_name` lui donne le nom qui apparaît dans les messages d'erreur et les chronomètres.

La fonction de flux d'un schéma `LinearHomogeneous` reçoit le tableau `c` des coefficients et la longueur de cellule `h`, et fixe un coefficient par cellule du stencil : le flux vaut $\sum_i c_i u_i$.
Sans stencil de votre cru, le stencil de taille 2 est formé de la cellule à gauche de la face (indice 0) et de la cellule à sa droite (indice 1) dans la direction x, des cellules du bas et du haut dans la direction y.
{{ project }} ajoute le flux à la cellule à gauche de la face et le retranche de la cellule à droite, chaque fois multiplié par la mesure de la face divisée par la mesure de la cellule, soit $1/h$ quand les deux cellules sont au même niveau : le schéma calcule ainsi la moyenne de $\Delta u$ sur la cellule.

Appliquez le schéma comme une fonction :

```{literalinclude} snippet/fv_scheme/fv_laplacian.cpp
  :language: c++
  :start-at: auto lap_u = my_lap(u);
  :end-at: auto lap_u = my_lap(u);
  :dedent:
```

L'appel met à jour les cellules fantômes de `u` si elles ne sont plus à jour, ce qui applique ses conditions aux limites, et renvoie un nouveau champ.

## Vérifier le schéma

Comparez votre schéma à un schéma fourni qui calcule la même chose, et à la dérivée exacte d'une fonction régulière sur une suite de maillages.
`fv_laplacian.cpp` prend $u = \sin(\pi x)\sin(\pi y)$, dont le laplacien vaut $-2\pi^2 u$, avec une condition de Dirichlet de valeur 0, et affiche à chaque niveau le plus grand écart avec `samurai::make_laplacian_order2`, la plus grande erreur par rapport à $-2\pi^2 u$ aux centres des cellules, et l'ordre de convergence :

```{literalinclude} snippet/fv_scheme/fv_laplacian.cpp
  :language: c++
  :start-at: double diff
  :end-at: double error
  :dedent:
```

```bash
./fv_laplacian
```

```{literalinclude} snippet/fv_scheme/fv_laplacian_output.txt
  :language: text
```

Le schéma coïncide avec le schéma fourni au bit près, et l'erreur est divisée par 4 chaque fois que la longueur des cellules est divisée par deux : le schéma est d'ordre 2.
Un signe ou un coefficient erroné rend la première colonne non nulle.

## Passer d'un champ à un champ d'une autre taille

Les champs de sortie et d'entrée peuvent avoir des nombres de composantes différents.
Le coefficient `c[i]` est alors une matrice de taille (composantes de sortie) x (composantes d'entrée), un objet `xtensor` que vous remplissez avec `fill` et `c[i](row, col)`.
Quand les deux champs sont scalaires, `c[i]` est un simple nombre, comme dans le laplacien ci-dessus.

L'exemple `fv_gradient.cpp` calcule le gradient d'un champ scalaire, avec le flux $\frac{u_L + u_R}{2}\,\mathbf{n}$ à travers chaque face :

```{literalinclude} snippet/fv_scheme/fv_gradient.cpp
  :language: c++
  :start-at: // Gradient of a scalar field
  :end-before: // Largest
```

- Le type du champ de sortie est un champ vectoriel à `dim` composantes sur le même maillage : `c[i]` est une matrice `dim` x 1.
- Le flux diffère d'une direction à l'autre, aussi l'exemple définit-il `cons_flux_function` direction par direction.
  `samurai::static_for<0, dim>` fournit la direction `d` sous forme de constante de compilation, que la fonction de flux utilise comme indice.

Pour une divergence, le champ d'entrée a `dim` composantes et le champ de sortie une seule : `c[i]` est une matrice 1 x `dim` et le coefficient va dans la colonne `d` au lieu de la ligne `d`.
Un code qui doit fonctionner pour des champs scalaires et vectoriels teste le concept `samurai::scalar_field<Field>` avec `if constexpr`, car un `c[i]` scalaire n'a ni `fill` ni accès `(row, col)`.

Le programme compare le résultat avec `samurai::make_gradient_order2` :

```{literalinclude} snippet/fv_scheme/fv_gradient_output.txt
  :language: text
```

## Faire varier les coefficients en espace

Quand les coefficients dépendent de la position, par exemple à travers un champ de vitesse, utilisez `SchemeType::LinearHeterogeneous`.
La fonction de flux reçoit alors les données du stencil au lieu de la longueur de cellule, avec les cellules du stencil dans `data.cells` et leur longueur dans `data.cell_length`.
L'exemple `fv_upwind.cpp` écrit le schéma décentré amont pour $\nabla \cdot (\mathbf{a} u)$ avec un champ de vitesse $\mathbf{a}$ :

```{literalinclude} snippet/fv_scheme/fv_upwind.cpp
  :language: c++
  :start-at: // Upwind scheme
  :end-before: int main
```

- Le cinquième argument template de `FluxConfig` déclare le type d'un champ de paramètres, ici la vitesse.
  `set_parameter_field(a)` enregistre le champ lui-même : le schéma met alors à jour les cellules fantômes de `a` avant de les lire, comme il le fait pour `u`.
  Sans cet appel, mettez vous-même à jour les cellules fantômes de `a` après chaque modification, avec `samurai::update_ghost_mr(a)`.
- La fonction de flux lit `a` dans les cellules du stencil.
  Là où deux niveaux se rencontrent, ces cellules comprennent des cellules fantômes : c'est pourquoi les cellules fantômes de `a` doivent contenir des valeurs.
- La lambda capture `a` par référence : `a` doit vivre plus longtemps que le schéma.
  Capturez par valeur toute variable locale de la fonction qui construit le schéma, puisque le schéma survit à cette fonction.

Le programme compare le résultat avec `samurai::make_convection_upwind`, qui utilise la même vitesse sur la face :

```{literalinclude} snippet/fv_scheme/fv_upwind_output.txt
  :language: text
```

## Écrire un schéma non linéaire

Avec `SchemeType::NonLinear`, la fonction de flux calcule elle-même le flux à partir des valeurs du champ dans le stencil.
L'exemple `fv_burgers.cpp` écrit $\nabla \cdot f(u)$ avec le flux de Burgers $f(u) = u^2/2$ dans toutes les directions et le flux centré $\frac{f(u_L) + f(u_R)}{2}$ :

```{literalinclude} snippet/fv_scheme/fv_burgers.cpp
  :language: c++
  :start-at: using cfg
  :end-before: // The same flux
```

La fonction de flux reçoit le flux à remplir, les données du stencil et les valeurs du stencil `u`, où `u[i]` est la valeur dans la `i`-ième cellule du stencil.
Pour un champ à plusieurs composantes, `u[i]` et le flux sont des tableaux de composantes.

La résolution implicite d'un schéma non linéaire utilise la méthode de Newton, qui a besoin de la dérivée du flux par rapport à chaque valeur du stencil : définissez-la dans `cons_jacobian_function`.
`jac[i]` est la dérivée par rapport à `u[i]`, une matrice de taille (composantes de sortie) x (composantes d'entrée), ou un nombre pour des champs scalaires.
Un schéma explicite n'en a pas besoin.

Définissez les fonctions dans toutes les directions et construisez le schéma :

```{literalinclude} snippet/fv_scheme/fv_burgers.cpp
  :language: c++
  :start-at: samurai::FluxDefinition<cfg> centered;
  :end-before: // u = sin
  :dedent:
```

```{literalinclude} snippet/fv_scheme/fv_burgers.cpp
  :language: c++
  :start-at: auto burgers =
  :end-at: burgers.set_name
  :dedent:
```

Pour vérifier la fonction jacobienne sans solveur, comparez-la à des différences finies de la fonction de flux sur quelques valeurs :

```{literalinclude} snippet/fv_scheme/fv_burgers.cpp
  :language: c++
  :start-at: // Largest gap between the Jacobian
  :end-before: // Largest |f - g|
```

Le programme vérifie le schéma par rapport à la valeur exacte $\nabla \cdot f(u) = u\,(\partial_x u + \partial_y u)$ pour $u = \sin(2\pi x)\sin(2\pi y)$, sur un maillage périodique dans les deux directions, puis vérifie la jacobienne :

```bash
./fv_burgers
```

```{literalinclude} snippet/fv_scheme/fv_burgers_output.txt
  :language: text
```

L'erreur décroît à l'ordre 2 et la jacobienne coïncide avec les différences finies à $10^{-11}$ près, la précision d'une différence centrée de pas $10^{-6}$ ; ses chiffres relèvent de l'erreur d'arrondi et changent avec le processeur, aussi la sortie les affiche-t-elle sous la forme `x`.
La colonne `pair` est expliquée dans la section suivante.
Dans une résolution implicite, une jacobienne correcte se manifeste aussi par une décroissance quadratique du résidu de Newton, comme le montre le [guide pratique PETSc](petsc.md#solve-a-non-linear-scheme).

## Écrire un flux non conservatif

Un schéma conservatif donne à la cellule à droite d'une face l'opposé du flux qu'il donne à la cellule de gauche.
Pour leur donner deux contributions indépendantes, définissez `flux_function` au lieu de `cons_flux_function`.
Elle remplit une `samurai::FluxValuePair<cfg>` : `flux[0]` est ajouté à la cellule de gauche et `flux[1]` à la cellule de droite.
Les flux non conservatifs n'existent que pour `SchemeType::NonLinear`.

L'exemple écrit le flux de Burgers conservatif sous cette forme, ce qui permet de vérifier la convention de signe avant d'écrire un flux réellement non conservatif :

```{literalinclude} snippet/fv_scheme/fv_burgers.cpp
  :language: c++
  :start-at: // The same flux, written as a pair
  :end-before: // Largest gap
```

La colonne `pair` de la sortie ci-dessus est le plus grand écart entre les deux schémas, nul à chaque niveau.
Pour une résolution implicite, l'équivalent pour la jacobienne est `jacobian_function`, qui remplit une `samurai::StencilJacobianPair<cfg>`.

## Utiliser un stencil plus large

Définissez le stencil de chaque direction quand le flux lit plus que les deux cellules qui entourent la face.
Le stencil est une liste de vecteurs de direction depuis la cellule à gauche de la face, qui est `{0,0}` en 2D.
`samurai::line_stencil<dim, d>(-1, 0, 1, 2)` construit le stencil de quatre cellules le long de la direction `d`, et vous l'affectez à `my_flux[d].stencil`.
Les valeurs parviennent à la fonction de flux dans l'ordre du stencil : ici `u[0]` est la deuxième cellule à gauche de la face, `u[1]` et `u[2]` les deux cellules voisines de la face, et `u[3]` la deuxième cellule à droite.
Le stencil par défaut de taille 2 nomme ces deux cellules `u[0]` et `u[1]` : décalez les indices de un quand vous élargissez un flux écrit pour deux cellules.

```{diagram}
:figure: wide_stencil

Le stencil `line_stencil<dim, 0>(-1, 0, 1, 2)` au-dessus du stencil par défaut de taille 2, avec la valeur que la fonction de flux lit dans chaque cellule et son décalage.
La cellule d'origine `{0,0}` est grisée et hachurée en [rouge]{.sm-red} le long de ses côtés, et la face est le trait [rouge]{.sm-red}.
Le schéma calcule la divergence du flux : sur un niveau, la face ajoute $+\mathit{flux}/h$ à la valeur du schéma dans la cellule de gauche et $-\mathit{flux}/h$ à sa valeur dans la cellule de droite, avec $h$ la longueur des cellules, pour l'un comme l'autre stencil.
Dans le pas explicite $u^{n+1} = u^n - \Delta t\, s(u^n)$, avec $s$ le schéma, et dans la résolution implicite de `id + dt * my_scheme`, qui a le même signe, un flux positif, dans le sens de la flèche [rouge]{.sm-red}, transporte $u$ de la cellule de gauche vers la cellule de droite.
```

La section {ref}`configuration du stencil <stencil-configuration>` de la référence décrit les autres fonctions utilitaires.

Le maillage doit fournir autant de cellules fantômes que le stencil en atteint : fixez `max_stencil_radius` dans la configuration du maillage à la moitié de la taille du stencil, 2 pour un stencil de taille 4 (la valeur par défaut) et 3 pour une taille 6.
Un schéma dont le stencil ne tient pas lève une erreur quand vous l'appliquez, comme l'explique le [guide de dépannage](troubleshooting.md#scheme-stencil-larger-than-the-mesh-allows).

Si les cellules que lit le flux dépendent de la solution, comme dans un schéma décentré amont ou WENO, configurez un stencil qui contient toutes les cellules que le flux peut lire et choisissez parmi elles dans la fonction de flux.

## Forcer l'inlining des fonctions auxiliaires du flux

Une fonction de flux s'exécute une fois par face : les fonctions qu'elle appelle devraient donc y être inlinées.
Les compilateurs ne le font pas toujours : sur un schéma MUSCL avec un solveur HLLC pour les équations d'Euler, GCC a laissé le limiteur de pente, les conversions de variables et le solveur de Riemann sous forme d'appels séparés.
Marquez ces fonctions avec `SAMURAI_ALWAYS_INLINE`, qui force l'inlining quelles que soient les options de compilation :

```c++
template <class State>
SAMURAI_ALWAYS_INLINE auto cons2prim(const State& q)
{
    // ...
}
```

La macro remplace le mot-clé `inline` et s'applique aux fonctions et aux fonctions membres, pas aux lambdas.
Réservez-la aux petites fonctions appelées pour chaque face, et chronométrez le schéma avant et après : l'inlining forcé fait grossir le code et n'est pas toujours rentable.

## Accélérer un flux conservatif

Un flux conservatif `SchemeType::NonLinear` est appliqué face par face à travers une `std::function`, et les faces sont trouvées par le parcours d'expressions ensemblistes à chaque application.
Les tables de flux suppriment le parcours, et les noyaux de flux suppriment la `std::function`.
Les deux se décident direction par direction : une direction où les tables ne s'appliquent pas (un champ de paramètres, une fonction de flux non conservative) conserve l'évaluation ci-dessus et donne le même résultat, tandis que les autres directions les utilisent.
Les tables calculent aussi les flux aux niveaux plus fins (`--finer-level-flux`), avec une table par réglage, sauf si le stencil est de taille impaire et que les valeurs sont prédites (aucun chemin ne les calcule alors), ou si les cellules grossières lues par la prédiction s'étendent au-delà de la largeur de fantômes du maillage.
`scheme.flux_tables_report(d)` indique, après une application, si la direction `d` a été demandée, était applicable et a été utilisée, ainsi que la raison d'un repli ; `scheme.warn_on_flux_tables_fallback()` affiche cette raison une fois sur la sortie d'erreur standard.
Le {doc}`fonctionnement interne des schémas à base de flux <../reference/flux_based_schemes>` liste toutes les raisons et décrit les deux chemins.

### Tables de flux

Demandez à un schéma construit à partir d'une `FluxDefinition` d'enregistrer ses faces une fois par maillage, sous forme de suites de faces consécutives, et de les relire à chaque application.

```{warning}
Avec les tables, la fonction de flux est appelée avec les `cells` de la `samurai::StencilData` laissées vides.
Un flux qui lit les coordonnées ou le niveau de ses cellules dans `data.cells` ne donne pas le même résultat et ne doit pas activer l'option.
`data.cell_length` reste valide.
Préférez un noyau de flux si vous n'êtes pas sûr de ce que lit votre flux.
```

```c++
auto scheme = samurai::make_flux_based_scheme(flux);
scheme.use_flux_tables();
```

La fonction de flux est toujours appelée à travers sa `std::function`.
En séquentiel, le résultat est identique au bit près ; avec OpenMP, l'évaluation sans tables additionne les contributions d'une cellule dans un ordre qui lui est propre, si bien que les résultats diffèrent à l'arrondi près.
Les tables suivent le maillage : elles sont abandonnées lors de son adaptation.

### Noyaux de flux

Un noyau de flux est le chemin sûr : donnez le flux sous forme de foncteur au lieu d'une `FluxDefinition`.
Le noyau reçoit les valeurs du stencil et la longueur des cellules, jamais leurs coordonnées ni leur niveau, et ne peut donc pas dépendre de ce que les tables omettent.
Le compilateur l'inline dans la boucle sur les faces, et le résultat coïncide avec la version `std::function` à l'arrondi près.
Le noyau reçoit la direction `d`, pour chaque cellule du stencil un pointeur vers ses composantes, puis la longueur des cellules sur lesquelles le flux est calculé, et affecte les composantes du flux dans le sens positif de la direction `d` :

```c++
struct Rusanov
{
    void operator()(std::size_t d, const std::array<const double*, 2>& u, double h, double* flux) const
    {
        const double left = u[0][0], right = u[1][0];
        flux[0] = 0.5 * (left * left + right * right) / 2 - 0.5 * std::max(std::abs(left), std::abs(right)) * (right - left);
    }
};

using cfg   = samurai::FluxConfig<samurai::SchemeType::NonLinear, 2, Field, Field>;
auto scheme = samurai::make_flux_based_scheme<cfg>(Rusanov{});
auto du     = scheme(u);
```

Un schéma avec un noyau utilise les tables de flux par défaut ; `scheme.use_flux_tables(false)` l'évalue sans elles, par exemple pour comparer les deux.
Il n'a pas de jacobienne et ne peut donc pas être résolu implicitement.

### Préparer les valeurs une fois par cellule

Un noyau peut aussi avoir `prepare(d, input, n_cells, buffer)`, que le schéma appelle une fois par direction pour remplir `buffer` avec ce que le noyau lit à la place de l'entrée, pour chacune des `n_cells` cellules stockées : par exemple les variables primitives calculées à partir des variables conservatives.
Là où les tables ne s'appliquent pas, chaque cellule du stencil est préparée séparément juste avant l'appel.
`prepare` doit être appelable dans toutes les directions ou dans aucune : un noyau dont `prepare` n'est appelable que dans certaines directions est rejeté à la compilation.

### Spécialiser le noyau pour chaque direction

Un noyau dont la formule dépend de la direction peut la recevoir comme paramètre template, afin que la boucle sur les faces ne teste pas la direction à chaque face.
Le schéma passe la direction `d` sous forme de `samurai::flux_direction<d>`, convertible en `std::size_t` : un noyau qui prend `std::size_t d`, comme ci-dessus, fonctionne sans modification, et un noyau qui prend `samurai::flux_direction<d>` avec `d` paramètre template obtient une formule spécialisée pour chaque direction.
Le schéma convertit `d` en `samurai::flux_direction<d>` une fois par direction, avant la boucle sur ses faces, avec ou sans les tables.
L'exemple complet ci-dessous compare le schéma au même flux écrit sous forme de `std::function` :

```{literalinclude} snippet/fv_scheme/fv_flux_kernel.cpp
  :language: c++
  :start-at: // Speed of the transport
  :end-before: int main
```

Le reste du programme construit le même schéma à partir d'une `FluxDefinition` et vérifie que les deux donnent le même résultat.

```{literalinclude} snippet/fv_scheme/fv_flux_kernel_output.txt
  :language: text
```

### Masquer le type du noyau

Pour ranger des schémas aux noyaux différents dans un même conteneur, ou pour choisir un noyau à l'exécution, masquez le type du noyau avec `samurai::erase_flux_kernel(scheme)` : le schéma appelle alors son noyau par un appel indirect par table de faces au lieu d'un par face.
Le noyau qu'il contient conserve sa spécialisation pour chaque direction.
Comme une `std::function` ne peut pas être un template, l'appel indirect reçoit la direction par valeur : le schéma la convertit en `samurai::flux_direction<d>` une fois par table de faces, après l'appel indirect et avant la boucle sur les faces.

### Combiner des schémas à noyau

`scalar * scheme`, `-scheme` et `scheme1 + scheme2` conservent les types des noyaux et leur transmettent la direction, de sorte qu'un noyau spécialisé pour chaque direction le reste.
Un schéma à noyau peut aussi être l'un des opérateurs discrets de `make_operator_sum`.
Les deux schémas d'une somme doivent avoir la même direction et le même stencil dans chaque direction, car la somme lit les cellules d'un seul stencil, ainsi que les mêmes `include_boundary_fluxes()` et `finer_level_flux()`, car la somme n'en a qu'un de chaque : sinon, `scheme1 + scheme2` lève `std::invalid_argument`.
Des noyaux qui préparent leurs valeurs ne peuvent pas être additionnés entre eux.

## Résoudre le schéma implicitement

Passez le schéma, ou une combinaison telle que `id + dt * my_scheme`, à `samurai::petsc::make_solver`, comme l'explique le [guide pratique PETSc](petsc.md).
Le champ inconnu doit avoir des conditions `samurai::Dirichlet` ou `samurai::Neumann` : l'assemblage de la matrice n'écrit les équations que de ces deux conditions.
Un schéma `SchemeType::NonLinear` a aussi besoin de sa fonction jacobienne, ou de l'option `-snes_mf`.

## Voir aussi

- La {doc}`référence sur les schémas de volumes finis <../reference/finite_volume_schemes>`, pour le principe des volumes finis, la description complète de `FluxConfig`, `FluxDefinition`, `SchemeType` et des types de fonctions de flux, et la liste des schémas fournis.
- Le {doc}`fonctionnement interne des schémas à base de flux <../reference/flux_based_schemes>`, pour la façon dont un schéma évalue ses flux, les tables de flux et le contrat d'un noyau de flux.
- La {doc}`référence sur les schémas locaux <../reference/local_schemes>`, pour les schémas calculés cellule par cellule plutôt qu'à travers des flux.
- {doc}`bc`, pour les conditions aux limites qui remplissent les cellules fantômes que lit un schéma.
- {doc}`petsc`, pour résoudre un schéma implicite.
- Le {doc}`tutoriel de réaction-diffusion <../tutorial/reaction_diffusion>` et le [chapitre sur le mécanisme des flux](https://hpc-maths.github.io/2025-hands-on-samurai/flux-burgers) du cours pratique, qui construisent des schémas au sein d'une simulation complète.
