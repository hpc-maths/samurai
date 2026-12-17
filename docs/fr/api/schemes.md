# Schémas volumes finis

Cette page documente les schémas volumes finis de {{ project }} : les opérateurs discrets prêts à l'emploi construits par les fonctions `samurai::make_*`, les types de configuration qui décrivent un schéma défini par l'utilisateur, et les fonctions qui combinent des schémas.
Un schéma à base de flux est décrit par un `samurai::FluxConfig` et un `samurai::FluxDefinition`, puis construit par `samurai::make_flux_based_scheme` ; un schéma à base de cellules est décrit par un `samurai::CellBasedSchemeConfig` et construit par `samurai::make_cell_based_scheme`.
L'opérateur discret obtenu s'applique à un champ dans un contexte explicite (`auto v = D(u);`) ou est transmis à un solveur PETSc dans un contexte implicite (voir {doc}`petsc`).
Incluez `samurai/schemes/fv.hpp` pour disposer de l'ensemble.
Pour les définitions et des exemples, consultez la {doc}`référence des schémas volumes finis <../reference/finite_volume_schemes>` et la {doc}`référence des schémas locaux <../reference/local_schemes>`.

## Type de schéma

`samurai::SchemeType` indique comment le schéma dépend du champ auquel il s'applique, et donc quelle fonction le définit et quel solveur `samurai::petsc::solve` choisit.

```{doxygenenum} samurai::SchemeType
```

## Schémas à base de flux

`samurai::FluxConfig` déclare le type de schéma, la taille du stencil, les types des champs de sortie et d'entrée, ainsi qu'un type facultatif de champ de paramètres.

```{doxygenstruct} samurai::FluxConfig
:members:
:undoc-members:
```

`samurai::FluxDefinition<cfg>` contient une définition de flux par direction cartésienne : `flux[d]` est la définition dans la direction `d`.
Chacune stocke la direction et le stencil du flux, hérités de `samurai::NormalFluxDefinitionBase`, ainsi que la fonction de flux, dont le membre et la signature dépendent du type de schéma :

| Type de schéma | Membre à renseigner | Signature |
| --- | --- | --- |
| `LinearHomogeneous` | `cons_flux_function` | `void(FluxStencilCoeffs<cfg>&, double h)` |
| `LinearHeterogeneous` | `cons_flux_function` | `void(FluxStencilCoeffs<cfg>&, const StencilData<cfg>&)` |
| `NonLinear` | `cons_flux_function` ou `flux_function` | `void(FluxValue<cfg>&, const StencilData<cfg>&, const StencilValues<cfg>&)`, ou `void(FluxValuePair<cfg>&, ...)` pour un schéma non conservatif |

Un schéma non linéaire résolu implicitement renseigne aussi `cons_jacobian_function` ou `jacobian_function`.
Ces membres appartiennent aux spécialisations de `samurai::NormalFluxDefinition`, que Doxygen fusionne en une seule entrée ; cette référence ne les affiche pas.

```{doxygenclass} samurai::FluxDefinition
:members:
:undoc-members:
```

```{doxygenstruct} samurai::NormalFluxDefinitionBase
:members:
```

```{doxygenstruct} samurai::StencilData
:members:
:undoc-members:
```

```{doxygenfunction} samurai::make_flux_based_scheme(const FluxDefinition<cfg> &flux_definition)
```

```{doxygenfunction} samurai::make_flux_based_scheme(const Kernel &kernel, const FluxDefinition<cfg> &flux_definition)
```

```{doxygenfunction} samurai::make_divergence(const FluxDefinition<cfg> &flux_definition)
```

## Schémas à base de cellules

`samurai::CellBasedSchemeConfig` déclare un schéma qui calcule la valeur d'une cellule à partir d'un stencil de cellules qui l'entourent.
`samurai::StarStencilSchemeConfig` fixe le stencil à la cellule centrale et à `neighbourhood_width` cellules dans chaque direction cartésienne ; `samurai::LocalCellSchemeConfig` est le stencil en étoile de largeur 0, qui ne lit que la cellule elle-même.

```{doxygenstruct} samurai::CellBasedSchemeConfig
:members:
:undoc-members:
```

```{doxygentypedef} samurai::StarStencilSchemeConfig
```

```{doxygentypedef} samurai::LocalCellSchemeConfig
```

`make_cell_based_scheme<cfg>()` utilise la configuration de bord `samurai::BoundaryConfigFV<1>` ; passez un second argument template pour en choisir une autre.
Les surcharges qui prennent un nom fixent le nom de l'opérateur discret.

```{doxygenfile} cell_based_scheme.hpp
:sections: innernamespace func
```

```{doxygenstruct} samurai::BoundaryConfigFV
:members:
:undoc-members:
```

## Opérateurs de diffusion

`samurai::DiffCoeff<n>` contient un tenseur de diffusion diagonal, avec un coefficient par direction, ou un par composante pour `make_multi_diffusion_order2`.

```{doxygentypedef} samurai::DiffCoeff
```

```{doxygenfunction} samurai::make_diffusion_order2(const DiffCoeff<Field::dim> &K)
```

```{doxygenfunction} samurai::make_diffusion_order2(double k)
```

```{doxygenfunction} samurai::make_diffusion_order2()
```

```{doxygenfunction} samurai::make_diffusion_order2(const DiffTensorField &K)
```

```{doxygenfunction} samurai::make_multi_diffusion_order2
```

```{doxygenfunction} samurai::make_laplacian_order2
```

```{doxygenfunction} samurai::make_diffusion_cell_based
```

```{doxygenfunction} samurai::make_diffusion_cell_based_nonlin
```

## Opérateurs de convection

`samurai::VelocityVector<dim>` contient une vitesse constante.
`make_convection_upwind` et `make_convection_weno5` ont une surcharge pour une vitesse constante, une pour un champ de vitesse, et une sans argument pour la convection non linéaire du champ par lui-même ; `make_convection_smooth_rusanov_incompressible` possède les deux dernières.

```{doxygentypedef} samurai::VelocityVector
```

```{doxygenfunction} samurai::make_convection_upwind(const VelocityVector<Field::dim> &velocity)
```

```{doxygenfunction} samurai::make_convection_upwind(VelocityField &velocity_field)
```

```{doxygenfunction} samurai::make_convection_upwind()
```

```{doxygenfunction} samurai::make_convection_weno5(const VelocityVector<Field::dim> &velocity)
```

```{doxygenfunction} samurai::make_convection_weno5(VelocityField &velocity_field)
```

```{doxygenfunction} samurai::make_convection_weno5()
```

```{doxygenfunction} samurai::make_convection_smooth_rusanov_incompressible(VelocityField &velocity_field)
```

```{doxygenfunction} samurai::make_convection_smooth_rusanov_incompressible()
```

```{doxygenfunction} samurai::make_dual_convection_smooth_rusanov_incompressible
```

## Autres opérateurs

`make_gradient()` et `make_divergence()` sans argument sont obsolètes : utilisez `make_gradient_order2()` et `make_divergence_order2()`.
`make_zero_operator<Field>()` envoie `Field` sur `Field` ; `make_zero_operator<OutputField, InputField>()` envoie `InputField` sur `OutputField`.

```{doxygenfunction} samurai::make_gradient_order2
```

```{doxygenfunction} samurai::make_divergence_order2
```

```{doxygenfunction} samurai::make_identity
```

```{doxygenfile} zero_operator.hpp
:sections: innernamespace func
```

```{doxygenfunction} samurai::make_buoyancy
```

```{doxygenfunction} samurai::make_gradient
```

```{doxygenfunction} samurai::make_divergence()
```

## Combiner des schémas

Les opérateurs discrets se combinent avec `+`, `-` et la multiplication par un scalaire.
Deux schémas à base de flux de même configuration fusionnent en un seul ; sinon, le résultat est un `samurai::OperatorSum`, que construit aussi `make_operator_sum`.
`make_block_operator<rows, cols>(...)` assemble des opérateurs discrets, donnés ligne par ligne, en un opérateur par blocs pour un système d'équations.
`make_explicit` renvoie l'objet `samurai::Explicit` qu'utilise `D(u)` pour appliquer un schéma explicitement.

```{doxygenfunction} samurai::make_operator_sum(const Operators&... operators)
```

```{doxygenfunction} samurai::make_operator_sum(const std::tuple<Operators...> &operator_tuple)
```

```{doxygenfunction} samurai::make_block_operator
```

```{doxygenfunction} samurai::make_explicit
```
