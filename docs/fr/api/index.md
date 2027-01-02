# Référence de l'API

La référence de l'API présente les classes, structures et fonctions C++ de {{ project }}, générées à partir des commentaires des en-têtes.
Chaque page couvre un en-tête ou un groupe d'en-têtes et renvoie au guide qui les met en œuvre.
Pour apprendre à utiliser la bibliothèque, suivez les {doc}`tutoriels <../tutorial/index>` ; pour réaliser une tâche précise, consultez les {doc}`guides pratiques <../howto/index>`.
Pour le comportement d'une fonctionnalité dans son ensemble, consultez la {doc}`référence <../reference/index>`.

## Géométrie et cellules

- {doc}`box` : `samurai::Box`, l'hyperrectangle sur lequel un maillage est construit.
- {doc}`geometry` : `samurai::Geometry`, la forme d'un corps, et `samurai::Surface`, la surface lue dans un fichier.
- {doc}`interval` : `samurai::Interval`, la suite contiguë de cellules à partir de laquelle les maillages sont construits.
- {doc}`cell` : `samurai::Cell`, une cellule du maillage avec son niveau, ses coordonnées et son indice de stockage.

```{toctree}
:caption: Géométrie et cellules
:hidden:

box
geometry
interval
cell
```

## Maillages et champs

- {doc}`mesh` : les maillages uniformes, multirésolution et AMR, leur configuration, ainsi que les tableaux de cellules (cell arrays) et les listes de cellules (cell lists) qui les composent.
- {doc}`field` : `samurai::ScalarField`, `samurai::VectorField` et les fonctions qui les créent.

```{toctree}
:caption: Maillages et champs
:hidden:

mesh
field
```

## Ensembles et boucles

- {doc}`subset` : `samurai::SetBase` et les fonctions qui construisent des expressions ensemblistes.
- {doc}`dynamic_subset` : `samurai::DynamicSet` et les fonctions `samurai::dyn` qui construisent des expressions ensemblistes à l'exécution.
- {doc}`algorithm` : les boucles sur les niveaux, les intervalles et les cellules d'un maillage, et les fonctions qui recherchent une cellule.

```{toctree}
:caption: Ensembles et boucles
:hidden:

subset
dynamic_subset
algorithm
```

## Adaptation et sorties

- {doc}`mr` : `samurai::make_MRAdapt`, `samurai::mra_config` et l'adaptation par multirésolution qu'ils réalisent.
- {doc}`io` : `samurai::save`, `samurai::dump` et `samurai::load`, avec les options HDF5 et les fonctions de rappel pour les métadonnées.
- {doc}`timers` : `samurai::ScopedTimer` et le registre `samurai::Timers` qui produit le rapport `--timers`.

```{toctree}
:caption: Adaptation et sorties
:hidden:

mr
io
timers
```

## Schémas numériques

- {doc}`schemes` : les opérateurs discrets volumes finis, la configuration des schémas définis par l'utilisateur et les fonctions qui les combinent.
- {doc}`bc` : les types de conditions aux limites et `samurai::make_bc`.
- {doc}`petsc` : `samurai::petsc::solve`, `samurai::petsc::make_solver` et les solveurs linéaires, non linéaires et par blocs.
- {doc}`lbm` : `samurai::LBMScheme`, les schémas de vitesses dont il est composé et les conditions aux limites de paroi de Boltzmann sur réseau.

```{toctree}
:caption: Schémas numériques
:hidden:

schemes
bc
petsc
lbm
```

## Calcul parallèle

- {doc}`load_balancing` : `samurai::load_balancing::LoadBalancer`, ses stratégies, les politiques de poids et les mesures de déséquilibre.

```{toctree}
:caption: Calcul parallèle
:hidden:

load_balancing
```
