# Référence

Les pages de référence décrivent le comportement des fonctionnalités de {{ project }} : ce que fait chacune d'elles, les options qu'elle accepte et les règles qu'elle suit.
Consultez-les au fil de votre travail, dans l'ordre qui vous convient.
Pour apprendre la bibliothèque pas à pas, suivez les {doc}`tutoriels <../tutorial/index>` ; pour mener à bien une tâche précise, consultez les {doc}`guides pratiques <../howto/index>`.
Pour les classes et fonctions C++ elles-mêmes, consultez la {doc}`référence de l'API <../api/index>`.

## Maillage

- {doc}`subset` : les opérations qui combinent les niveaux d'un maillage en expressions ensemblistes, à la compilation ou à l'exécution.
- {doc}`entry_tables` : comment les tables qui conservent le parcours d'une expression ensembliste sont enregistrées, stockées et lues, et comment ajouter une famille.

```{toctree}
:caption: Maillage
:hidden:

subset
entry_tables
```

## Schémas numériques

- {doc}`bc` : les conditions de Dirichlet, de Neumann et définies par l'utilisateur, ainsi que l'extrapolation qui remplit les autres cellules fantômes hors du domaine.
- {doc}`finite_volume_schemes` : le module volumes finis, ses opérateurs discrets et les fonctions de flux que vous pouvez définir.
- {doc}`flux_based_schemes` : comment s'articulent les en-têtes des schémas à flux, de la définition du flux jusqu'aux tables de flux et aux noyaux de flux, et ce que fait une évaluation.
- {doc}`local_schemes` : les schémas évalués cellule par cellule, sans flux entre cellules.

```{toctree}
:caption: Schémas numériques
:hidden:

bc
finite_volume_schemes
flux_based_schemes
local_schemes
```

## Calcul parallèle

- {doc}`mpi_subdomains` : comment le maillage est découpé en sous-domaines, ce que chaque processus détient de ses voisins et quels messages un pas de temps envoie.
- {doc}`load_balancing` : comment les cellules et leurs champs sont redistribués entre les processus MPI après l'adaptation du maillage.

```{toctree}
:caption: Calcul parallèle
:hidden:

mpi_subdomains
load_balancing
```
