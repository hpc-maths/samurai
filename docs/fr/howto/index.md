# Guides pratiques

Les guides pratiques vous montrent, étape par étape, comment accomplir une tâche précise avec {{ project }}.
Chaque guide suppose que vous savez ce que vous voulez faire ; pour apprendre la bibliothèque depuis le début, suivez d'abord les {doc}`tutoriels <../tutorial/index>`.
Pour la description complète d'une fonctionnalité, consultez la {doc}`référence <../reference/index>` ou la {doc}`référence de l'API <../api/index>`.

Si la tâche dont vous avez besoin n'est pas traitée, [ouvrez une issue](https://github.com/hpc-maths/samurai/issues) pour demander un guide, ou proposez-en un par une pull request.

## Installer et compiler

- {doc}`installation` : installer {{ project }} avec conda ou spack, ou le compiler depuis les sources, pour un calcul séquentiel ou MPI.
- {doc}`cmake` : compiler votre propre programme avec {{ project }} et activer MPI, PETSc, OpenMP ou la détection des NaN.

```{toctree}
:caption: Installer et compiler
:hidden:

installation
cmake
```

## Maillage et données

- {doc}`box` : définir le domaine du maillage à partir d'une boîte ou de plusieurs boîtes, avec des trous.
- {doc}`geometry` : construire un domaine autour d'obstacles donnés sous forme de boîtes, de fonction level-set ou de fichier de surface 3D.
- {doc}`mesh` : créer un maillage uniforme, multirésolution ou de raffinement adaptatif de maillage (AMR), et fixer ses niveaux et ses cellules fantômes.
- {doc}`field` : créer un champ scalaire ou vectoriel sur un maillage et lui donner des valeurs initiales.
- {doc}`loop` : parcourir les cellules d'un maillage une cellule ou un intervalle à la fois.
- {doc}`entry_tables` : exécuter un noyau sur les cellules d'une expression ensembliste, conservées dans une table, pour un calcul répété de nombreuses fois sur le même maillage.

```{toctree}
:caption: Maillage et données
:hidden:

box
geometry
mesh
field
loop
entry_tables
```

## Adaptation et solveurs

- {doc}`adapt` : faire suivre votre solution par un maillage multirésolution.
- {doc}`bc` : imposer à un champ des conditions aux limites de Dirichlet, de Neumann, périodiques ou définies par l'utilisateur.
- {doc}`fv_scheme` : écrire un schéma de volumes finis à partir de son flux et le comparer à un schéma intégré.
- {doc}`petsc` : résoudre un schéma implicite avec PETSc, en séquentiel ou avec MPI.

```{toctree}
:caption: Adaptation et solveurs
:hidden:

adapt
bc
fv_scheme
petsc
```

## Entrées et sorties

- {doc}`save` : écrire un maillage et ses champs dans des fichiers HDF5 et XDMF pour le post-traitement.
- {doc}`restart` : écrire un point de reprise d'une simulation en cours et démarrer un nouveau programme à partir de celui-ci.
- {doc}`plot` : ouvrir dans ParaView, Matplotlib ou yt les fichiers écrits par un programme {{ project }}.

```{toctree}
:caption: Entrées et sorties
:hidden:

save
restart
plot
```

## Parallélisme

- {doc}`mpi` : compiler un programme avec MPI, l'exécuter sur plusieurs processus et comparer son résultat à celui obtenu sur un seul processus.

```{toctree}
:caption: Parallélisme
:hidden:

mpi
```

## Exécuter et mesurer

- {doc}`options` : lire les options de ligne de commande prédéfinies de {{ project }} et ajouter les vôtres.
- {doc}`timers` : savoir où un programme passe son temps.

```{toctree}
:caption: Exécuter et mesurer
:hidden:

options
timers
```

## Dépannage

- {doc}`troubleshooting` : trouver la cause et la correction d'un message d'erreur courant, de la configuration CMake à l'exécution de votre programme.

```{toctree}
:caption: Dépannage
:hidden:

troubleshooting
```
