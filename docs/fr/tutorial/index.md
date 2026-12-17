# Tutoriels

Les tutoriels présentent {{ project }} par l'exemple.
Chacun construit un programme pas à pas et explique ce qu'il fait au maillage et aux champs.
Pour réaliser une tâche précise, consultez les {doc}`guides pratiques <../howto/index>`.
Pour savoir comment se comporte une fonctionnalité, consultez la {doc}`référence <../reference/index>` ou la {doc}`référence de l'API <../api/index>`.

## Pour commencer

- {doc}`getting_started` : installez {{ project }}, puis écrivez, compilez et exécutez un programme qui transporte un disque sur un maillage adaptatif.
- {doc}`hands_on` : le parcours guidé de {{ project }}.
  Le cours part d'un maillage et d'un champ et aboutit, une partie après l'autre, à un solveur 2D des équations d'Euler sur un maillage adaptatif.

```{toctree}
:caption: Pour commencer
:hidden:

getting_started
hands_on
```

## Structure de données

Ces tutoriels expliquent comment {{ project }} stocke un maillage et ses champs, et comment un programme les parcourt.
Chacun s'appuie sur le précédent.

- {doc}`interval` : comment un maillage cartésien est stocké sous forme d'intervalles d'entiers, niveau par niveau.
- {doc}`field` : comment les valeurs d'un champ sont stockées sur ces intervalles, et comment les écrire cellule par cellule ou intervalle par intervalle.
- {doc}`algorithm` : quand parcourir un maillage cellule par cellule et quand le parcourir intervalle par intervalle.
- {doc}`operator_on_subset` : comment sélectionner une partie du maillage avec l'algèbre d'ensembles et ne calculer que sur elle.
- {doc}`graduation` : comment garder des cellules voisines à au plus un niveau d'écart, en l'écrivant avec l'algèbre d'ensembles.

```{toctree}
:caption: Structure de données
:hidden:

interval
field
algorithm
operator_on_subset
graduation
```

## Solveurs

Ces tutoriels écrivent un solveur complet sur un maillage adaptatif.

- {doc}`1d_burgers_amr` : un schéma décentré amont explicite, lancé à partir d'une fonction chapeau et poursuivi au-delà de la formation d'un choc, avec un critère de raffinement qui conserve de petites cellules là où la solution varie.
- {doc}`level_set` : le transport d'une fonction level-set en 2D, avec un maillage adapté autour du contour à chaque pas de temps.
- {doc}`reaction_diffusion` : des schémas en temps implicites pour une équation de réaction-diffusion, résolue avec PETSc.

```{toctree}
:caption: Solveurs
:hidden:

1d_burgers_amr
level_set
reaction_diffusion
```

## Programmes complets

Une fois les tutoriels terminés, partez d'un programme complet proche de votre problème.

- {doc}`../demos` : les programmes du dossier `demos/`, avec pour chacun la cible CMake et une commande pour l'exécuter.
- {doc}`../gallery` : des simulations complètes avec des vidéos de la solution et du maillage, chacune formant un projet autonome.

```{toctree}
:caption: Programmes complets
:hidden:

../demos
../gallery
```
