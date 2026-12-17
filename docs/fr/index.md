# Documentation de {{ project }}

{{ project }} signifie Structured Adaptive mesh and MUlti-Resolution based on Algebra of Intervals.
C'est une bibliothèque header-only C++ qui stocke des maillages cartésiens adaptatifs sous forme d'ensembles d'intervalles et qui les adapte par multirésolution ou par raffinement adaptatif de maillage (AMR).
La {ref}`plate-adaptive-mesh` montre un tel maillage et les intervalles qui stockent l'une de ses lignes.

```{plate} Le maillage adaptatif et ses intervalles
:figure: adaptive_mesh
:label: plate-adaptive-mesh

**Fig. 1.** Le carré unité, maillé entre le niveau 2 et le niveau 6 : une cellule du niveau $\ell$ a pour côté $1/2^\ell$.
Le maillage est raffiné là où un cercle le traverse.
*b*, les cellules du niveau le plus fin, hachurées en [rouge]{.sm-red}, suivent le cercle.
*c*, loin du cercle, les cellules deviennent plus grossières d'un niveau à la fois, jusqu'au niveau 3.
Deux cellules qui se touchent ne diffèrent jamais de plus d'un niveau : le maillage est gradué.
Pour qu'il le reste, la graduation divise toutes les cellules du niveau 2, et il n'en reste aucune.
*d*, à l'intérieur du disque, rayé de traits fins, les cellules sont de nouveau grossières.

**Fig. 2.** Une cellule de chaque niveau, à l'échelle de la Fig. 1 : chaque niveau divise par deux le côté du niveau précédent.

**Fig. 3.** Coupe *a-a* : les cellules que traverse la ligne *a-a* de la Fig. 1, niveau par niveau.
Chaque niveau les stocke sous forme d'intervalles d'indices semi-ouverts, comptés en cellules de ce niveau :
$[10, 12)$ et $[48, 50)$ au niveau 6,
$[4, 5)$, $[6, 8)$, $[22, 24)$ et $[25, 26)$ au niveau 5,
$[0, 2)$, $[4, 6)$, $[8, 11)$ et $[13, 14)$ au niveau 4,
$[3, 4)$ et $[7, 8)$ au niveau 3.
Le niveau 2 n'a aucune cellule sur cette ligne.
Ensemble, les niveaux couvrent la ligne exactement une fois.
```

```{toctree}
:hidden:
:maxdepth: 1

tutorial/index
howto/index
Philosophie <philosophy>
reference/index
API <api/index>
LBM/index
```

## Pour commencer

- {doc}`Premiers pas <tutorial/getting_started>` : écrire, compiler et exécuter une première simulation adaptative.
- {doc}`Cours pratique samurai <tutorial/hands_on>` : un cours guidé qui part d'un maillage et d'un champ pour arriver à un solveur d'Euler 2D sur un maillage adaptatif.

## Apprendre et utiliser {{ project }}

- {doc}`tutorial/index` : le fonctionnement interne de {{ project }} : intervalles, champs, algèbre d'ensembles et graduation.
- {doc}`howto/index` : les étapes d'une tâche, comme installer {{ project }}, adapter un maillage ou sauvegarder un champ.
- {doc}`philosophy` : pourquoi {{ project }} repose sur les intervalles et l'algèbre d'ensembles, et ce que coûte cette conception.
- {doc}`reference/index` : la description complète des conditions aux limites, de l'algèbre d'ensembles, des schémas et de l'équilibrage de charge.
- {doc}`api/index` : les classes et les fonctions C++, générées à partir des en-têtes.

## Exemples et applications

- {doc}`LBM/index` : les schémas de Boltzmann sur réseau sur des maillages multirésolution, avec les cas tests qui les valident.
- {doc}`demos` : les programmes complets du dépôt, regroupés par méthode (volumes finis, Boltzmann sur réseau, multigrille, MPI), avec la commande qui compile et exécute chacun d'eux.
- {doc}`gallery` : des simulations complètes, avec des vidéos de la solution et du maillage, qui peuvent vous servir de point de départ.

## Contribuer

- [Guide de contribution](https://github.com/hpc-maths/samurai/blob/main/docs/CONTRIBUTING.md) : comment signaler un bogue, mettre en place un environnement de développement et proposer une modification.
