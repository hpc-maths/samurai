# Graduation, cas 2 : cellules qui se chevauchent

Dans ce tutoriel, nous partons d'un maillage 2D formé de cellules de plusieurs niveaux qui se chevauchent : une région du domaine peut être couverte à la fois par des cellules de deux niveaux.
Nous supprimons d'abord les chevauchements, puis nous rendons le maillage gradué avec l'algorithme du {doc}`cas 1 de la graduation <graduation_case_1>`.
Le programme complet est la démo {download}`graduation_case_2.cpp <../../../demos/tutorial/graduation_case_2.cpp>`.

Cette page fait partie de la {doc}`série sur la graduation <graduation>`, qui indique ce qu'il vous faut avant de commencer.

## Compiler et lancer la démo

Depuis la racine du dépôt, compilez la cible de la démo et lancez-la avec `--with-corner`, comme dans le {doc}`cas 1 <graduation_case_1>`, pour que la graduation tienne compte aussi des coins des cellules :

```bash
cmake --build build --target tutorial-graduation-case-2
./build/demos/tutorial/tutorial-graduation-case-2 --with-corner
```

La démo affiche une ligne par itération de chaque boucle, `Iteration for remove intersection: <n>` puis `Iteration for graduation: <n>`.
Elle écrit trois maillages dans le répertoire courant, chacun sous la forme d'un fichier `.xdmf` et de son fichier de données `.h5` :

- `graduation_case_2_initial` : le maillage avec chevauchements ;
- `graduation_case_2_without_intersection` : le maillage après la suppression des chevauchements ;
- `graduation_case_2_graduated` : le maillage gradué.

La démo accepte les options suivantes :

| Option | Défaut | Effet |
| --- | --- | --- |
| `--minimum-level` | 1 | Niveau le plus bas des cellules ajoutées au hasard. |
| `--maximum-level` | 7 | Borne des niveaux des cellules ajoutées au hasard ; les niveaux tirés lui restent inférieurs. |
| `--with-corner` | désactivée | Ajoute les quatre directions diagonales aux quatre directions des axes du stencil de graduation, comme dans le cas 1. |
| `--path` | répertoire courant | Répertoire des fichiers de sortie. |
| `--filename` | `graduation_case_2` | Préfixe des noms des fichiers de sortie. |

`--help` les liste avec les options communes à tous les programmes {{ project }}.

## Générer un maillage avec chevauchements

Nous construisons le maillage initial dans le domaine $[0, 1] \times [0, 1]$ en ajoutant des cellules à des niveaux et des positions aléatoires :

```{literalinclude} ../../../demos/tutorial/graduation_case_2.cpp
:language: c++
:start-at: auto generate_mesh
:end-before: int main(
```

`min_level` et `max_level` bornent les niveaux des cellules ajoutées, et `nsamples` est le nombre de cellules ajoutées.

La fonction ajoute d'abord la cellule $(0, 0)$ au niveau 0, qui couvre tout le domaine $[0, 1] \times [0, 1]$.
Cette cellule garantit que le maillage final couvre tout le domaine.

Elle ajoute ensuite `nsamples` cellules, avec les tirages aléatoires suivants :

- le niveau, entre `min_level` et `max_level - 1` ;
- les indices `x` et `y` de la cellule à ce niveau, entre 0 et $2^{\text{level}} - 2$.

`xt::random::randint` tire dans l'intervalle semi-ouvert `[lower, upper)`, d'où l'exclusion des bornes supérieures.
`xt::random::seed(42)` fixe la graine du générateur aléatoire, si bien que la démo construit le même maillage à chaque exécution.

`samurai::CellArray<dim>(cl, true)` construit le tableau de cellules (cell array) à partir de la liste de cellules (cell list) et calcule l'indice de chaque intervalle, ce dont nous avons besoin pour attacher le champ `tag` au maillage.

La {ref}`plate-graduation-case-2` suit le maillage de la démo au fil des deux étapes de cette page.
Sa Fig. 1 est le maillage ainsi construit : de petites cellules se superposent aux grandes cellules qui les contiennent.

```{plate} Le maillage de la démo, des chevauchements à un maillage gradué
:figure: overlap_removal
:label: plate-graduation-case-2

**Fig. 1.** Le maillage initial, 66 cellules des niveaux 0 à 6.
*a*, une cellule de niveau 5 dessinée par-dessus les cellules plus grossières qui la contiennent ; les cellules couvertes sont cernées d'un trait épais.

**Fig. 2.** Le maillage sans chevauchement, 214 cellules des niveaux 3 à 6.
*b*, les 167 cellules ajoutées par la suppression des chevauchements, en lavis gris.
Ce maillage n'est pas gradué : des cellules des niveaux 3 et 5 se touchent.

**Fig. 3.** Le maillage gradué, 349 cellules des niveaux 3 à 6.
*c*, les 174 cellules ajoutées par la graduation, hachurées en [rouge]{.sm-red}.

*Les maillages sont les trois fichiers que la démo enregistre avec `--with-corner` et ses niveaux par défaut.
Elle effectue 7 itérations de la suppression des chevauchements et 3 de la graduation.
Sans `--with-corner`, la graduation aboutit à 310 cellules et laisse des sauts de deux niveaux à travers les coins.*
```

## Supprimer les chevauchements

Une cellule de niveau `level_below` chevauche les cellules d'un niveau plus fin `level` lorsque leur intersection n'est pas vide.
Nous raffinons chacune de ces cellules grossières, et nous recommençons jusqu'à ce qu'il ne reste plus aucun chevauchement.
Comme dans le cas 1, un champ booléen `tag` marque les cellules à raffiner, et seule l'expression ensembliste change : les cellules de `level` ne sont pas translatées.

```{literalinclude} ../../../demos/tutorial/graduation_case_2.cpp
:language: c++
:start-at: std::size_t ite = 0;
:end-before: samurai::save(path, fmt::format("{}_without_intersection"
:dedent:
```

Pour chaque couple de niveaux tel que `level_below < level`, `intersection(ca[level], ca[level_below]).on(level_below)` donne les cellules de `level_below` situées sous des cellules de `level`, et nous les marquons.
Nous construisons ensuite le nouveau maillage à partir de `tag` comme dans le cas 1 : chaque cellule marquée est remplacée par ses quatre enfants.
Une cellule grossière peut se trouver plusieurs niveaux sous une cellule fine, si bien que la boucle tourne jusqu'à ce que le maillage ne change plus.

Le diagramme ci-dessous suit la boucle sur un maillage 1D : une cellule de niveau 0 contenant une cellule de niveau 3.
Chaque itération marque une cellule grossière et la découpe, et la nouvelle cellule qui couvre encore la cellule fine est marquée à l'itération suivante.
Le maillage que laisse cette boucle n'a plus de chevauchement, mais il n'est pas encore gradué : une cellule de niveau 1 touche une cellule de niveau 3.
La partie basse du diagramme est la boucle de graduation de la section suivante, qui le rend gradué.

```{diagram}
:figure: overlap_passes

En haut, les cellules marquées par `intersection(ca[level], ca[level_below]).on(level_below)`, en rouge, itération après itération.
En bas, la graduation du résultat avec le stencil 1D `{-1, 1}` ; les cellules qu'elle ajoute sont hachurées en rouge.
```

À la fin, les cellules grossières qui se chevauchaient ont été remplacées par des cellules autour des cellules fines, comme sur la Fig. 2 de la {ref}`plate-graduation-case-2`.

## Rendre le maillage gradué

Le maillage n'a plus de chevauchement : nous le rendons gradué avec la boucle du {doc}`cas 1 de la graduation <graduation_case_1>`, avec les mêmes stencils, à savoir les directions des axes, et aussi les directions diagonales avec `--with-corner` :

```{literalinclude} ../../../demos/tutorial/graduation_case_2.cpp
:language: c++
:start-after: // Make the mesh graded
:end-before: samurai::save(path, fmt::format("{}_graduated"
:dedent:
```

La Fig. 3 de la {ref}`plate-graduation-case-2` montre le résultat : les cellules ajoutées par la graduation forment des couches de tailles intermédiaires autour des cellules les plus fines.

## Ce que nous avons construit

Nous avons transformé un ensemble de cellules qui se chevauchent en un maillage gradué en deux étapes : une intersection des niveaux sans translation supprime les chevauchements, puis la graduation du cas 1 supprime les sauts de plus d'un niveau entre voisines.

## Pour aller plus loin

- {doc}`graduation_case_3` garde un maillage gradué pendant qu'un critère le raffine.
- {doc}`graduation` liste les fonctions de graduation de la bibliothèque.
