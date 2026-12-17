# Guide pratique : créer un maillage samurai

Ce guide vous montre comment créer les trois types de maillage que fournit samurai, et comment régler leurs niveaux et leurs cellules fantômes.

Avant de commencer, il vous faut :

- samurai installé (voir le [guide d'installation](installation.md)) ;
- un domaine sur lequel construire le maillage (voir le [guide pratique sur les boîtes](box.md)).

samurai fournit trois types de maillage :

- **Maillage uniforme** ({cpp:class}`samurai::UniformMesh`) : toutes les cellules ont la même taille, à un seul niveau.
- **Maillage multirésolution** (`samurai::mra::make_mesh`) : les cellules peuvent avoir des tailles différentes, entre un niveau minimal et un niveau maximal, et la multirésolution adapte le maillage à la solution.
- **Maillage AMR (raffinement de maillage adaptatif)** (`samurai::amr::make_mesh`) : les cellules peuvent avoir des tailles différentes, et c'est vous qui les raffinez ou les déraffinez selon votre propre critère.

Pour choisir entre multirésolution et AMR, lisez {ref}`philosophy-mr-amr` : vous y verrez comment chacune décide de l'emplacement des cellules.

## Créer un maillage uniforme

Construisez un `samurai::UniformMesh` à partir d'une boîte et d'un niveau :

```{literalinclude} snippet/mesh/uniform.cpp
  :language: c++
  :end-before: // Print the number
```

Cet exemple crée un maillage uniforme 2D sur la boîte allant de $(0.0, 0.0)$ à $(1.0, 1.0)$ au niveau 4, ce qui donne $2^4$ cellules dans chaque dimension.

Le second paramètre template de `samurai::UniformConfig` fixe le nombre de cellules fantômes autour du domaine.
Il vaut 1 par défaut.
Par exemple, pour obtenir 2 cellules fantômes :

```cpp
using config_t = samurai::UniformConfig<dim, 2>; // 2 ghost cells
```

## Créer un maillage multirésolution

Décrivez le maillage avec {cpp:class}`samurai::mesh_config`, puis passez cette configuration à `samurai::mra::make_mesh` avec la boîte :

```{literalinclude} snippet/mesh/mrmesh.cpp
  :language: c++
  :end-before: // Print the number
```

Cet exemple crée un maillage multirésolution 2D sur la boîte allant de $(0.0, 0.0)$ à $(1.0, 1.0)$, avec un niveau minimal de 2 et un niveau maximal de 5.
Toutes les cellules sont d'abord au niveau maximal, car la multirésolution a besoin de la solution au niveau le plus fin avant de pouvoir déraffiner le maillage.
Le {doc}`guide pratique sur l'adaptation <adapt>` montre comment l'adapter ensuite à votre solution.
Pour partir d'un niveau plus grossier, définissez `start_level` dans la configuration et adaptez le maillage avec `adapt_to_initial_condition`, comme l'explique le {doc}`guide pratique sur l'adaptation <adapt>`.

## Créer un maillage AMR

Utilisez le même `samurai::mesh_config` et passez-le à `samurai::amr::make_mesh`.
Fixez le niveau initial des cellules avec `start_level` :

```{literalinclude} snippet/mesh/amrmesh.cpp
  :language: c++
  :end-before: // Print the number
```

Cet exemple crée un maillage AMR 2D sur la boîte allant de $(0.0, 0.0)$ à $(1.0, 1.0)$, avec toutes les cellules au niveau 4, un niveau minimal de 2 et un niveau maximal de 5.
Sans `start_level`, les cellules sont d'abord au niveau maximal.
Le niveau initial doit être compris entre le niveau minimal et le niveau maximal, sinon la construction du maillage lève `std::invalid_argument`.

## Régler les cellules fantômes et la graduation

Les maillages multirésolution et AMR tirent leurs réglages de stencil et de graduation de `samurai::mesh_config`.
Appelez sur la configuration les méthodes de réglage dont vous avez besoin avant de construire le maillage :

```{literalinclude} snippet/mesh/ghost_config.cpp
  :language: c++
  :start-at: // Prediction stencil radius
  :end-at: auto mesh =
  :dedent:
```

Choisissez les valeurs en fonction de votre schéma numérique :

- `max_stencil_radius` est le nombre de voisins que votre schéma lit dans chaque direction. Il vaut 2 par défaut : samurai porte à 2 toute valeur inférieure lorsqu'il construit le maillage, comme expliqué plus bas.
- `graduation_width` est la largeur, en cellules, du voisinage d'une cellule dans lequel les niveaux diffèrent d'au plus un. Elle vaut 1 par défaut.
- Le second paramètre template de `mesh_config` est le rayon du stencil de l'opérateur de prédiction. Il vaut 1 par défaut, ce qui donne une prédiction d'ordre 3 ($2s+1$ avec $s = 1$).

La largeur de fantômes est le plus grand du rayon du stencil et du rayon du stencil de prédiction.
Lorsqu'il construit le maillage, samurai porte le rayon du stencil à au moins 2, ce qui laisse au bord assez de cellules fantômes pour la reconstruction et pour les transferts entre niveaux.
La largeur de fantômes par défaut est donc 2.
Pour conserver un rayon du stencil de 1, appelez `disable_minimal_ghost_width()` sur la configuration.

## Remplacer la configuration depuis la ligne de commande

Lorsque votre programme appelle `samurai::initialize(argc, argv)` avant de créer le maillage, les options de ligne de commande suivantes remplacent les valeurs fixées dans le code :

| Option | Remplace |
| --- | --- |
| `--min-level` | `min_level` |
| `--max-level` | `max_level` |
| `--start-level` | `start_level` |
| `--max-stencil-radius` | `max_stencil_radius` |
| `--graduation-width` | `graduation_width` |

Par exemple, `./your_program --max-level 7` construit le maillage jusqu'au niveau 7, quelle que soit la valeur de `max_level` dans le code.
Pour conserver les valeurs du code, appelez `disable_args_parse()` sur la configuration.
Le [guide pratique sur les options](options.md) explique comment analyser et lister ces options.

## Vérifier le maillage

Les programmes complets des exemples ci-dessus affichent le nombre de cellules du maillage.
Pour le maillage uniforme, `docs/source/howto/snippet/mesh/uniform.cpp` se termine par :

```{literalinclude} snippet/mesh/uniform.cpp
  :language: c++
  :start-at: // Print the number
  :end-at: std::endl;
  :dedent:
```

Il affiche les $16 \times 16$ cellules au niveau 4, puis les $18 \times 18$ cellules une fois ajoutée la couche d'une cellule fantôme :

```{literalinclude} snippet/mesh/uniform_output.txt
  :language: text
```

Les cellules fantômes entourent la boîte de tous les côtés, coins compris :

```{diagram}
:figure: ghost_ring

Le maillage de niveau 4 de `uniform.cpp` : 256 cellules à l'intérieur du contour épais de la boîte, entourées d'un anneau de cellules fantômes en pointillés.
L'anneau a une cellule de large, car `samurai::UniformConfig<dim>` garde sa largeur de fantômes par défaut, 1.
Chaque rangée de cellules est prolongée d'une cellule fantôme à ses deux extrémités puis recopiée sur les rangées situées juste au-dessus et juste en dessous, si bien que les quatre cellules fantômes des coins font partie de l'anneau et du décompte : $18 \times 18 = 324$, soit 256 cellules et 68 cellules fantômes.
Sous le maillage, l'intervalle d'une rangée selon x, sans puis avec les cellules fantômes.
```

Les programmes multirésolution et AMR comptent les cellules de chaque niveau avec `mesh.nb_cells(level, mesh_id_t::cells)` :

```{literalinclude} snippet/mesh/mrmesh.cpp
  :language: c++
  :start-at: // Print the number
  :end-at: "}"
  :dedent:
```

Le maillage multirésolution a toutes ses cellules au niveau 5 :

```{literalinclude} snippet/mesh/mrmesh_output.txt
  :language: text
```

Le maillage AMR a toutes ses cellules au niveau 4, son niveau initial :

```{literalinclude} snippet/mesh/amrmesh_output.txt
  :language: text
```

Le programme `docs/source/howto/snippet/mesh/ghost_config.cpp` de la section précédente affiche la largeur de fantômes de son maillage et celle du même maillage avec les réglages par défaut :

```{literalinclude} snippet/mesh/ghost_config_output.txt
  :language: text
```

Pour voir chaque sous-maillage (`cells`, `cells and ghosts`, ...) intervalle par intervalle, affichez le maillage lui-même avec `std::cout << mesh`.
Ses lignes sont longues : une ligne contient tous les intervalles d'un niveau dans une direction.

## Pour aller plus loin

- Créez des champs sur le maillage avec le [guide pratique sur les champs](field.md).
- Parcourez les cellules du maillage avec le [guide pratique sur les boucles](loop.md).
- Sauvegardez le maillage pour la visualisation avec le [guide pratique sur la sauvegarde](save.md).
- Adaptez un maillage multirésolution à votre solution avec le {doc}`guide pratique sur l'adaptation <adapt>`.
- Consultez les classes de maillage et les membres de `samurai::mesh_config` dans la {doc}`référence de l'API des maillages <../api/mesh>`.
