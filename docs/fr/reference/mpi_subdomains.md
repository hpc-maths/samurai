# Sous-domaines et échanges MPI

Avec MPI, chaque processus, ou **rang**, possède un sous-ensemble des cellules du maillage. Ce sous-ensemble définit son **sous-domaine**.
Un rang calcule sur ses propres cellules et stocke comme cellules fantômes les cellules voisines requises par ses stencils.
La couche MPI découvre ces voisines, échange la géométrie nécessaire et met à jour les valeurs des cellules fantômes et les marqueurs d'adaptation.

Cette référence décrit les invariants, l'organisation des données, la séquence de communications et les coûts de cette couche.
Elle s'adresse aux contributeurs qui modifient l'implémentation MPI et aux utilisateurs qui diagnostiquent des exécutions parallèles.
Pour la compilation et l'exécution, consultez le {doc}`guide pratique MPI <../howto/mpi>`.
Pour la migration des cellules, consultez la {doc}`référence sur l'équilibrage de charge <load_balancing>`.

La couche MPI est activée par `SAMURAI_WITH_MPI`.
Elle prend en charge les maillages multirésolution (`MRMesh`) et les maillages construits à partir d'une `Box` ou d'un `DomainBuilder`, dont le domaine peut comporter des trous.
Sauf mention contraire, les noms appartiennent à `samurai` ; ceux qui sont explicitement préfixés par `detail::` appartiennent à `samurai::detail`.

(reference-mpi-rules)=

## Invariants de communication

Deux invariants régissent chaque échange entre deux rangs.

1. **Les décisions d'envoi et de réception sont symétriques.**
   Les deux rangs doivent parvenir indépendamment à la même décision.
   Une réception sans envoi correspondant bloquerait indéfiniment.
   Une fois le voisinage établi, les décisions d'échange qui dépendent du niveau ne reposent donc que sur `LevelBoundingBoxes`, que les deux rangs détiennent à l'identique, et jamais sur la copie, éventuellement incomplète, des cellules d'un voisin.
2. **La géométrie disponible couvre toutes les lectures.**
   À chaque niveau, un rang stocke toutes les cellules voisines situées dans la marge `Mesh_base::neighbourhood_margin()` autour de son sous-domaine.
   Cette marge borne les cellules requises par la construction des cellules fantômes, la prédiction et la graduation.

`NeighbourhoodScope` garantit le premier invariant ; `neighbourhood_margin()` garantit le second.
À la construction d'un maillage, `detail::check_exchange_plan` vérifie que les envois et les réceptions appariés ont des tailles identiques et, dans les compilations de débogage, `detail::check_exchange_plan_cells` vérifie qu'ils contiennent les mêmes cellules dans le même ordre.
Une incohérence interrompt l'exécution avec un diagnostic, au lieu de corrompre silencieusement les données ou de provoquer un interblocage ({ref}`reference-mpi-plan`).

(reference-mpi-example)=

## Exemple fil rouge

Les exemples ci-dessous utilisent un maillage multirésolution bidimensionnel sur quatre rangs.
Le domaine est le carré unité, les niveaux vont de 2 à 6, et le maillage est adapté trois fois à l'indicatrice d'un disque de rayon 0.2 centré en $(0.35, 0.4)$ :

```c++
auto config = samurai::mesh_config<2>().min_level(2).max_level(6);
auto mesh   = samurai::mra::make_mesh(samurai::Box<double, 2>({0., 0.}, {1., 1.}), config);
auto u      = samurai::make_scalar_field<double>("u", mesh);

samurai::make_bc<samurai::Dirichlet<1>>(u, 0.);
auto adapt = samurai::make_MRAdapt(u);
auto mra   = samurai::mra_config().epsilon(1e-2);

// Repeat three times: set u to the disk indicator on the current mesh,
// then call adapt(mra).
```

```bash
mpiexec -n 4 ./example
```

Le constructeur attribue initialement 16 lignes du niveau 6 à chaque rang.
L'adaptation raffine ou déraffine les cellules localement, mais ne change pas leur propriétaire.

```{diagram}
:svg: figures/mpi_subdomains_partition.svg

Partition initiale et maillage adapté. À gauche : cellules possédées, par rang. À droite : pour chaque paire de rangs, les niveaux concernés par les échanges de cellules, de marqueurs et de cellules fantômes (`NeighbourhoodScope::exchanges_with`), et la boîte de niveau 6 de chaque rang (`Mesh_base::subdomain_boxes()`).
```

| Rang | Cellules possédées | Cellules aux niveaux 3, 4, 5, 6 | Niveau possédé le plus grossier | Portée des cellules fantômes |
| --- | --- | --- | --- | --- |
| 0 | 265 | 0, 34, 83, 148 | 4 | 0.75 |
| 1 | 514 | 0, 16, 90, 408 | 4 | 0.75 |
| 2 | 361 | 0, 26, 91, 244 | 4 | 0.75 |
| 3 | 49 | 5, 44, 0, 0 | 3 | 1.5 |

Ici, `max_stencil_radius() = 2`, `prediction_stencil_radius = 1` et `graduation_width() = 1`.
La configuration multirésolution fixe le rayon du stencil à au moins 2, sauf si la largeur de fantômes minimale est explicitement désactivée.
La portée des cellules fantômes est donnée par `ghost_physical_reach()`.

(reference-mpi-partition)=

## Partition et représentation géométrique

### Partition initiale

Pour un maillage construit à partir d'une `Box` ou d'un `DomainBuilder`, le domaine est créé au niveau `mesh_config::start_level()`, qui vaut par défaut le niveau maximal.
`Mesh_base::partition_mesh` attribue à chaque rang un bloc contigu de cellules, dans l'ordre de parcours : avec $n$ cellules au niveau de départ, le rang `r` reçoit les cellules $\lfloor r n / \mathrm{size} \rfloor$ à $\lfloor (r + 1) n / \mathrm{size} \rfloor - 1$.
Les rangs diffèrent donc d'au plus une cellule, quels que soient le nombre et la longueur des intervalles.
Un intervalle à cheval sur deux blocs est partagé entre eux.
Pour une boîte dont le nombre de lignes est un multiple du nombre de rangs, chaque bloc se compose de lignes entières en 2D et de lignes de plans entières en 3D.

Dans l'exemple fil rouge, les 64 lignes du niveau 6 sont réparties en quatre blocs de 16 lignes : le rang `r` possède les lignes $16r$ à $16r + 15$.

Les constructeurs à partir d'un tableau de cellules (cell array) ou d'une liste de cellules (cell list), `Mesh_base(ca, config)`, conservent la répartition de l'appelant : les cellules fournies appartiennent au rang qui les fournit.
Le domaine global est l'union de tous les sous-domaines, assemblée par un unique `all_gather`.

### Modifications de la partition

L'adaptation ne transfère jamais la propriété : le raffinement et le déraffinement ont lieu sur le rang qui possède la cellule.
Seul l'équilibrage de charge modifie la partition.
Il attribue un rang de destination à chaque cellule, migre les cellules et les valeurs des champs, puis construit un nouveau maillage ({doc}`référence sur l'équilibrage de charge <load_balancing>`).
Avec `--load-balancing-at N`, `make_MRAdapt` rééquilibre la charge tous les `N` appels d'adaptation à l'aide de `load_balancing::SFC<load_balancing::Hilbert>`.

### Sous-domaine et boîtes de niveau

Le **sous-domaine** est la région couverte par les cellules possédées par un rang.
`construct_subdomain()` projette toutes les cellules possédées sur le niveau maximal, puis construit une pyramide de niveaux par projection d'ensemble vers l'extérieur (`.on(level)`).
Le résultat est accessible par `Mesh_base::subdomain(level)` pour chaque niveau de 0 à `max_level()`.

`construct_subdomain(ref_mesh)`, appelée lorsque `Mesh_base(ca, ref_mesh)` construit un maillage adapté ou issu d'un équilibrage de charge, vérifie d'abord si les nouvelles cellules couvrent la même région que celles de `ref_mesh`.
Comme les cellules d'un maillage ne se chevauchent pas, les nouvelles cellules couvrent exactement le sous-domaine de `ref_mesh` lorsqu'elles en ont le volume et y sont contenues.
Le volume est comparé en premier, en nombre de cellules du niveau maximal ; ce test est peu coûteux et écarte la plupart des maillages dont la région a changé.
Les nouvelles cellules que `ref_mesh` contient aussi se trouvent dans son sous-domaine : seules les autres sont donc testées contre lui ; après une adaptation, ce sont uniquement les cellules raffinées et déraffinées.
Lorsque les deux tests réussissent, la pyramide du sous-domaine et ses boîtes de niveau sont copiées depuis `ref_mesh`. C'est le cas habituel, puisque l'adaptation ne déplace aucune cellule d'un rang à un autre.
Sinon, par exemple après une migration de cellules par l'équilibrage de charge, le sous-domaine est reconstruit à partir de toutes les cellules possédées, comme décrit ci-dessus.

Au niveau maximal, les sous-domaines sont disjoints.
Aux niveaux plus grossiers, la projection d'ensemble vers l'extérieur peut les faire se chevaucher.
Dans l'exemple fil rouge, les quatre sous-domaines contiennent la même et unique cellule de niveau 0.

À chaque niveau, la plus petite boîte englobante d'un sous-domaine alignée sur les cellules est représentée par `LevelBoundingBox` et calculée par `level_bounding_boxes`.
Les bornes sont semi-ouvertes, $[lo, hi)$, dans chaque direction.
`Mesh_base::subdomain_boxes()` stocke les boîtes locales lorsque plusieurs rangs sont utilisés ; `MPI_Subdomain::boxes` stocke celles de chaque voisin.

| Rang | Niveau 4 | Niveau 5 | Niveau 6 |
| --- | --- | --- | --- |
| 0 | `[0, 16) x [0, 4)` | `[0, 32) x [0, 8)` | `[0, 64) x [0, 16)` |
| 1 | `[0, 16) x [4, 8)` | `[0, 32) x [8, 16)` | `[0, 64) x [16, 32)` |
| 2 | `[0, 16) x [8, 12)` | `[0, 32) x [16, 24)` | `[0, 64) x [32, 48)` |
| 3 | `[0, 16) x [12, 16)` | `[0, 32) x [24, 32)` | `[0, 64) x [48, 64)` |

Dans une direction périodique, une boîte représente aussi ses images périodiques, c'est-à-dire ses translatées d'une période dans un sens ou dans l'autre.
La période à un niveau est l'étendue du domaine, qui est une boîte lorsqu'il est périodique, exprimée en cellules de ce niveau ; `Mesh_base::level_periods()` renvoie ces périodes sous la forme de `LevelPeriods`, nulles dans une direction non périodique.
Après un rééquilibrage selon la courbe de Hilbert, les sous-domaines suivent des tronçons de courbe plutôt que des bandes, et leurs boîtes peuvent se chevaucher fortement.

(reference-mpi-holdings)=

## Données stockées par chaque rang

### Maillage local et domaine global

Chaque rang possède un objet maillage complet pour ses cellules locales.
Il contient :

- les tableaux de cellules des identifiants de maillage (mesh id) `cells`, `cells_and_ghosts`, `proj_cells`, `union_cells` et, pour un `MRMesh`, `reference` ;
- l'union de ses cellules possédées, `Mesh_base::get_union()` ;
- sa pyramide de sous-domaines et ses boîtes de niveau ;
- le domaine global, identique sur tous les rangs ;
- son voisinage, `Mesh_base::mpi_neighbourhood()` ;
- son plan d'échange des cellules fantômes et des marqueurs, `Mesh_base::exchange_plan()`.

`update_sub_mesh` construit les cellules fantômes du schéma à partir des cellules voisines situées à moins de `max_stencil_radius()` du sous-domaine local, et en déduit les cellules fantômes de prédiction par projection d'ensemble.
Une cellule fantôme de prédiction se trouve à moins du rayon de prédiction du sous-domaine, quel que soit le rang qui détient les cellules qui en ont besoin.
Hors du domaine, elle n'appartient à aucun sous-domaine : un rang conserve celles dont les cellules de ses voisins ont besoin à moins du rayon de prédiction de son propre sous-domaine, comme un seul processus les conserve à moins de ce rayon du domaine.
`complete_reference_from_neighbours` ajoute les enfants possédés par d'autres rangs dont les cellules fantômes hors domaine ont besoin, à chaque niveau de la référence, jusqu'à `min_level() - 2`.
Les opérateurs discrets de bord lisent ainsi les mêmes enfants que dans une exécution séquentielle.
Avant ces enfants, elle ajoute les cellules fantômes hors domaine détenues par un voisin et dont le rang de calcul est le rang local (`for_each_owned_outer_ghosts`).
L'adaptation lit ces cellules fantômes à partir du niveau `min_level() - 1` ; sans cette étape, un rang dont les cellules proches du bord sont beaucoup plus fines n'en détiendrait aucune, et aucun rang ne les remplirait.

Le domaine global à chaque niveau, y compris ses coins, ses faces et les recouvrements de leurs couches extérieures (`Domain::direction_overlap`), est stocké dans un `Domain` immuable (`include/samurai/domain.hpp`) via un `std::shared_ptr<const Domain>`.
Les maillages adaptés, les maillages rééquilibrés et les copies des voisins partagent cet objet.
Les recouvrements dépendent de la largeur de cellules fantômes, que le `Domain` contient (`Domain::ghost_width`) : un maillage construit à partir d'un autre avec une largeur différente prend une copie de son domaine et recalcule les recouvrements (`Domain::set_ghost_width`), et l'autre maillage garde les siens.
Le domaine n'est pas sérialisé : un maillage voisin reçu réutilise le pointeur du destinataire.
Des opérations comme `set_origin_point`, `set_scaling_factor` et `box_like` procèdent par copie sur écriture et ne modifient que la copie du maillage appelant.

### Copies des voisins

Chaque voisin est représenté par un `MPI_Subdomain<Mesh>`, qui contient son rang, une copie de son maillage et ses boîtes de sous-domaine.
Le sous-domaine est toujours complet ; les tableaux de cellules peuvent être complets ou restreints à un halo.
`Mesh_base::neighbour_meshes_extent()` distingue ces états :

| État | Contenu de chaque copie de voisin | Quand il se présente |
| --- | --- | --- |
| `NeighbourMeshExtent::halo` | Cellules découpées au halo local aux niveaux partagés ; pas de cellules d'union | Après une construction avec un périmètre restreint, ou après `release_full_neighbour_meshes()` |
| `NeighbourMeshExtent::full` | Toutes les cellules de tous les identifiants de maillage, cellules d'union et configuration | Avec un périmètre complet, ou après `update_mesh_neighbour()` |

```{diagram}
:svg: figures/mpi_subdomains_rank_view.svg

Données des voisins stockées par le rang 3 après la construction. La marge vaut 16 cellules à chaque niveau. Au niveau 6, elle n'atteint que le rang 2 ; au niveau 5, elle atteint aussi le rang 1 ; au niveau 4, elle couvre tout le domaine. Le rang 3 stocke donc toutes les cellules du rang 2, les cellules proches de niveaux 4 et 5 du rang 1, et les cellules de niveau 4 du rang 0.
```

Pour l'exemple fil rouge, les nombres de `cells` stockées sont :

| Détenteur | Copie du rang 0 | Copie du rang 1 | Copie du rang 2 | Copie du rang 3 |
| --- | --- | --- | --- | --- |
| rang 0 | locale | 514 / 514 | 117 / 361 | 49 / 49 |
| rang 1 | 265 / 265 | locale | 361 / 361 | 49 / 49 |
| rang 2 | 117 / 265 | 514 / 514 | locale | 49 / 49 |
| rang 3 | 34 / 265 | 106 / 514 | 361 / 361 | locale |

Chaque entrée donne `stored cells / total cells`.
Un halo peut donc être complet même avec un périmètre restreint.

`ensure_full_neighbour_meshes()` obtient collectivement des copies complètes lorsqu'un algorithme en a besoin.
`release_full_neighbour_meshes()` rétablit sans communication le halo de la construction, à condition que le périmètre soit restreint.
Les deux opérations conservent le plan d'échange, qui ne lit que des cellules du halo.
L'équilibreur de charge les utilise autour des stratégies qui ne déclarent pas `supports_neighbour_halos`.

`update_mesh_neighbour()`, `update_neighbour_subdomain()` et `update_meshid_neighbour(id)` rafraîchissent des copies de **même géométrie**.
Elles conservent le plan enregistré et invalident les tables d'entrées reçues ; une compilation Debug vérifie aussi que le plan reste valide.
Modifier les cellules possédées exige de construire un nouveau maillage, qui redécouvre ou réutilise un voisinage selon le cas et enregistre un nouveau plan.

(reference-mpi-neighbourhood)=

## Découverte des voisins

Deux rangs sont voisins si la construction des cellules fantômes sur l'un d'eux peut lire des cellules possédées par l'autre, y compris à travers un troisième sous-domaine plus mince.
La portée physique des cellules fantômes d'un rang vaut

$$
\operatorname{reach} = (2R + 4P + 4)\,h_{l_{\min}},
$$

où $R$ est `max_stencil_radius()`, $P$ vaut `prediction_stencil_radius` lorsque `min_level() != max_level()` et zéro sinon, et $h_{l_{\min}}$ est la longueur d'une cellule au niveau le plus grossier occupé localement par des cellules possédées.
Un rang vide a une portée nulle.
Les termes $2R$ et $4P + 4$ bornent respectivement la construction des cellules fantômes du schéma et celle des cellules fantômes de prédiction, projection d'ensemble vers l'extérieur comprise.

Dans l'exemple fil rouge, $R = 2$ et $P = 1$, ce qui donne 12 largeurs de cellule grossière : 0.75 pour les rangs 0 à 2 et 1.5 pour le rang 3.
Toutes les paires de rangs sont donc voisines, même si les échanges restreints suppriment ensuite, niveau par niveau, les messages et les cellules inutiles.

`find_neighbourhood` procède en trois étapes :

1. **Échange global compact.** Un `all_gather` collecte un `mpi_neighbor::SubdomainBoundingBox` par rang : la boîte du sous-domaine au niveau maximal en coordonnées physiques, la longueur de ses cellules et sa portée des cellules fantômes.
   Un second collecte le niveau le plus grossier que possède chaque rang.
2. **Filtrage par boîtes englobantes.** Deux rangs sont candidats si leurs boîtes se chevauchent après dilatation par la plus grande des deux portées, avec un minimum d'une cellule du niveau maximal.
   `SubdomainBoundingBox::could_be_neighbor` évalue des écarts entiers en cellules afin que les deux rangs obtiennent exactement le même résultat.
   Les décalages périodiques d'une étendue du domaine sont aussi testés.
3. **Confirmation sur les cellules.** Chaque rang envoie son sous-domaine à ses candidats.
   Un candidat ne reste voisin que si ce sous-domaine intersecte le sous-domaine local dilaté, ou l'une de ses images périodiques.
   Les deux sous-domaines sont pris au niveau le plus grossier que possède l'un des deux rangs.
   La plus grande des deux portées est un nombre de cellules de ce niveau le plus grossier, soit des milliers de cellules du niveau maximal quand les niveaux sont éloignés : au niveau maximal, le sous-domaine envoyé et sa dilatation grandiraient avec elle.
   La projection d'ensemble vers l'extérieur fait qu'un sous-domaine pris à un niveau plus grossier couvre le sous-domaine : aucun voisin n'est manqué, et une paire n'est gardée en trop que si elle dépasse la portée de moins de deux cellules du niveau de comparaison.
   Un voisin en trop coûte des échanges et ne change pas le résultat.

Enfin, `update_neighbour_subdomain()` échange les pyramides de sous-domaines complètes, à partir desquelles chaque rang calcule les boîtes de niveau de ses voisins.

### Réutilisation d'un voisinage

Lorsque `Mesh_base(ca, ref_mesh)` construit un maillage adapté, il peut réutiliser le voisinage de `ref_mesh`.
Un unique `all_reduce` global vérifie, sur chaque rang, que le sous-domaine au niveau maximal est inchangé et que la périodicité et la portée des cellules fantômes actuelles correspondent aux valeurs enregistrées lors de la découverte du voisinage de `ref_mesh`.
Dans ce cas, les rangs voisins, leurs boîtes et leurs sous-domaines sont copiés ; leurs tableaux de cellules sont reçus pendant la finalisation.
Sinon, la découverte est relancée.
Dans une exécution à dix adaptations de l'{ref}`exemple fil rouge <reference-mpi-example>`, où le disque se déplace de $1/128$ par adaptation après la troisième, 9 maillages ont été construits et 5 ont réutilisé leur voisinage.

La portée doit être vérifiée, car le déraffinement peut faire apparaître un niveau local plus grossier et augmenter la portée physique même lorsque le sous-domaine au niveau maximal est inchangé.

La périodicité et la portée sont comparées aux valeurs enregistrées lors de la découverte, et non à celles de la configuration actuelle de `ref_mesh`.
Cette configuration peut changer après la découverte via `cfg()`, et dans la forme auto-référente `mesh = {cells, mesh}`, c'est aussi la configuration du nouveau maillage :

```cpp
mesh.cfg().periodic(true);
mesh = {mesh[mesh_id_t::cells], mesh};
```

Comparer les valeurs actuelles les trouverait alors toujours égales, et le maillage périodique conserverait un voisinage trouvé sans le repliement périodique.
Le même instantané couvre un rayon du stencil modifié via `cfg().max_stencil_radius()`.

(reference-mpi-scope)=

## Périmètre d'échange

La découverte des voisins détermine les rangs susceptibles d'interagir.
`NeighbourhoodScope<dim>` (`mpi/neighbourhood_scope.hpp`) détermine ensuite, indépendamment à chaque niveau, si une paire échange des données et quelles cellules sont envoyées.
Cette séparation évite de traiter comme actif un niveau géographiquement éloigné au seul motif que deux rangs sont voisins à un autre niveau.

| Opération | `NeighbourhoodScope::full()` | `NeighbourhoodScope::restricted(own_boxes, margin, periods)` |
| --- | --- | --- |
| `exchanges_with(boxes, level)` | Toujours vrai | `are_near(own_boxes, boxes, level, margin, periods)` |
| `shares_cells_with(boxes, level)` | Toujours vrai | `are_near(own_boxes, boxes, level, 2 * margin, periods)` |
| `cut_for(lca, boxes, level)` | Renvoie `lca` inchangé | Renvoie `clip(lca, boxes[level], margin, periods[level])` |

`are_near(a, b, level, margin, periods)` est symétrique et renvoie faux si l'un des deux sous-domaines est vide à ce niveau.
Sinon, elle exige que l'écart entre les boîtes soit strictement inférieur à `margin` cellules dans chaque direction, directement ou à travers une direction périodique.
Les images d'une boîte sont ses translatées par toutes les combinaisons de -1, 0 et 1 période selon les directions périodiques ; le test se fait donc direction par direction.
Une paire peut être proche à la fois directement et à travers le repliement périodique, comme le sont deux rangs qui se partagent une direction périodique.
`clip` conserve les lignes et les intervalles situés à moins de `margin` cellules de la boîte cible ou de l'une de ses images périodiques, et préserve l'indice de stockage d'origine de chaque intervalle découpé.
Dans chaque direction, les étendues proches de la boîte et de ses deux images sont fusionnées là où elles se chevauchent, si bien qu'une cellule n'est envoyée qu'une fois, même lorsque la marge dépasse la période aux niveaux grossiers.
`NeighbourhoodScope::of_neighbour(boxes)` renvoie le périmètre à partir duquel un voisin décide, avec ses boîtes et les mêmes marge et périodes, pour les lecteurs qui refont son découpage (`release_full_neighbour_meshes`).

`shares_cells_with` utilise délibérément un test plus large que `cut_for`, et indépendant des cellules.
Le premier garde les décisions d'envoi symétriques ; le second ne transmet que la géométrie requise par le destinataire.

### Choix du périmètre et marge

`Mesh_base::neighbourhood_scope()` renvoie :

- `full()` sans MPI ou lorsque `SAMURAI_WITH_PETSC` est activé ;
- `restricted(subdomain_boxes(), neighbourhood_margin(), level_periods())` sinon, avec ou sans directions périodiques.

Le choix ne dépend que de la compilation et de la configuration du maillage : tous les rangs choisissent donc le même périmètre.
Dans le cas restreint, la marge vaut

$$
\operatorname{margin} = \max\bigl(2R + 4P + 8,\;2(w + 1)\bigr),
$$

exprimée en cellules du niveau traité.
Ici, $w$ est `graduation_width()`, et $P$ le rayon de prédiction configuré.
Le premier terme borne la construction des cellules fantômes avec quatre cellules de marge de sécurité ; le second borne la graduation.
`make_graduation` rejette un périmètre restreint dont la marge est inférieure à $2(w + 1)$ en levant `std::invalid_argument`.
L'exemple fil rouge utilise $\max(16, 4) = 16$ cellules.

```{diagram}
:svg: figures/mpi_subdomains_scope.svg

Cellules de l'identifiant de maillage `cells` échangées par les six paires de rangs pendant la construction du maillage. Le périmètre complet envoie des maillages entiers ; le périmètre restreint les découpe. Les rangs 0 et 2 n'échangent rien au niveau 6, les rangs 1 et 3 n'échangent rien au niveau 6, et les rangs 0 et 3 n'échangent ni au niveau 5 ni au niveau 6.
```

Au niveau 6, les boîtes des rangs 0 et 2 sont séparées de 16 lignes.
Le test de proximité étant strict, cet écart, égal à la marge, exclut tout échange à ce niveau.
Au niveau 5, leur écart est de 8 lignes, et les deux rangs échangent.
Le rang 0 envoie 117 de ses 265 cellules au rang 2, et seulement ses 34 cellules de niveau 4 au rang 3.

(reference-mpi-time-step)=

## Communications pendant un pas de temps

```{diagram}
:svg: figures/mpi_subdomains_time_step.svg

Communications pendant l'adaptation du maillage, l'équilibrage de charge périodique et l'évaluation du schéma. Les étiquettes distinguent les opérations collectives globales, les échanges avec tous les voisins et les échanges dépendant du niveau sous un périmètre restreint.
```

Les routines ci-dessous sont collectives, soit globalement, soit sur les voisinages.
Tous les rangs doivent les appeler dans le même ordre.

### Construction du maillage

Les constructeurs, les itérations d'adaptation qui modifient les cellules et l'équilibrage de charge créent des maillages.
`Mesh_base` exécute la séquence suivante :

1. `construct_subdomain` construit la pyramide de sous-domaines locale et les boîtes, sans communication. Pour un maillage adapté à partir d'un maillage de référence, elle les copie depuis la référence lorsque les cellules possédées couvrent la même région, et les reconstruit sinon ({ref}`partition et sous-domaine <reference-mpi-partition>`).
2. `exchange_neighbour_meshes` réutilise un voisinage de référence après un unique `all_reduce`, ou exécute `find_neighbourhood` et `update_neighbour_subdomain`.
3. `finalize_mesh` invalide les tables d'entrées et les plans d'échange obsolètes, puis échange :
   1. `cells`, avant la construction des cellules fantômes ;
   2. `cells_and_ghosts`, pendant la construction des cellules fantômes de prédiction lorsque `min_level() != max_level()` ;
   3. `reference`, afin que `complete_reference_from_neighbours` puisse ajouter les sources requises par les cellules fantômes hors domaine ;
   4. les identifiants de maillage restants, la `reference` complétée et la configuration.

   Sous un périmètre restreint, `exchange_neighbour_cells` envoie un masque de bits des identifiants de maillage, suivi des niveaux non vides sélectionnés par `shares_cells_with` et découpés par `cut_for`.
   Le domaine, le sous-domaine et l'union ne sont pas inclus.
   Sous un périmètre complet, la dernière étape est `update_mesh_neighbour()`, qui sérialise le maillage complet.
4. `record_exchange_plan` construit et vérifie le plan utilisé par les mises à jour ultérieures des cellules fantômes et des marqueurs.

### Mise à jour des cellules fantômes

`update_ghost_mr(fields...)` met à jour ensemble tous les champs fournis.
Chaque message de sous-domaine contient les valeurs de tous les champs et n'est envoyé qu'aux rangs présents dans le plan au niveau courant.

1. **Passe descendante, de `max_level()` à 0 :** échanger les valeurs d'interface et des cellules fantômes hors domaine, mettre à jour les cellules fantômes périodiques, calculer les cellules fantômes hors domaine avec `update_outer_ghosts`, échanger à nouveau pour redistribuer les cellules fantômes hors domaine depuis leur rang de calcul, copier les coins extérieurs sur les deux niveaux inférieurs, mettre à jour de nouveau les cellules fantômes périodiques, et appliquer la projection de champ vers le niveau immédiatement inférieur.
2. **Passe ascendante, du niveau 1 à `max_level()` :** prédire les valeurs des champs, échanger les sous-domaines et mettre à jour les cellules fantômes périodiques.

Les échanges de sous-domaines utilisent `detail::exchange_subdomains_merged` et le plan enregistré.
Les échanges périodiques utilisent `update_ghost_periodic` et le même plan, une direction périodique après l'autre, car une direction lit dans les coins les cellules fantômes remplies par les directions précédentes.
Les cellules d'interface se trouvent à l'intérieur du domaine global et appartiennent à un rang voisin. Les cellules fantômes hors domaine se trouvent à l'extérieur du domaine global et sont remplies par les conditions aux limites. Toutes ces cellules peuvent se trouver hors du sous-domaine local ; « hors domaine » se rapporte toujours au domaine global, jamais au sous-domaine. Une cellule réelle a un propriétaire, le rang qui la détient ; une cellule fantôme hors domaine n'en a pas, mais elle a un rang de calcul, celui qui évalue sa condition aux limites : le rang dont le sous-domaine contient la cellule de bord à partir de laquelle la condition la remplit, couche par couche (`out_of_domain_ghosts_sent_to`, `out_of_domain_ghosts_received_from`).
Le rang de calcul calcule la valeur et l'envoie aux rangs qui stockent la cellule fantôme.

Sur un domaine qui n'est pas une boîte, une cellule fantôme située en un coin rentrant (le coin d'un trou) se trouve dans la largeur de fantômes des faces de plusieurs directions.
Dans un seul processus, `update_outer_ghosts` traite les directions dans l'ordre +x, -x, +y, -y (+z, -z), et une direction n'écrit la cellule fantôme que si ses tables d'écriture la sélectionnent.
À l'itération du niveau de la cellule fantôme, la condition aux limites et l'extrapolation au-delà de ses couches l'écrivent lorsqu'elle fait face à une cellule de bord de ce niveau, la projection de la condition aux limites lorsqu'elle fait face à une cellule de bord plus fine, et l'extrapolation depuis une cellule fantôme intérieure qui recouvre des cellules de bord plus fines seulement lorsque tout le stencil d'extrapolation se trouve dans la référence.
À l'itération du niveau inférieur, la prédiction l'écrit lorsque son parent fait face à une cellule de bord d'un niveau plus grossier.
La direction qui écrit la cellule fantôme en dernier donne sa valeur, et son rang de calcul est le rang de la cellule de bord de cette direction ; une cellule fantôme qu'aucune direction n'écrit revient à la dernière direction dont la couche extérieure la contient.
`detail::outer_layers_delegated_to_other_directions` (`bc/outer_ghost_selection.hpp`) calcule, pour chaque direction, les cellules fantômes dont elle délègue la valeur à une autre, avec les sélections des tables d'écriture (`detail::outer_layer_written_in_direction`), à partir des cellules et de la référence du rang et de celles que ses voisins ont envoyées, de sorte que la règle ne dépend que du maillage, et non des conditions aux limites du champ.
Seuls les recouvrements des couches extérieures en ont besoin : `Domain` les calcule une fois pour la largeur de cellules fantômes du maillage, ils sont vides sur une boîte, et ailleurs une cellule fantôme revient à la seule direction dont la couche extérieure la contient.

#### Pourquoi les rangs s'accordent sur la direction d'une cellule fantôme

Deux rangs qui détiennent une cellule fantôme hors domaine $g$ de niveau $L$ doivent lui trouver la même direction : chacun décide à partir de ses propres cellules et des copies de ses voisins, et un désaccord leur fait attendre des cellules fantômes différentes.
L'argument ci-dessous utilise $R$ = `max_stencil_radius()`, qui est aussi la largeur de fantômes, $h = \lceil R / 2 \rceil$, le rayon de prédiction $P$ et la marge $M$ du périmètre restreint.

**La règle est ponctuelle.** Le fait que la direction $k$ donne $g$ dépend du domaine, que chaque rang détient en entier, et de l'écriture ou non de $g$ par chaque direction.
Pour savoir si une direction $d$ écrit $g$, on lit, le long de l'axe de $d$ qui passe par $g$ :

| Écriture | Lectures |
| --- | --- |
| projection de la C.L. ($L$ < niveau max) | la référence en $g$ ; l'union des cellules plus fines en $g - t d$, $1 \le t \le h$ |
| C.L. et extrapolation depuis une cellule de bord | la référence en $g$ ; les cellules de $L$ en $g - \ell d$, $1 \le \ell \le R$ |
| extrapolation depuis une cellule fantôme intérieure | la référence en $g - m d$, $0 \le m \le 2R - 1$, où se trouve le stencil ; l'union et les cellules de $L$ en $g - \ell d$, $2 \le \ell \le R$ |
| prédiction ($L$ > niveau min) | la référence en $g$ ; les cellules de $L - 1$ en $p - t d$, $1 \le t \le h$, où $p$ est le parent de $g$ |

**Les cellules sont vues dans la marge.** Soit $c$ une cellule de niveau $l \le L$ d'un rang $N$, à moins de $M$ cellules de niveau $l$ de la boîte d'un rang $A$ à ce niveau, et à moins de $2R + 2P + 2$ cellules de niveau $L$ de celle-ci.
$N$ est un voisin de $A$ : sa portée des cellules fantômes vaut au moins $(2R + 4P + 4) h_L$, puisqu'il possède une cellule de niveau $l \le L$, et `find_neighbourhood` conserve les paires plus proches que la plus grande de leurs portées.
$c$ se trouve dans la boîte de $N$ au niveau $l$, donc les deux boîtes sont à moins de $M$ l'une de l'autre : la paire échange au niveau $l$ (`are_near`), et `cut_for` conserve $c$ dans la copie que reçoit $A$.

**Les cellules lues sont dans la marge.** Une cellule fantôme que détient $A$ se trouve dans la portée de sa construction des cellules fantômes, soit $e = R + 2P + 2$ cellules de niveau $L$ de sa boîte (la moitié de `ghost_physical_reach`).
Les cellules de niveau $L$ lues pour $g$ se trouvent à moins de $e + R = 2R + 2P + 2 < M$ cellules de cette boîte, celles de niveau $L - 1$ à moins de $\lceil e / 2 \rceil + h + 1 < M$ cellules de niveau $L - 1$, et les cellules des niveaux plus grossiers plus près encore.
Les deux rangs voient donc toutes les cellules de niveau $L$ et inférieur que lit la règle : celles du maillage global.

**L'union est calculée à partir des cellules plus grossières.** L'union des cellules plus fines en $x$ ne peut pas être lue à partir des cellules plus fines : une cellule de niveau $L + j$ contenue dans $x$ se trouve jusqu'à $2^j (e + R)$ cellules de son niveau de la boîte de $A$, au-delà de $M$ dès que $j \ge 1$ et $R \ge 2$, et $A$ ne la reçoit pas.
`detail::GatheredCellSets` prend pour union les cellules du domaine au niveau $L$ qu'aucune cellule de niveau $L$ ou inférieur ne recouvre, que les deux rangs connaissent d'après le paragraphe précédent.
`a_face_refined_beyond_the_margin_gives_its_ghosts_on_every_rank` (`tests/mpi/test_outer_ghosts.cpp`) subdivise une face d'un trou du niveau 3 au niveau 7 sur un rang, hors de portée de l'autre : avec la projection des cellules plus fines, les deux rangs attendaient des cellules fantômes différentes et l'exécution s'interrompait.

**Ce qui reste supposé.** L'extrapolation depuis une cellule fantôme intérieure exige que tout son stencil se trouve dans la référence, jusqu'à $e + 2R - 1 = 3R + 2P + 1$ cellules de la boîte de $A$, donc dans la marge dès que $R < 2P + 7$.
Une cellule de la référence n'est cependant pas une cellule du sous-domaine du rang qui la détient : un rang dont la boîte se trouve à $M$ cellules ou plus et dont les cellules fantômes atteignent le stencil n'est pas un voisin, et l'argument ci-dessus ne le couvre pas.
Ce cas n'est pas démontré. `detail::check_exchange_plan_cells` détecte tout désaccord qui en résulte dans les compilations de débogage, et les tests MPI des cellules fantômes hors domaine l'exécutent dans toutes les compilations.

**L'accord n'est pas le résultat séquentiel.** Les rangs peuvent s'accorder sur la direction et sur les cellules qu'ils échangent alors qu'aucun rang ne détient une cellule fantôme de la référence séquentielle, ou que le rang qui projette une cellule fantôme ne détient qu'une partie de ses enfants : tous les rangs reçoivent alors la même valeur fausse, et aucune des deux vérifications n'échoue.
Les tests MPI des cellules fantômes hors domaine comparent donc les valeurs de chaque rang à celles d'une exécution qui place toutes les cellules sur un seul rang, sur une partition en colonnes et sur des partitions qui dispersent les cellules par blocs sur 2, 3 et 4 rangs.

Pour un maillage AMR, `update_ghost` n'effectue aucun échange de sous-domaines.

### Adaptation

Une itération d'adaptation multirésolution, `Adapt::harten`, effectue les étapes suivantes :

1. Mettre à jour les cellules fantômes des champs adaptés avec `update_ghost_mr`.
2. Calculer localement les détails et les marqueurs.
   Pendant le marquage par les détails et la propagation finale des marqueurs, `update_tag_subdomains` échange les marqueurs d'interface à partir du plan : d'abord avec une sémantique d'écrasement (`erase = true`), puis avec un OU bit à bit pour fusionner les contributions.
3. Construire les nouvelles cellules locales et les graduer avec `make_graduation(new_cells, mesh)`, qui utilise `mesh.neighbourhood_scope()`.
   La graduation effectue un unique `all_reduce` pour l'étendue des niveaux.
   Du niveau maximal vers les niveaux inférieurs, `exchange_level_mpi` envoie chaque région requise `F[l]` aux voisins actifs au niveau `l`, découpée par `cut_for`.
   Pour des rayons de stencil d'au moins 2, des échanges de contiguïté au bord et un `all_reduce` se répètent jusqu'à ce qu'aucun rang ne modifie plus `F[l]`.
4. Utiliser un unique `all_reduce` pour détecter un point fixe.
   Si aucune cellule n'a changé nulle part, s'arrêter sans construire de maillage.
5. Sinon, construire le nouveau maillage, mettre à jour les cellules fantômes des autres champs et transférer les valeurs des champs.
   Le transfert lit des cellules fantômes déjà mises à jour et ne requiert aucune communication supplémentaire.

La graduation fonde ses décisions d'échange sur les boîtes de l'ancien maillage et envoie des cellules du nouveau maillage.
C'est valide car l'adaptation ne migre pas de cellules : les anciennes boîtes de sous-domaine bornent les cellules locales nouvellement créées.

### Équilibrage de charge

Des appels explicites à `LoadBalancer`, ou toutes les `N` adaptations avec `--load-balancing-at N`, peuvent migrer des cellules.
La stratégie calcule les destinations, un `all_to_all` distribue les nombres de cellules à migrer, et des messages point à point transfèrent les cellules et les valeurs des champs vers des rangs quelconques.
Si une cellule a été déplacée, un nouveau maillage est construit et découvre son nouveau voisinage.
Si aucune cellule n'a été déplacée globalement, le maillage et les champs restent inchangés.
Consultez la {doc}`référence sur l'équilibrage de charge <load_balancing>` pour l'algorithme complet.

### Évaluation du schéma

Un schéma appelle `update_ghost_if_needed` avant d'évaluer les cellules locales.
L'évaluation des cellules et des flux est locale.
Sur un domaine qui n'est pas une boîte, les conditions aux limites directionnelles appliquées avant les flux d'une direction exigent un échange MPI aux coins rentrants, décrit ci-dessous : tous les rangs doivent y prendre part.
Les deux rangs évaluent une interface entre une cellule possédée et une cellule fantôme, chacun pour sa propre cellule.

Sur un domaine qui n'est pas une boîte, un schéma applique de nouveau les conditions aux limites d'une direction avant ses flux dans cette direction (`FVScheme::apply_directional_bc`) : en un coin rentrant, la mise à jour des cellules fantômes a laissé la valeur de la dernière direction.
Chaque rang les applique à partir de ses propres cellules de bord, puis `update_directional_bc_ghosts` envoie les cellules fantômes de cet axe situées dans la couche extérieure d'un autre axe, du rang de leur cellule de bord vers les rangs qui les détiennent.
Le plan enregistre ces cellules fantômes par axe (`received_directional_bc_ghosts`, `sent_directional_bc_ghosts`, `directional_bc_ghosts_sent_to`) ; sur une boîte, ces listes sont vides et rien n'est envoyé.

Avec MPI, un saut de niveau peut border un voisin dont les cellules sont plus fines que toutes les cellules locales.
`flux_levels` et l'ancien parcours examinent donc les sauts jusqu'à `max_level + 1` des cellules locales, dans la limite du niveau maximal du maillage.
Une interface fine découpée par un bord de sous-domaine peut commencer au second enfant de sa cellule grossière.
C'est le seul cas qui utilise le mode de réception `coarse_odd` des tables de flux ({ref}`sauts de niveau des schémas à flux <reference-flux-based-level-jumps>`).
L'exemple à quatre bandes ne comporte aucune ligne de ce type ; après un rééquilibrage selon la courbe de Hilbert sur trois rangs, il en comporte deux.

### Sorties et quantités globales

`samurai::save` est collective et écrit tous les rangs dans un seul fichier.
Les quantités globales, comme des sommes sur les cellules, exigent une réduction explicite écrite par l'utilisateur ({doc}`guide pratique MPI <../howto/mpi>`).

(reference-mpi-plan)=

## Plan d'échange

`NeighbourExchangePlan` (`mpi/exchange_plan.hpp`) enregistre les échanges de cellules fantômes et de marqueurs une fois par maillage.
Pour chaque niveau et chaque voisin avec lequel des données sont à envoyer ou à recevoir, un `Exchange` stocke quatre listes d'objets `StorageRun`, plus deux par direction périodique, et deux de plus par axe pour les cellules fantômes de C.L. d'un domaine qui n'est pas une boîte.
Un run est une suite semi-ouverte d'indices consécutifs du stockage des champs.

| Liste | Cellules sélectionnées |
| --- | --- |
| `received_interface` | Cellules de référence locales qui appartiennent aussi au sous-domaine et à la référence du voisin |
| `received_out_of_domain_ghosts` | Cellules fantômes hors domaine locales calculées par le voisin (`out_of_domain_ghosts_received_from`) |
| `sent_interface` | Cellules de référence du voisin qui appartiennent aussi au sous-domaine et à la référence locaux |
| `sent_out_of_domain_ghosts` | Cellules fantômes hors domaine du voisin calculées localement (`out_of_domain_ghosts_sent_to`) |
| `received_periodic_ghosts[d]` | Cellules fantômes périodiques locales selon `d` dont l'image, leur translatée d'une période, est une cellule de la référence du voisin |
| `sent_periodic_images[d]` | Cellules de référence locales qui sont l'image d'une cellule fantôme périodique du voisin selon `d` |
| `received_directional_bc_ghosts[axis]` | Cellules fantômes hors domaine locales que la C.L. des faces de `axis` remplit à partir d'une cellule de bord du voisin, dans la couche extérieure d'un autre axe (`directional_bc_ghosts_received_from`) |
| `sent_directional_bc_ghosts[axis]` | Cellules fantômes hors domaine du voisin que la C.L. des faces de `axis` remplit à partir d'une cellule de bord locale, dans la couche extérieure d'un autre axe (`directional_bc_ghosts_sent_to`) |

Les runs des quatre premières listes se suivent dans l'ordre du tableau, de sorte que les cellules reçues, avec ou sans les cellules fantômes hors domaine, forment une seule suite, de même que les cellules envoyées.
Viennent ensuite les listes périodiques, direction par direction, puis, sur un domaine qui n'est pas une boîte, les listes directionnelles, axe par axe, la liste reçue avant la liste envoyée.
Les listes directionnelles sont vides sur une boîte, selon un axe dont les couches extérieures n'en recouvrent aucune autre, et pour les axes qu'un maillage n'a pas.
Les deux rangs parcourent des expressions ensemblistes équivalentes : les cellules envoyées sont donc ordonnées exactement comme le destinataire l'attend.
Les mises à jour des cellules fantômes utilisent `ExchangedCells::interface_and_out_of_domain_ghosts` ; celles des marqueurs utilisent `ExchangedCells::interface`.
Avant les flux d'un axe sur un domaine qui n'est pas une boîte, `update_directional_bc_ghosts(field, axis)` échange `ExchangedCells::directional_bc_ghosts_<axis>` (`directional_bc_ghosts(axis)`), après que `FVScheme::apply_directional_bc` a appliqué de nouveau la C.L. de cet axe ; elle lève `std::invalid_argument` pour un axe que le champ n'a pas.
`update_ghost_periodic` et `update_tag_periodic` échangent les listes périodiques d'une direction à la fois avec `detail::exchange_ranges_on_plan`, et échangent les marqueurs dans les deux sens.
`make_exchange_plan` omet les paires rejetées par `exchanges_with` à un niveau.
Comme il ne lit que des cellules situées à l'intérieur du halo, les copies de voisins complètes et restreintes produisent le même plan.

Pour le rang 1 de l'exemple fil rouge, les nombres de cellules d'interface et de cellules fantômes hors domaine sont :

| Niveau | Depuis le rang 0 | Vers le rang 0 | Depuis le rang 2 | Vers le rang 2 |
| --- | --- | --- | --- | --- |
| 1 | 2 | 2 | 0 | 0 |
| 2 | 4 + 1 | 4 + 1 | 2 + 1 | 4 + 1 |
| 3 | 8 + 2 | 8 + 2 | 15 + 7 | 8 + 2 |
| 4 | 31 + 8 | 24 + 5 | 28 + 8 | 22 + 5 |
| 5 | 49 + 4 | 52 + 4 | 52 + 4 | 52 + 4 |
| 6 | 64 | 72 | 80 | 80 |

Les entrées de la forme `a + b` désignent `a` cellules d'interface et `b` cellules fantômes hors domaine ; une valeur seule ne désigne que des cellules d'interface.
Le rang 1 envoie aussi deux cellules de niveau 1 au rang 3.
Ces deux rangs sont proches aux niveaux 0 à 5, mais leurs références ne partagent aucune autre cellule.

### Vérification

À la fin de `finalize_mesh`, `record_exchange_plan` construit le plan à partir des copies de voisins finalisées.
`detail::check_exchange_plan` échange ensuite les nombres de cellules attendus et compare chaque envoi à la réception correspondante, pour les interfaces, les cellules fantômes hors domaine, les images périodiques de chaque direction et les cellules fantômes de C.L. de chaque axe.
En cas d'incohérence, le rang signale les deux rangs, le niveau, la catégorie et les nombres attendus, puis appelle `abort`.
Sous un périmètre restreint, le diagnostic indique aussi que la marge ne couvre pas le maillage.

Des nombres égaux ne signifient pas des cellules égales : deux sélections différentes de cellules fantômes hors domaine de même taille passeraient la vérification, et les valeurs seraient alors écrites dans les mauvaises cellules fantômes.
Dans les compilations de débogage, une fois que les nombres concordent sur tous les rangs, `detail::check_exchange_plan_cells` envoie par le plan lui-même les coordonnées des cellules de l'interface, avec les cellules fantômes hors domaine, et des cellules fantômes de C.L. de chaque axe, et chaque destinataire les compare, une à une dans l'ordre du message, aux cellules dans lesquelles il stocke les valeurs.
Elle coûte une mise à jour des cellules fantômes de $\mathrm{dim} + 1$ entiers par cellule ; les tests MPI des cellules fantômes hors domaine l'appellent dans toutes les compilations.

Le plan est copié et permuté avec le maillage, et survit aux rafraîchissements d'une géométrie de voisins identique.
Il ne dépend pas des tables d'entrées : fixer `SAMURAI_ENTRY_TABLES=0` le laisse inchangé.

### Exécution des messages

À chaque niveau, `detail::exchange_on_plan` poste un `MPI_Irecv` par voisin dont des cellules sont à recevoir et un `MPI_Isend` par voisin auquel des cellules sont à envoyer, puis attend toutes les requêtes.
La taille des messages provient du plan et n'est pas transmise.
Les types natifs de Boost.MPI, comme `double` associé à `MPI_DOUBLE`, sont envoyés directement ; les autres types trivialement copiables sont envoyés sous forme d'octets.
Les tampons sont réutilisés d'un niveau à l'autre pendant une mise à jour des cellules fantômes.
Les tags MPI sont réservés au-dessus des autres conventions de samurai et calculés par `detail::plan_tag` sous la forme `base + 4 * level + message kind`.

(reference-mpi-determinism)=

## Indépendance vis-à-vis de la partition et reproductibilité

L'invariant visé est que toute partition produise le même maillage global et les mêmes valeurs de champs qu'une exécution séquentielle, à l'ordre des réductions en virgule flottante près.
L'implémentation le garantit au moyen de cinq mécanismes :

- **Sémantique globale de la graduation.** Chaque niveau combine la région requise locale avec celles des voisins ; la contiguïté au bord utilise de même des cellules locales et distantes.
- **Un seul rang de calcul par cellule fantôme hors domaine.** Le propriétaire de la cellule de bord en vis-à-vis calcule chaque couche de cellules fantômes, puis en distribue la valeur.
- **Références de bord complètes.** `complete_reference_from_neighbours` fournit les mêmes enfants que ceux que lirait un opérateur discret de bord séquentiel.
- **Adaptation locale.** L'adaptation ne migre jamais de cellules ; l'équilibrage de charge transfère explicitement les cellules et les valeurs.
- **Ordre déterministe des messages.** Les échanges suivent l'ordre du voisinage, trié par rang.

`python/compare.py` compare les exécutions parallèles aux exécutions séquentielles.
La CI exécute les démos sur 1, 2, 3, 4 et 9 rangs ; `tests/test_load_balancing.py` applique la même comparaison à chaque stratégie d'équilibrage de charge.

Deux réserves subsistent :

- les réductions globales écrites par l'utilisateur peuvent différer sur leurs derniers chiffres, car l'ordre des additions dépend de la partition ;
- le contenu des maillages locaux et les performances dépendent du nombre de rangs et de l'équilibrage de charge, même lorsque les résultats globaux sont équivalents.

(reference-mpi-costs)=

## Coûts et compromis

- **La découverte des voisins est globale.** `find_neighbourhood` rassemble une boîte englobante par rang sur chaque rang : cette étape a donc des coûts globaux en mémoire et en communication.
  Réutiliser un voisinage remplace la découverte par un unique `all_reduce`.
- **Les cellules grossières élargissent le voisinage.** La portée des cellules fantômes est mesurée au niveau localement occupé le plus grossier.
  Une seule région grossière peut rendre voisins de nombreux rangs.
  Le périmètre restreint limite la géométrie et les échanges qui en résultent aux niveaux et aux cellules proches.
- **Le périmètre restreint réduit le temps d'échange des maillages.** Sur huit rangs, [#841](https://github.com/hpc-maths/samurai/pull/841) rapporte 15.5 s au lieu de 30.0 s pour la double réflexion de Mach de samurai-euler aux niveaux 3 à 8, et 0.94 s au lieu de 1.94 s pour `finite-volume-advection-2d` au niveau maximal 10.
  Ce sont des mesures particulières, et non des bornes générales de performance.
- **La construction du plan a un coût fixe par maillage.** `record_exchange_plan` parcourt les interfaces avec chaque voisin actif à chaque niveau et échange les nombres de vérification, même si aucune mise à jour des cellules fantômes ne suit.
- **Une migration peut payer une partie de la vérification du sous-domaine avant la reconstruction.** Le plus souvent, `construct_subdomain(ref_mesh)` constate dès la comparaison des volumes que la région a changé.
  Lorsqu'une migration conserve le volume d'un sous-domaine, les cellules qui ont changé sont en outre testées contre le sous-domaine de `ref_mesh` avant que toutes les cellules possédées soient projetées.
- **L'équilibrage de charge n'est pas local au voisinage.** Les nombres de cellules à migrer passent par `all_to_all`, et les stratégies peuvent attribuer des cellules à n'importe quel rang.
- **Les copies complètes des voisins consomment de la mémoire.** Des stratégies comme `Metis`, `Scotch` et `Diffusion` demandent des maillages voisins complets.
  L'équilibreur de charge les ramène à des halos lorsqu'aucune cellule ne se déplace.

(reference-mpi-headers)=

## Annexe : carte de l'implémentation

| En-tête | Rôle | Principales entités |
| --- | --- | --- |
| `mesh.hpp` | Partition, sous-domaine, géométrie des voisins, échanges de maillages et enregistrement du plan | `Mesh_base::partition_mesh`, `construct_subdomain`, `subdomain_boxes`, `neighbourhood_margin`, `neighbourhood_scope`, `level_periods`, `find_neighbourhood`, `exchange_neighbour_meshes`, `finalize_mesh`, `exchange_neighbour_cells`, `update_mesh_neighbour`, `update_neighbour_subdomain`, `update_meshid_neighbour`, `ensure_full_neighbour_meshes`, `release_full_neighbour_meshes`, `exchange_plan`, `MPI_Subdomain`, `NeighbourMeshExtent` |
| `domain.hpp` | Domaine immuable partagé par des maillages apparentés | `Domain` |
| `mpi/subdomain_bbox.hpp` | Boîtes englobantes physiques utilisées pour le filtrage des voisins | `mpi_neighbor::SubdomainBoundingBox`, `mpi_neighbor::compute_subdomain_bbox` |
| `mpi/level_bounding_boxes.hpp` | Boîtes de cellules par niveau, périodes du domaine, tests de proximité et découpage | `LevelBoundingBox`, `LevelBoundingBoxes`, `LevelPeriods`, `level_bounding_boxes`, `are_near`, `clip` |
| `mpi/neighbourhood_scope.hpp` | Sélection des échanges par niveau et politique de découpage | `NeighbourhoodScope` |
| `mpi/outer_ghost_owner.hpp` | Rang de calcul des cellules fantômes hors domaine, utilisé par le plan d'échange et par la complétion de la référence | `for_each_owned_outer_ghosts`, `outer_layers_delegated`, `OuterGhostsDelegatedByDirection` |
| `bc/outer_ghost_selection.hpp` | Cellules fantômes hors du domaine qu'écrit chaque direction de la mise à jour des cellules fantômes, partagées par les tables d'écriture et par le rang de calcul (détails d'implémentation) | `detail::outer_layers_delegated_to_other_directions`, `detail::outer_layer_written_in_direction`, `detail::GatheredCellSets` |
| `mpi/exchange_plan.hpp` | Plans des cellules fantômes et des marqueurs, cellules fantômes hors domaine et exécution des messages | `NeighbourExchangePlan`, `StorageRun`, `RunRange`, `ExchangedCells`, `out_of_domain_ghosts_sent_to`, `out_of_domain_ghosts_received_from`, `make_exchange_plan`, `detail::exchange_on_plan`, `detail::exchange_ranges_on_plan`, `detail::exchange_field_values_on_plan`, `detail::pack_runs`, `detail::unpack_runs`, `detail::check_exchange_plan`, `detail::check_exchange_plan_cells`, `directional_bc_ghosts`, `directional_bc_ghosts_sent_to`, `directional_bc_ghosts_received_from`, `detail::plan_tag` |
| `mpi/serialization_traits.hpp` | Sérialisation par valeur des conteneurs de cellules | Traits de sérialisation pour `Interval`, `LevelCellArray` et `CellArray` |
| `ghost_construction.hpp` | Parties de la construction des cellules fantômes qui ne dépendent pas du type de maillage | `detail::add_intervals_to`, `detail::add_expanded_cells`, `detail::GhostReachFilter`, `detail::add_neighbour_scheme_ghosts`, `detail::add_periodic_scheme_ghosts` |
| `mr/mesh.hpp` | Géométrie des cellules fantômes multirésolution | `MRMesh::update_sub_mesh_impl` |
| `algorithm/update_ghost_mr.hpp` | Mise à jour des cellules fantômes multirésolution | `update_ghost_mr`, `detail::update_ghost_mr_aggregated`, `detail::exchange_subdomains_merged` |
| `algorithm/update_subdomain.hpp` | Échange des marqueurs d'interface | `update_tag_subdomains` |
| `algorithm/update_periodic.hpp` | Échange périodique des cellules fantômes et des marqueurs à partir du plan | `update_ghost_periodic`, `update_tag_periodic` |
| `periodic_bands.hpp` | Cellules fantômes périodiques d'un niveau et leurs images, pour le plan et les copies locales | `detail::PeriodicBands` |
| `algorithm/graduation.hpp` | Graduation et échange des régions par niveau | `make_graduation`, `exchange_level_mpi` |
| `mr/adapt.hpp` | Adaptation et équilibrage de charge optionnel | `Adapt`, `make_MRAdapt` |
| `load_balancing/` | Stratégies de partitionnement et migration | Consultez la {doc}`référence sur l'équilibrage de charge <load_balancing>` |

`mpi/serialization_traits.hpp` détermine le format des données transmises.
Tous les rangs d'un exécutable doivent donc être compilés à partir d'en-têtes compatibles.

(reference-mpi-settings)=

## Annexe : paramètres

| Paramètre | Effet |
| --- | --- |
| `SAMURAI_WITH_MPI` (CMake `WITH_MPI`, `SAMURAI_WITH_MPI`) | Active la couche MPI |
| `SAMURAI_WITH_PETSC` | Impose le périmètre complet et des maillages voisins complets |
| `mesh_config::periodic(...)` | Ajoute les images périodiques des boîtes au périmètre restreint |
| `mesh_config::max_stencil_radius(r)`, `--max-stencil-radius` | Contribue à la portée des cellules fantômes et à la marge |
| `mesh_config::graduation_width(w)`, `--graduation-width` | Contribue à la marge |
| `mesh_config::start_level(l)`, `--start-level` | Fixe le niveau de la partition initiale |
| `--load-balancing-at N` | Rééquilibre la charge tous les `N` appels à `make_MRAdapt` selon la courbe de Hilbert |
| `--dont-redirect-output` | Conserve la sortie standard des rangs non nuls |
| `--timers` | Rapporte `exchange neighbour meshes`, `update_mesh_neighbour`, `update_meshid_neighbour`, `complete_reference_from_neighbours`, `record_exchange_plan`, `make_graduation` et `ghost update` |

(reference-mpi-tests)=

## Annexe : tests

| Fichier | Couverture |
| --- | --- |
| `tests/test_level_bounding_boxes.cpp` | Boîtes de niveau, `are_near` et `clip`, avec et sans images périodiques |
| `tests/mpi/test_neighbourhood_exchanges.cpp` | Boîtes des voisins ; périmètre et marge ; réutilisation du voisinage ; halos ; graduation restreinte et complète ; invariance et validation du plan ; échanges de cellules fantômes et de marqueurs pour plusieurs types de valeurs, avec et sans tables d'entrées ; adaptation avec équilibrage de charge ; copies complètes pour les stratégies qui les exigent ; périmètre restreint et listes périodiques du plan pour les maillages périodiques |
| `tests/mpi/test_ghost_update_parallel.cpp` | Valeurs des cellules fantômes en 2D et en 3D pour des rayons de stencil de 1 à 3, cas périodiques et non périodiques, et voisinages traversant des sous-domaines intermédiaires |
| `tests/mpi/test_outer_ghosts.cpp` | Les cellules fantômes hors domaine échangées de part et d'autre d'une fente ou d'un interstice diagonal du domaine ne contiennent aucune cellule du domaine ; les cellules fantômes hors domaine d'un trou coupé entre les rangs, d'une face de trou raffinée du niveau 3 au niveau 7 au-delà de la marge d'un autre rang ou dispersée sur les rangs, et d'un trou cubique dispersé sur les rangs sont celles d'une exécution séquentielle, aucune ne reste non remplie, et les rangs échangent les mêmes cellules ; les cellules fantômes de C.L. directionnelles d'un axe que le champ n'a pas et les cellules fantômes déléguées par une direction non cartésienne sont refusées ; une boîte construite à partir de ses cellules a le plan d'une boîte ; une cellule fantôme qu'aucun rang ne détient a un seul rang de calcul |
| `tests/mpi/test_initial_partition.cpp` | Partition initiale d'une boîte qui a moins de lignes que de rangs et de domaines `DomainBuilder` troués en 1D et en 2D : chaque cellule sur un seul rang, au plus une cellule d'écart entre les rangs |
| `tests/mpi/test_petsc_domain_shapes.cpp` | L'assemblage PETSc refuse un domaine troué sur plusieurs rangs, et donne la solution d'un pas de diffusion implicite sur une boîte construite à partir de cellules, quelle que soit la partition |
| `tests/mpi/test_flux_hole.cpp` | Flux WENO5 autour d'un trou comparés à une exécution avec toutes les cellules sur le rang 0, avec les cellules de bord du trou sur un autre rang que les cellules qui lisent leurs cellules fantômes, et sur un maillage construit à partir d'un `DomainBuilder` avec la partition de son constructeur |
| `tests/mpi/test_mr_outer_ghosts.cpp` | Les détails de l'adaptation ne lisent aucune cellule fantôme hors domaine non remplie à partir du niveau `min_level() - 1`, y compris sur des maillages périodiques dans une direction, où un voisin peut n'être atteint qu'à travers le repliement périodique |
| `tests/mpi/test_lb_ghosts.cpp` | Cellules fantômes d'un champ affine après équilibrage de charge sur des sous-domaines qui se touchent par les coins |
| `tests/mpi/test_entry_tables_neighbours.cpp` | Invalidation des tables d'entrées lors du rafraîchissement des copies de voisins |
| `tests/test_load_balancing.py` | Chaque stratégie comparée à l'exécution séquentielle avec `python/compare.py` |

(reference-mpi-limits)=

## Annexe : limitations connues

- **Mises à jour des cellules fantômes en multirésolution uniquement.** `update_ghost` n'effectue aucun échange de sous-domaines pour les maillages AMR.
- **Pas de `DomainBuilder` périodique.** Un maillage construit à partir d'un `DomainBuilder` ne peut pas être périodique, avec ou sans MPI.
- **Pas de PETSc sur plusieurs rangs pour un domaine qui n'est pas une boîte.** L'assemblage PETSc attribue à chaque cellule fantôme hors domaine le rang d'une cellule de bord voisine ; en un coin rentrant, la cellule fantôme est voisine des cellules de bord de deux faces, qui peuvent se trouver sur deux rangs, et les rangs ne s'accordaient pas sur son propriétaire. `petsc::compute_cell_ownership` lève `std::runtime_error` sur plusieurs rangs lorsque le domaine ne remplit pas sa boîte englobante, calculée à partir de ses cellules puisque `is_box()` ne reconnaît qu'un domaine construit à partir d'une `Box`.
- **PETSc exige le périmètre complet.** L'assemblage PETSc lit des maillages voisins complets.
- **La découverte des voisins est globale.** Chaque rang rassemble une boîte englobante par rang.
- **Les compilations doivent être compatibles.** Les traits de sérialisation et les formats de message dépendent des en-têtes.
- **Les mises à jour des voisins exigent une géométrie inchangée.** Les routines de rafraîchissement ne peuvent pas intégrer d'autres cellules possédées ; construisez plutôt un nouveau maillage.
