# Philosophie de {{ project }}

{{ project }} est une bibliothèque C++ pour les méthodes de maillage adaptatif sur des grilles cartésiennes.
Son nom dit comment elle fonctionne : Structured Adaptive mesh and MUlti-Resolution based on Algebra of Intervals.
Au lieu d'un arbre de cellules, elle stocke chaque niveau du maillage sous forme d'ensembles d'intervalles d'entiers, et elle exprime la plupart des opérations sur le maillage comme des opérations d'une algèbre d'ensembles sur ces intervalles.

Cette page explique pourquoi la bibliothèque est construite ainsi, ce que cette conception vous apporte et ce qu'elle coûte.
Elle s'adresse aux lecteurs qui veulent juger si {{ project }} convient à leur problème, et aux contributeurs qui veulent comprendre les raisons qui sous-tendent le code.
Pour une introduction pratique à la structure de données, commencez par le {doc}`tutoriel sur les intervalles <tutorial/interval>`.

## Le problème : les voisines sur un maillage adaptatif

Les méthodes adaptatives placent des cellules fines là où la solution varie et des cellules grossières ailleurs.
La plupart des structures de données conçues dans ce but sont des arbres : un quadtree en 2D, un octree en 3D.
Dans un arbre, ajouter ou retirer une cellule coûte peu une fois que l'on sait où elle va.
Trouver une cellule donnée, en revanche, impose de descendre l'arbre depuis sa racine.

Or trouver des cellules, c'est ce que fait sans cesse un schéma numérique.
Un schéma de volumes finis ou d'éléments finis évalué sur une cellule lit les cellules de son stencil autour d'elle : chaque cellule du maillage a donc besoin de ses voisines, et vite.
Les bibliothèques à base d'arbres améliorent cette localité en ordonnant les feuilles le long d'une courbe de remplissage de l'espace, qui garde proches en mémoire les cellules proches dans l'espace.
p4est, par exemple, calcule sa partition parallèle avec la courbe de Morton ([documentation des forêts de p4est](https://github.com/cburstedde/p4est/blob/master/doc/doxygen/forest.dox)).

{{ project }} prend un autre chemin.
Elle ne cherche jamais les voisines cellule par cellule : elle décrit des groupes entiers de cellules, comme « toutes les cellules du niveau $l$ dont la voisine de droite est au niveau $l + 1$ », et parcourt chaque groupe en une seule passe ordonnée.
Le reste de cette page découle de ce choix.

## Principes

### Stocker des intervalles, pas des cellules

Sur une grille cartésienne, les cellules d'un niveau qui se suivent selon la direction x forment une suite d'indices entiers consécutifs.
{{ project }} stocke une telle suite comme un seul intervalle semi-ouvert $[a, b)$ au lieu de stocker $b - a$ cellules.
En 2D et en 3D, la même idée s'applique une direction plus haut : les lignes qui portent des intervalles en x sont elles-mêmes regroupées en intervalles selon y, et selon z en 3D, avec des décalages qui pointent vers les intervalles de la direction suivante.
Un `samurai::LevelCellArray` contient un niveau sous cette forme, et un `samurai::CellArray` en contient un par niveau.

Un maillage 1D gradué, où des cellules voisines diffèrent d'au plus un niveau, ne demande que quelques intervalles :

```{diagram}
:figure: graded_intervals

Un maillage gradué de 16 cellules sur les niveaux 3 à 5 est stocké en 5 intervalles, au plus deux par niveau.
```

Ce que cela vous apporte :

- La mémoire suit la forme du maillage, pas sa taille.
  La structure du maillage croît avec le nombre d'intervalles, c'est-à-dire avec le nombre d'endroits où une suite de cellules commence ou s'arrête, et non avec le nombre de cellules.
  Une grande région raffinée à un seul niveau coûte une poignée d'intervalles.
- Les valeurs des champs sont contiguës selon x.
  Chaque intervalle porte un `index` tel que la valeur de la cellule $i$ est stockée à la position `index + i`.
  Les valeurs d'un intervalle forment une tranche contiguë du stockage du champ, de sorte qu'un schéma appliqué à un intervalle travaille sur des tableaux entiers.
- La localité vient de la grille elle-même.
  La voisine de la cellule $i$ selon x est la cellule $i + 1$ du même niveau, et la voisine selon y s'obtient en translatant tout l'ensemble d'une ligne (voir le principe suivant).
  Aucune courbe de remplissage de l'espace n'est nécessaire pour rendre les voisines faciles d'accès.

Ce que cela coûte :

- Chercher une cellule isolée n'est pas le chemin rapide.
  Trouver l'intervalle qui contient un point donné examine les intervalles de la ligne correspondante, une direction après l'autre (`samurai::find` dans `algorithm.hpp`).
  Un code qui a besoin des cellules une par une, dans un ordre quelconque, paie chaque recherche ; un code écrit en opérations ensemblistes, non.
- La compression dépend du maillage.
  Un maillage dont le niveau change à chaque cellule a à peu près autant d'intervalles que de cellules, et le gain disparaît.
- Un niveau est immuable.
  Un tableau de cellules d'un niveau (level cell array) est trié et figé.
  Pour modifier le maillage, {{ project }} en construit un nouveau à partir d'une `samurai::CellList`, son pendant modifiable, et y transfère les champs.
  L'adaptation reconstruit le maillage au lieu de le modifier sur place.

La démo [`demos/p4est/simple_2d.cpp`](https://github.com/hpc-maths/samurai/blob/main/demos/p4est/simple_2d.cpp) reconstruit le maillage de l'exemple `simple2` de p4est et affiche la mémoire occupée par chaque partie de la structure du maillage (`samurai::memory_usage` dans `memory.hpp`).
Pour les cellules réelles, elle donne :

| Niveau maximal | Cellules réelles | Structure du maillage pour les cellules réelles | Par cellule |
| --- | --- | --- | --- |
| 9 (par défaut) | 66 379 | 33 688 octets | 0,51 octet |
| 12 (`--max-level 12`) | 4 200 559 | 263 616 octets | 0,063 octet |

Ce sont des comptes, pas des mesures de temps : ils ne dépendent pas de la machine.
Ils dépendent en revanche du maillage : dans cet exemple, la bande $x < 0.25$ est raffinée uniformément jusqu'au niveau maximal, ce qui est le cas favorable pour les intervalles.
Les valeurs d'un champ s'y ajoutent : un champ scalaire de `double` occupe 8 octets par cellule, quelle que soit la structure du maillage.

### Exprimer les opérations sur le maillage en algèbre d'ensembles

Dès lors que les niveaux sont des ensembles d'intervalles, les questions que pose une méthode adaptative deviennent des expressions ensemblistes.
{{ project }} fournit `intersection`, `union_`, `difference`, `translate`, `expand` et `contract`, et `.on(level)` ramène une expression à un niveau commun pour que des cellules de niveaux différents puissent être comparées.
Une expression ne contient aucune cellule : elle est évaluée paresseusement, et les cellules ne sont produites que lors de son parcours.
Comme chaque opérande est trié, un parcours fusionne ses opérandes en une seule passe ordonnée, comme on fusionne deux listes triées.

{ref}`plate-right-neighbor` construit le groupe de la première section, toutes les cellules du niveau $l$ dont la voisine de droite est au niveau $l + 1$, sur le maillage du diagramme ci-dessus avec $l = 3$.

```{plate} Les cellules dont la voisine de droite est plus fine
:figure: right_neighbor_finer
:label: plate-right-neighbor

**Fig. 1.** Les opérandes : les cellules du niveau $l$ et celles du niveau $l + 1$, `cells` désignant `mesh[mesh_id_t::cells]`.
Les repères rouges en pointillés signalent la cellule 2 du niveau 3, dont la voisine de droite est la paire de cellules $[6, 8)$ du niveau 4.

**Fig. 2.** `translate` décale le niveau $l + 1$ d'une cellule vers la gauche.
Une cellule fine qui commence la voisine de droite d'une cellule du niveau $l$ se trouve désormais à l'intérieur de cette cellule : les cellules 6 et 7 passent en 5 et 6, et la cellule 5 se trouve à l'intérieur de la cellule 2 du niveau 3.

**Fig. 3.** L'intersection avec le niveau $l$ est calculée sur le plus fin des niveaux de ses opérandes, le niveau 4, et conserve la cellule 5.
`.on(l)` la ramène au niveau $l$ : le résultat est la cellule $[2, 3)$ du niveau 3, la seule dont la voisine de droite est plus fine.
Avec $l = 4$, la même expression donne la cellule $[7, 8)$ du niveau 4.

*Les schémas de volumes finis trouvent les faces des sauts de niveau avec cette expression, ramenée au niveau $l + 1$ au lieu de $l$, dans `interface.hpp`.*
```

{{ project }} construit ses propres mécanismes à partir de ces expressions :

- les cellules qu'un schéma peut lire sont les cellules réelles élargies du rayon du stencil dans toutes les directions ;
- les cellules du niveau $l$ qui reçoivent la projection de champ du niveau $l + 1$ sont l'intersection des deux niveaux, ramenée au niveau $l$ ;
- avec MPI, les cellules partagées avec un autre rang sont l'intersection des cellules de ce rang et du sous-domaine local, tous deux dilatés du rayon du stencil.

Un opérateur sur sous-ensemble, le noyau que vous passez à une expression ensembliste, s'exécute ensuite sur chaque intervalle du résultat.
Le même mécanisme sert la bibliothèque et l'utilisateur : la projection de champ du README du dépôt tient en une expression ensembliste et quatre lignes d'arithmétique.
La {doc}`référence de l'algèbre d'ensembles <reference/subset>` liste les opérations, et le {doc}`tutoriel sur les expressions ensemblistes <tutorial/operator_on_subset>` en construit une pas à pas.

Ce que cela coûte : il faut penser en ensembles.
Une boucle sur les cellules qui teste le niveau de chaque voisine est la première idée qui vient, et c'est ici la plus lente.
Écrire la même logique sous forme d'intersection ou de différence est plus court quand on y est habitué, mais demande d'autres réflexes.

### Découpler le maillage du schéma

Dans {{ project }}, un schéma s'écrit pour une cellule, ou pour le flux à travers l'interface entre deux cellules de même niveau.
Il ne traite jamais lui-même un saut de niveau : là où un saut se produit, des cellules fantômes au bon niveau participent au calcul, de sorte que le flux est toujours calculé entre deux cellules de même longueur.
Les conditions aux limites sont attachées au champ et remplissent les cellules fantômes hors du domaine.
La {doc}`référence des schémas de volumes finis <reference/finite_volume_schemes>` décrit le côté schéma et la {doc}`référence des conditions aux limites <reference/bc>` le côté bord.

Sur le même maillage, un même flux est calculé sur une face entre deux cellules du niveau 5 et sur une face entre les niveaux 3 et 4 :

```{diagram}
:figure: level_jump_flux

Au saut de niveau, le flux est calculé au niveau 4 à partir de deux cellules fantômes de prédiction qui remplissent la cellule grossière et de deux cellules fines réelles.
La cellule grossière reçoit ce flux et la cellule fine son opposé, de sorte que le schéma reste conservatif.
```

En pratique, un schéma écrit une seule fois s'exécute aussi bien sur les maillages de multirésolution que sur les maillages AMR.
Les démos level-set le montrent : [`level_set_MRA.cpp`](https://github.com/hpc-maths/samurai/blob/main/demos/FiniteVolume/level_set_MRA.cpp) et [`level_set_AMR.cpp`](https://github.com/hpc-maths/samurai/blob/main/demos/FiniteVolume/level_set_AMR.cpp) partagent le même en-tête de schéma, `level_set_schemes.hpp`, sur un maillage de multirésolution et sur un maillage AMR.
Implémenter un nouveau schéma revient à écrire sa formule, pas la gestion du maillage qui l'entoure.

Ce que cela coûte : les cellules fantômes.
Un maillage conserve, à chaque niveau, les cellules fantômes que ses schémas et sa prédiction peuvent lire, et les remplir (projection de champ, prédiction, conditions aux limites, échanges MPI) coûte du temps et de la mémoire à chaque pas.
Le maillage doit savoir à l'avance jusqu'où portent les schémas : c'est pourquoi on le configure avec un rayon du stencil maximal.

### Une seule structure pour la multirésolution et l'AMR

Le maillage de multirésolution (`samurai::MRMesh`) et le maillage AMR (`samurai::amr::Mesh`) dérivent de la même classe de base, `samurai::Mesh_base`, et stockent la même chose : un tableau de cellules (cell array) par identifiant de maillage (mesh id) (cellules réelles, cellules et cellules fantômes, cellules fantômes de projection, etc.).
Ils diffèrent par les collections qu'ils construisent et par la façon dont l'adaptation décide où raffiner.
Les champs, l'algèbre d'ensembles, les schémas et les fonctions de sortie sont communs.

C'est ce qui permet à {{ project }} d'offrir les deux stratégies sans deux bases de code, et à un schéma de passer de l'une à l'autre, comme le font les démos level-set ci-dessus.

## Algèbre d'ensembles statique et dynamique

L'algèbre d'ensembles existe sous deux formes.

### Statique : l'expression est un type

La forme statique, dans `include/samurai/subset/`, encode toute l'expression dans le système de types C++.
`intersection(a, translate(b, d)).on(level)` est un type, et le compilateur voit l'arbre complet : le parcours est inliné, sans appel virtuel ni allocation sur le tas.
C'est la forme qu'utilise la bibliothèque en interne, et celle à employer dans les boucles critiques.
Sa limite : la structure de l'expression doit être connue à la compilation du programme.

### Dynamique : l'expression est construite à l'exécution

La forme dynamique, dans `include/samurai/subset/dynamic/` sous l'espace de noms `samurai::dyn`, construit les mêmes expressions à l'exécution.
Elle couvre les cas que la forme statique ne peut pas traiter : une expression dont les opérandes ou les opérateurs sont choisis à l'exécution, et les liaisons vers d'autres langages comme Python, qui ne peuvent pas instancier des templates C++ arbitraires.
Elle réutilise les algorithmes statiques et efface les types en un seul point, l'objet de parcours (traverser), derrière une interface virtuelle ; la justification se trouve dans la [pull request #485](https://github.com/hpc-maths/samurai/pull/485).

Le prix à payer est la vitesse.
Le benchmark `benchmark/benchmark_dynamic_set.cpp` mesure chaque motif sous les deux formes, en construisant l'expression dans la boucle chronométrée, comme le fait une boucle en temps.
Sur une machine Apple silicon sous Linux (aarch64), avec GCC 15.3, une compilation Release et un seul thread, la forme dynamique s'est montrée de 7 à 27 fois plus lente que la forme statique sur ses onze motifs : de 12 à 18 fois sur trois boîtes fixes, de 7 à 27 fois sur des maillages 2D et 3D adaptés par multirésolution.
Utilisez la forme dynamique quand la structure n'est connue qu'à l'exécution ; gardez la forme statique partout ailleurs.

(philosophy-mr-amr)=

## Multirésolution et AMR : deux stratégies d'adaptation

Les deux stratégies adaptent le même type de maillage.
Elles diffèrent par la façon dont elles décident où placer les cellules.

### Multirésolution : pilotée par les détails

La multirésolution (MR) compare, en chaque cellule, la valeur du champ à la valeur prédite à partir du niveau supérieur.
Cette différence est le détail ; une cellule est déraffinée là où son détail est inférieur à un seuil, epsilon, mis à l'échelle d'un niveau à l'autre selon la régularité supposée de la solution.
Le critère ne dépend pas de l'équation résolue, et le seuil contrôle l'erreur qu'ajoute l'adaptation.
Bellotti, Gouarin, Graille et Massot mettent en œuvre cette approche pour les méthodes de Boltzmann sur réseau dans {{ project }}, avec contrôle de l'erreur, et la décrivent comme moins dépendante du problème que les approches AMR ([J. Comput. Phys. 2022, doi:10.1016/j.jcp.2022.111670](https://doi.org/10.1016/j.jcp.2022.111670) ; voir aussi [arXiv:2102.12163](https://arxiv.org/abs/2102.12163) pour l'analyse d'erreur).
Le coût : les détails demandent des valeurs à tous les niveaux, si bien que le champ est projeté sur toute la hiérarchie, et un appel à l'adaptation effectue jusqu'à une passe par niveau entre les niveaux minimal et maximal (`samurai::make_MRAdapt`, voir le {doc}`guide pratique sur l'adaptation <howto/adapt>`).

Pour deux cellules du niveau 3, le diagramme compare au seuil les valeurs prédites et réelles de leurs enfants.

```{diagram}
:figure: detail_threshold

La valeur d'une cellule est la moyenne de ses deux enfants, et la prédiction conserve cette moyenne : les deux détails d'une cellule sont donc opposés, $d_2 = -d_1$.
Le seuil vaut $\varepsilon_4 = \varepsilon / 2 = 0.04$ pour $\varepsilon = 0.08$ et un niveau maximal de 5.
```

### AMR : pilotée par votre critère

Dans {{ project }}, l'AMR vous laisse écrire vous-même le critère, évalué sur le champ : un gradient, une bande autour d'une level-set, toute règle qui attribue une étiquette à chaque cellule.
Vous appelez ensuite `samurai::graduation` pour que des cellules voisines restent à au plus un niveau d'écart, et `samurai::update_field` pour reconstruire le maillage et transférer le champ ; [`demos/FiniteVolume/AMR_Burgers_Hat.cpp`](https://github.com/hpc-maths/samurai/blob/main/demos/FiniteVolume/AMR_Burgers_Hat.cpp) montre la boucle.
Le critère peut être peu coûteux et adapté à la physique, mais c'est à vous de le concevoir et de le régler pour chaque problème, et {{ project }} ne donne aucune borne sur l'erreur qu'il introduit.

### Choisir entre les deux

Choisissez la MR si vous voulez un critère d'adaptation valable d'un problème à l'autre, avec un seuil d'erreur connu ; choisissez l'AMR si vous savez déjà quelle structure de la solution doit être résolue.
Le {doc}`tutoriel sur la graduation <tutorial/graduation>` explique la contrainte sur laquelle reposent les deux stratégies.

## Calcul parallèle distribué

La structure en intervalles a été conçue en pensant au calcul distribué.
Sous MPI, chaque rang possède un sous-domaine, et les cellules qu'il doit échanger avec un autre rang sont calculées avec la même algèbre d'ensembles que tout le reste, en intersectant des ensembles dilatés (voir le cas MPI dans la liste ci-dessus).
Après l'adaptation, le travail se répartit inégalement entre les rangs, et un module d'équilibrage de charge déplace cellules et champs pour rétablir l'équilibre ; l'une de ses stratégies ordonne les cellules le long d'une courbe de Hilbert.
Ici, la courbe sert au partitionnement, pas à la recherche des voisines.
Voir la {doc}`référence de l'équilibrage de charge <reference/load_balancing>`.

```{admonition} TODO
:class: warning

TODO : le premier objectif de conception de {{ project }} est une gestion du maillage plus efficace que la combinaison d'un arbre et d'une courbe de remplissage de l'espace.
Cette page ne contient ni benchmark comparant {{ project }} à une bibliothèque à base d'arbres comme p4est sur le même problème, ni étude de passage à l'échelle parallèle.
Ajoutez-en un, avec le matériel, la taille du problème, les versions et la méthode de chronométrage, ou citez une publication qui en contient un.
```

## Ce que {{ project }} ne cherche pas à faire

{{ project }} traite l'adaptation cellule par cellule sur des grilles cartésiennes, en 1D, 2D et 3D, où chaque cellule est un segment, un carré ou un cube à un certain niveau.
Plusieurs besoins voisins sortent de son périmètre, et d'autres bibliothèques y répondent.

- L'AMR structurée par blocs (par patchs).
  {{ project }} raffine cellule par cellule ; les variantes par patchs et par blocs ne sont pas implémentées (voir la liste des fonctionnalités dans le README du dépôt).
  AMReX est « un framework logiciel conçu pour construire des applications massivement parallèles de raffinement de maillage adaptatif (AMR) structuré par blocs » ([introduction d'AMReX](https://amrex-codes.github.io/amrex/docs_html/Introduction.html)).
  Sa documentation mentionne aussi la prise en charge des particules, la représentation de géométries complexes par frontières immergées (cellules coupées) et l'accélération GPU avec des backends CUDA, HIP ou SYCL ([README d'AMReX](https://github.com/AMReX-Codes/amrex#features)) ; {{ project }} ne fournit rien de tout cela.
- Les maillages adaptatifs sur une géométrie non cartésienne.
  Un domaine {{ project }} est une union de boîtes, éventuellement trouée, sur une seule grille cartésienne.
  p4est gère « une collection (une forêt) de plusieurs quadtrees ou octrees adaptatifs connectés, en parallèle », dont les racines forment un macro-maillage conforme de quadrilatères ou d'hexaèdres qui recouvre le domaine, et sa documentation indique que ses algorithmes « passent bien à l'échelle sur de grands nombres (10^6) de processus MPI » ([README de p4est](https://github.com/cburstedde/p4est/blob/master/README)).
  Elle fournit aussi la numérotation des degrés de liberté dont les codes d'éléments finis ont besoin, et deal.II s'en sert pour paralléliser sa gestion du maillage (même source).
- Les maillages non structurés : triangles, tétraèdres et polyèdres généraux sortent du cadre de la structure de données.

## Pages connexes

- {doc}`tutorial/interval` : comment un maillage est stocké sous forme d'intervalles, niveau par niveau.
- {doc}`tutorial/operator_on_subset` : les expressions ensemblistes et les opérateurs sur sous-ensemble en pratique.
- {doc}`reference/subset` : l'algèbre d'ensembles.
- {doc}`reference/finite_volume_schemes` et {doc}`reference/bc` : écrire des schémas et des conditions aux limites indépendamment du maillage.
- {doc}`howto/adapt` : l'adaptation par multirésolution.
