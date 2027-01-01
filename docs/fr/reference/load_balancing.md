# Équilibrage de charge

Avec MPI, l'adaptation du maillage déplace le travail d'un processus à l'autre : les cellules suivent la solution, et non la décomposition de domaine initiale.
Le module d'équilibrage de charge redistribue les cellules, ainsi que les champs qu'elles portent, entre les sous-domaines.

Le module se trouve dans `include/samurai/load_balancing/`, dans l'espace de noms `samurai::load_balancing`.
Le pilote et les stratégies ne sont compilés que si {{ project }} est construit avec `WITH_MPI=ON` ; les politiques de poids, la {ref}`structure de métriques <reference-load-balancing-metrics>` et `local_load()` sont aussi disponibles sans MPI.
Les exemples de cette page utilisent l'alias `namespace lb = samurai::load_balancing;`.

La page comporte une section par type de contenu :

- {ref}`reference-load-balancing-design` explique comment le module est découpé, et pourquoi ;
- {ref}`reference-load-balancing-behavior` décrit ce que fait le pilote à l'exécution et comment l'adaptation multirésolution l'appelle ;
- {ref}`reference-load-balancing-options` liste toutes les options et leurs valeurs par défaut ;
- {ref}`reference-load-balancing-weights`, {ref}`reference-load-balancing-metrics` et {ref}`reference-load-balancing-strategies` décrivent le comportement de chaque brique ;
- {ref}`reference-load-balancing-choosing` compare les stratégies, avec les mesures sur lesquelles repose la comparaison ;
- {ref}`reference-load-balancing-tools` décrit la démo, le benchmark et les tests.

(reference-load-balancing-design)=

## Conception

Cette section décrit la conception du module.

Le module sépare deux responsabilités :

- une **stratégie** décide où va chaque cellule.
  Elle implémente `partition(mesh, weight)`, qui renvoie un champ `int` contenant le rang de destination de chaque cellule locale, et `name()`, qui l'identifie dans les statistiques.
  Une stratégie ne migre jamais de cellules, n'envoie jamais de valeurs de champ et ne modifie jamais le maillage.
  Le concept `lb::PartitionStrategy` formalise ce contrat ;
- le **pilote**, `lb::LoadBalancer<Strategy>`, effectue la migration.
  Les cellules et les valeurs de chaque champ qui lui est fourni voyagent dans le même message point à point, acheminé selon les rangs de destination vers n'importe quel rang.
  Les destinations ne sont pas limitées au voisinage MPI, car les partitionneurs de graphe et les courbes de remplissage envoient des cellules n'importe où.

Ajouter une stratégie revient à ajouter un en-tête contenant une classe qui implémente `partition()` et `name()`.
Une stratégie qui peut ne pas réussir à céder la charge qu'elle a calculée peut aussi exposer `double last_unmet_flux() const` : le pilote en recopie la valeur dans les statistiques.

Sans direction périodique ni PETSc, un rang ne détient, du maillage de chaque voisin MPI, que les cellules proches de son propre sous-domaine (`Mesh_base::neighbour_meshes_extent()` renvoie `NeighbourMeshExtent::halo`).
Une stratégie qui partitionne avec ces maillages réduits déclare `static constexpr bool supports_neighbour_halos = true;`, comme le font `SFC`, `RCB` et `Void`.
Pour toute autre stratégie, `Metis`, `Scotch` et `Diffusion` compris, le pilote appelle `mesh.ensure_full_neighbour_meshes()` avant `partition()`, qui reçoit ainsi les maillages complets des voisins, puis les ramène à leur partie réduite avec `mesh.release_full_neighbour_meshes()` lorsqu'aucune cellule n'a bougé : une stratégie n'a donc rien à changer pour lire les maillages de ses voisins.
La {doc}`référence sur les sous-domaines MPI <mpi_subdomains>` décrit les maillages réduits et les maillages complets.
`build_cell_graph` et `Diffusion::partition` récupèrent eux-mêmes les maillages complets lorsqu'ils sont appelés sans le pilote.

### Migration

Un appel au pilote exécute les étapes suivantes sur chaque rang :

1. La stratégie calcule le rang de destination de chaque cellule locale.
2. Les cellules locales sont réparties entre les cellules qui restent et une liste de cellules (cell list) par rang de destination.
3. Un `all_to_all` envoie à chaque rang le nombre de cellules qu'il va recevoir et le nombre total de cellules que ce rang envoie.
   Ce second nombre indique à chaque rang si une cellule bouge quelque part.
   Si aucune ne bouge, l'appel se termine et le maillage et les champs restent inchangés.
4. Chaque rang envoie un message par destination avec les cellules et les valeurs de chaque champ, et reçoit un message de chaque rang qui a annoncé des cellules.
5. Un nouveau maillage est construit à partir des cellules conservées et reçues.
   Son constructeur découvre le nouveau voisinage MPI, puis reçoit les cellules des voisins proches du nouveau sous-domaine et enregistre le plan des échanges de cellules fantômes.
6. Chaque champ est reconstruit sur le nouveau maillage : les valeurs conservées sont copiées, les valeurs reçues sont insérées, et les tableaux de données sont échangés dans les objets champ de l'appelant.
   L'objet maillage de l'appelant contient alors le nouveau maillage, de sorte que chaque champ y fait toujours référence.

### Partitions de forme quelconque

Les courbes de remplissage, la bissection de coordonnées, la diffusion et les partitionneurs de graphe produisent des sous-domaines qui ne sont pas des bandes : ils peuvent ne se toucher que par un coin, ou avoir des frontières en escalier.
La couche MPI de {{ project }} prend en charge de tels sous-domaines depuis l'ajout du module d'équilibrage de charge dans [#443](https://github.com/hpc-maths/samurai/pull/443).
La détection du voisinage déduit sa portée de l'empreinte des cellules fantômes du maillage (`Mesh_base::ghost_physical_reach()`), si bien que deux rangs échangent des cellules fantômes dès que les cellules fantômes de l'un atteignent les cellules de l'autre, y compris lorsque leurs sous-domaines ne se touchent que par un coin.
`tests/mpi/test_lb_ghosts.cpp` vérifie les valeurs des cellules fantômes après un rééquilibrage sur de telles décompositions.
Lorsque vous ajoutez une stratégie, comparez ses résultats à ceux d'une exécution séquentielle avec `python/compare.py`.

(reference-load-balancing-behavior)=

## Comportement du pilote

Cette section décrit ce que fait le pilote à l'exécution.

### Rééquilibrage explicite

```c++
#include <samurai/load_balancing/load_balancer.hpp>
#include <samurai/load_balancing/strategies/sfc.hpp>
#include <samurai/load_balancing/weight.hpp>

namespace lb = samurai::load_balancing;

lb::LoadBalanceConfig config{.imbalance_threshold = 0.05};
auto balancer = lb::make_load_balancer<lb::SFC<lb::Hilbert>>(config);

// inside the time loop
auto weight = lb::weight::uniform();
if (balancer.required(u.mesh(), weight))
{
    balancer.load_balance(weight, u, v, w); // every field that lives on the mesh
}
```

`lb::make_load_balancer<Strategy>(config, strategy)` construit un `LoadBalancer<Strategy>` ; les deux arguments valent par défaut un objet initialisé par valeur.

| Membre | Comportement |
| --- | --- |
| `required(mesh, weight)` | Renvoie `true` lorsque le déséquilibre global dépasse `LoadBalanceConfig::imbalance_threshold`. Renvoie `false` avec un seul processus. Collectif : deux `all_reduce`. |
| `load_balance(weight, field, fields...)` | Partitionne avec la stratégie, migre les cellules et les champs fournis, et installe le nouveau maillage dans l'objet maillage de l'appelant. Ne calcule aucune métrique. |
| `load_balance_with_stats(weight, field, fields...)` | Même travail, plus les mesures renvoyées dans un {ref}`LoadBalanceStats <reference-load-balancing-metrics>`. Ajoute deux évaluations de `imbalance()` et deux parcours `local_load()`. |
| `concentrate_on(rank, field, fields...)` | Déplace toutes les cellules et les champs fournis vers `rank`, pour partir d'une répartition la plus déséquilibrée possible. Destiné aux tests et aux benchmarks. |
| `config()`, `strategy()` | Donnent accès à la configuration et à l'objet stratégie. |

### Règles pour l'appelant

- `required()`, `load_balance()`, `load_balance_with_stats()` et `concentrate_on()` sont collectifs : tous les rangs doivent les appeler.
  `required()` renvoie la même valeur sur tous les rangs, car elle est calculée à partir de quantités réduites globalement.
- Chaque champ défini sur le maillage doit être passé à `load_balance()`.
  Un champ omis n'est pas redimensionné et contient des valeurs dénuées de sens sur le nouveau maillage.
  Tous les champs passés doivent partager le même maillage (vérifié par une assertion en Debug).
- Les valeurs en mémoire se déplacent avec leurs cellules : après l'appel, les champs contiennent la même solution sur la nouvelle répartition.
  Ne les remplissez pas de nouveau à partir d'une condition initiale dans un calcul de production.
  `tests/mpi/test_lb_flux.cpp` le fait uniquement parce qu'il a besoin d'entrées identiques pour toutes les décompositions.
- Avec un seul processus, `load_balance()` et `concentrate_on()` ne font rien.

Avec `--timers`, le pilote affiche les chronomètres `load_balancing`, `partition`, `migration` et `load_balancing:rebuild`.
Les partitionneurs de graphe ajoutent `lb:metis:build_graph`, `lb:metis:partition`, `lb:scotch:build_graph` et `lb:scotch:partition`.

### Rééquilibrage depuis l'adaptation multirésolution

L'adaptation construite par `samurai::make_MRAdapt` (en-tête `<samurai/mr/adapt.hpp>`) possède un `LoadBalancer<SFC<Hilbert>>` avec la configuration par défaut.
L'équilibrage de charge est désactivé par défaut : l'option de ligne de commande `--load-balancing-at` vaut 0.
Avec `--load-balancing-at N`, un appel de l'adaptation sur `N` se termine par un `load_balance()` avec un poids uniforme, à commencer par le premier.
Les champs migrés sont ceux fournis à `make_MRAdapt` et ceux passés à l'appel.
Lorsque le maillage vérifie `min_level == max_level`, l'adaptation se termine immédiatement et ne rééquilibre pas.

```bash
# rebalance at adaptation calls 1, 11, 21, ...
mpiexec -n 4 ./my_mpi_demo --load-balancing-at 10
```

```c++
#include <samurai/mr/adapt.hpp>

auto MRadaptation = samurai::make_MRAdapt(u);
auto mra_config   = samurai::mra_config().epsilon(2e-4);

// inside the time loop
MRadaptation(mra_config);    // adaptation, then load balancing when --load-balancing-at > 0
samurai::update_ghost_mr(u); // refresh the ghosts before the scheme
```

### Combiner un équilibreur explicite avec l'adaptation

Un `LoadBalancer` explicite est nécessaire pour utiliser une autre stratégie ou une autre politique de poids, pour recueillir des `LoadBalanceStats`, ou pour rééquilibrer selon un déclencheur ou une période différents de ceux de l'adaptation.
`demos/mpi/load_balancing.cpp` rééquilibre avant l'adaptation, afin que la stratégie choisie agisse sur le maillage courant.
`MRadaptation` rééquilibre ensuite de nouveau avec la courbe de Hilbert, uniquement si `--load-balancing-at` est renseignée.

```c++
namespace lb = samurai::load_balancing;

auto balancer = lb::make_load_balancer<lb::Diffusion>();
auto weight   = lb::weight::per_level(
    [&](std::size_t l)
    {
        const auto min_level = static_cast<double>(mesh.min_level());
        return std::pow(2.0, static_cast<double>(l) - min_level);
    });

// inside the time loop
if (time_to_rebalance)
{
    auto stats = balancer.load_balance_with_stats(weight, u);
    // log or save stats
}
MRadaptation(mra_config);
samurai::update_ghost_mr(u);
// scheme
```

(reference-load-balancing-options)=

## Options

Cette section liste toutes les options du module et leurs valeurs par défaut.

### Option de ligne de commande

Déclarée dans `<samurai/arguments.hpp>` et lue par `samurai::initialize`.

| Option | Défaut | Signification |
| --- | --- | --- |
| `--load-balancing-at N` | 0 (désactivé) | Nombre d'appels de l'adaptation multirésolution entre deux rééquilibrages. |

### Configuration du pilote

`lb::LoadBalanceConfig`, dans `config.hpp`.

| Membre | Type | Défaut | Signification |
| --- | --- | --- | --- |
| `imbalance_threshold` | `double` | 0.05 | `required()` renvoie `true` lorsque le déséquilibre global dépasse cette valeur. |
| `verbose` | `bool` | `false` | Prévu pour tracer les décisions du pilote sur `std::clog`. Aucun code du module ne le lit : le renseigner n'a aucun effet. |

### Options des courbes de remplissage

`lb::SFC<Curve>` reçoit ses options par son constructeur `SFC(Curve curve, bool by_interval = false)` ou par `with_interval_atoms(bool v = true)`, qui renvoie la stratégie.

| Option | Défaut | Signification |
| --- | --- | --- |
| `by_interval` | `false` | `false` : un atome de partition par cellule. `true` : un atome par intervalle en x, pondéré par l'intervalle entier et jamais réparti sur plusieurs rangs. |

### Options de la diffusion

`lb::DiffusionOptions`, dans `strategies/diffusion.hpp`, passé sous la forme `lb::Diffusion{options}`.

| Membre | Type | Défaut | Signification |
| --- | --- | --- | --- |
| `flux_threshold` | `double` | 0.01 | Les flux inférieurs à `flux_threshold` fois la charge moyenne globale sont mis à 0, pour éviter de faire migrer quelques cellules dans un sens puis dans l'autre. |
| `diffusion_iterations` | `int` | 50 | Nombre maximal d'itérations du solveur de flux. |
| `min_retained_load_fraction` | `double` | 0.1 | Fraction de sa charge pondérée qu'un processus conserve toujours : la charge qu'il cède en un appel est plafonnée à `(1 - min_retained_load_fraction)` fois sa charge, si bien qu'aucun sous-domaine ne devient vide. |

```c++
#include <samurai/load_balancing/load_balancer.hpp>
#include <samurai/load_balancing/strategies/diffusion.hpp>

namespace lb = samurai::load_balancing;

lb::DiffusionOptions options{.flux_threshold = 0.001, .diffusion_iterations = 100};
auto balancer = lb::make_load_balancer(lb::LoadBalanceConfig{}, lb::Diffusion{options});
```

### Options de ParMETIS

`lb::MetisOptions`, dans `strategies/metis.hpp`, passé sous la forme `lb::Metis{options}`.

| Membre | Type | Défaut | Signification |
| --- | --- | --- | --- |
| `adaptive` | `bool` | `false` | `false` : partitionnement géométrique en k parties. `true` : repartitionnement adaptatif à partir de la partition courante. Voir {ref}`reference-load-balancing-parmetis`. |
| `imbalance_tolerance` | `double` | 1.05 | `ubvec` de ParMETIS : le plus grand rapport autorisé entre le poids d'une partie et la moyenne. 1.05 autorise 5 % de déséquilibre. |

### Options de PT-Scotch

`lb::ScotchOptions`, dans `strategies/scotch.hpp`, passé sous la forme `lb::Scotch{options}`.

| Membre | Type | Défaut | Signification |
| --- | --- | --- | --- |
| `imbalance_tolerance` | `double` | 0.05 | Paramètre d'équilibre de la stratégie `SCOTCH_STRATBALANCE` : 0.05 autorise 5 % de déséquilibre. |

Les deux partitionneurs de graphe expriment différemment la même tolérance de 5 % : ParMETIS sous forme de rapport (1.05), PT-Scotch sous forme de fraction (0.05).

### Options de compilation

| Option CMake | Défaut | Effet |
| --- | --- | --- |
| `WITH_MPI` | `OFF` | Compile le pilote, les stratégies et les démos MPI. Requise par toutes les options ci-dessous. |
| `SAMURAI_WITH_PARMETIS` | `OFF` | Active la stratégie `Metis`. Inclure `strategies/metis.hpp` sans elle provoque une erreur de compilation. |
| `SAMURAI_WITH_PTSCOTCH` | `OFF` | Active la stratégie `Scotch`. Inclure `strategies/scotch.hpp` sans elle provoque une erreur de compilation. |
| `BUILD_BENCHMARKS` | `OFF` | Compile les benchmarks, dont `bench_load_balancing` lorsque `WITH_MPI=ON`. |

Avec conda, ParMETIS et PT-Scotch s'installent avec `conda install parmetis ptscotch`.

```bash
cmake -S . -B build \
    -DWITH_MPI=ON \
    -DSAMURAI_WITH_PARMETIS=ON \
    -DSAMURAI_WITH_PTSCOTCH=ON \
    -DBUILD_TESTS=ON
```

(reference-load-balancing-weights)=

## Politiques de poids

Cette section décrit les politiques de poids, dans `weight.hpp` (espace de noms `lb::weight`).

Une politique de poids est n'importe quel appelable `double(const cell_t&)` qui renvoie le coût positif ou nul d'une cellule.
Les stratégies équilibrent la charge pondérée, et non le nombre de cellules.
Une politique n'est évaluée que sur les cellules locales et ne communique jamais.

| Politique | Coût d'une cellule | Usage typique |
| --- | --- | --- |
| `weight::uniform()` | 1 | Schémas de même coût par cellule : équilibrer les cellules équilibre le travail. |
| `weight::per_level(f)` | `f(cell.level)` | Coût dicté par le niveau, par exemple avec un pas de temps local, où une cellule de niveau `l` est mise à jour `2^(l - min_level)` fois plus souvent qu'une cellule de niveau `min_level`. |
| `weight::from_field(w)` | `w[cell]` | Coût connu de l'application, par exemple un nombre de particules par cellule. |

`from_field(w)` capture `w` par référence : `w` doit survivre à toute utilisation de la politique.
Passez `w` à `load_balance()` avec les autres champs pour que ses valeurs suivent leurs cellules.

`per_level` et `from_field` vérifient par une assertion en Debug que le poids est positif ou nul.
Gardez une croissance modérée pour une loi `per_level` : une loi comme `1 << (l * l)` déborde dès le niveau 8 et laisse les cellules les plus fines décider de tout l'équilibre.

(reference-load-balancing-metrics)=

## Métriques

Cette section décrit les mesures de qualité, dans `metrics.hpp`.

`load_balance_with_stats()` renvoie un `lb::LoadBalanceStats` :

| Membre | Type | Signification |
| --- | --- | --- |
| `cells_before`, `cells_after` | `std::size_t` | Nombre local de cellules avant et après. |
| `cells_migrated_out`, `cells_migrated_in` | `std::size_t` | Nombre local de cellules envoyées aux autres rangs et reçues d'eux. |
| `load_before`, `load_after` | `double` | Charge pondérée locale avant et après. |
| `imbalance_before`, `imbalance_after` | `double` | Déséquilibre global avant et après, identique sur tous les rangs. |
| `unmet_flux` | `double` | Charge que la stratégie voulait céder sans y parvenir. Renseigné par `Diffusion` ; 0 pour les autres stratégies. |
| `strategy_name` | `std::string` | Valeur de `name()` de la stratégie. |

Le déséquilibre global vaut

$$
\frac{\max_p L_p}{\frac{1}{P}\sum_p L_p} - 1,
$$

où {math}`L_p` est la charge pondérée du rang {math}`p` et {math}`P` le nombre de rangs.
Il vaut 0 pour un équilibre parfait et {math}`P - 1` lorsqu'un seul rang porte toute la charge.

Les mêmes calculs sont disponibles sous forme de fonctions libres :

| Fonction | Résultat | Communication |
| --- | --- | --- |
| `local_load(mesh, weight)` | Somme de `weight(cell)` sur les cellules locales. | Aucune. Disponible aussi sans MPI. |
| `imbalance(mesh, weight)` | Déséquilibre global. | Deux `all_reduce` sur le communicateur global. |
| `require_balance(mesh, weight, threshold)` | `imbalance(mesh, weight) > threshold`, identique sur tous les rangs. | Comme `imbalance()`. |

(reference-load-balancing-strategies)=

## Stratégies

Cette section décrit le comportement de chaque stratégie.

| Stratégie | En-tête dans `strategies/` | `name()` | Prérequis |
| --- | --- | --- | --- |
| `lb::Void` | `void.hpp` | `void` | MPI |
| `lb::SFC<lb::Morton>`, `lb::SFC<lb::Hilbert>` | `sfc.hpp` | `sfc-morton-cell`, `sfc-hilbert-cell` | MPI |
| `lb::RCB` | `rcb.hpp` | `rcb` | MPI |
| `lb::Diffusion` | `diffusion.hpp` | `diffusion` | MPI |
| `lb::Metis` | `metis.hpp` | `metis`, `metis-adaptive` | MPI, ParMETIS |
| `lb::Scotch` | `scotch.hpp` | `scotch` | MPI, PT-Scotch |

Avec des atomes intervalles, les noms SFC se terminent par `-interval` au lieu de `-cell`.
Les {ref}`options de compilation <reference-load-balancing-options>` activent MPI, ParMETIS et PT-Scotch.

### Void

`Void` laisse chaque cellule sur son rang.
C'est la référence de base : avec elle, le pilote mesure son coût fixe (un `all_to_all`, puis rien ne bouge), et elle fournit l'exécution de référence des tests de comparaison.

### Courbes de remplissage

`SFC<Curve>` ordonne les atomes (les cellules, ou les intervalles en x avec des atomes intervalles) le long d'une courbe de remplissage et découpe la courbe en {math}`P` segments de même charge pondérée :

1. La clé de chaque atome est calculée à partir de sa position au `max_level` configuré du maillage, après une translation qui rend toutes les coordonnées positives ou nulles.
   La translation et l'étendue proviennent du domaine du maillage, ou de deux `all_reduce` lorsque le maillage n'a pas de domaine.
2. Les atomes locaux sont triés par clé.
3. Les {math}`P - 1` clés de coupe sont trouvées par une recherche dichotomique sur l'espace des clés.
   Chaque étape de bissection somme un poids préfixe local sur l'ensemble des rangs avec un `all_reduce` de {math}`P - 1` valeurs double, en 64 étapes au plus.
   Avec des atomes intervalles et au plus 4 000 000 d'atomes au total, un `all_gatherv` de toutes les clés et de tous les poids remplace la recherche et donne les mêmes coupes.
4. Un atome va au rang dont le segment contient sa clé.

La {ref}`plate-hilbert-cut` suit ces étapes sur un petit maillage gradué, avec un poids uniforme et 4 processus.

```{plate} Une courbe de Hilbert découpée en quatre rangs
:figure: hilbert_cut
:label: plate-hilbert-cut

**Fig. 1.** Un maillage gradué de 79 cellules, des niveaux 2 à 4, et la courbe de Hilbert en rouge, qui visite les cellules dans l'ordre de leurs clés, du point jusqu'à la pointe de la flèche.
Les clés sont calculées au `max_level` : la clé d'une cellule est celle de sa cellule inférieure gauche de niveau 4, sur la courbe qui parcourt les 16 x 16 cellules de niveau 4.
Dans chaque cellule de niveau 2, le carré en tirets est cette cellule de coin, et le nombre qui l'accompagne est la clé.

**Fig. 2.** La partition calculée par `SFC<Hilbert>`.
Le rang 0 est hachuré, le rang 1 pointillé, le rang 2 hachuré dans l'autre sens et le rang 3 quadrillé ; des traits épais séparent les rangs.

**Fig. 3.** Les cellules dans l'ordre de la courbe, une case par cellule, avec le remplissage de leur rang.
La charge totale vaut 79, donc chaque segment vise 79 / 4 = 19,75.
La clé de coupe *r* est la plus petite clé telle que les cellules de clé inférieure portent une charge d'au moins *r* × 19,75.
Sous chaque coupe figurent la charge des cellules qui la précèdent et le seuil qu'elle atteint.
Les rangs contiennent 20, 20, 20 et 19 cellules.

*Une exécution de `SFC<Hilbert>` sur 4 processus donne les mêmes clés et les mêmes rangs sur ce maillage.*
```

Aucune cellule n'est rassemblée en mode cellule.
La communication se limite à un `all_reduce` pour le poids total, un pour la plus grande clé, et la recherche des coupes.

Les coupes ne dépendent que du poids cumulé global, et non du rang qui détient un atome : le résultat est donc le même quelle que soit la décomposition initiale.
L'équilibre est atteint en un appel, au poids de l'atome le plus lourd près.
Les clés sont uniques, donc un second appel produit la même partition et ne migre rien.
Les atomes intervalles sont 10 à 20 fois moins nombreux que les cellules sur la démo d'advection (environ 11 en 2D, 19 en 3D, d'après les commentaires du code source) ; un intervalle n'est jamais coupé, ce qui limite l'équilibre dès que l'intervalle le plus lourd approche la charge moyenne par rang.

Deux courbes sont fournies dans `load_balancing/sfc/` :

| Courbe | Calcul de la clé | Localité |
| --- | --- | --- |
| `Morton` (ordre Z) | Entrelacement de bits | Bonne : la courbe saute aux frontières des blocs de taille puissance de deux. |
| `Hilbert` (algorithme de Skilling) | Une passe sur les plans de bits, puis un entrelacement de bits | Meilleure : sur une grille uniforme, des clés consécutives correspondent à des cellules adjacentes par une face, si bien que les sous-domaines sont plus compacts et ont moins de cellules fantômes. |

En 2D, `Hilbert` pose une courbe de Hilbert généralisée (l'algorithme « gilbert » de Jakub Červený) sur la boîte englobante exacte du domaine, afin qu'un segment contigu reste connexe sur un domaine non carré.
En 3D, elle utilise la courbe cubique, dont les segments peuvent se scinder en plusieurs morceaux sur un domaine mince et non cubique.
`Morton` ignore la boîte englobante.

Utilisez `Hilbert` par défaut, et `Morton` lorsque le calcul des clés apparaît dans un profil.

Les clés sont des entiers de 64 bits, ce qui borne les coordonnées au `max_level` configuré : 32 bits par direction en 2D et 21 bits en 3D.
Sur un domaine large d'une cellule au niveau 0, `max_level` peut donc atteindre 21 en 3D.
Une coordonnée hors de cet intervalle déclenche une assertion en Debug.

Références : J. Skilling, *Programming the Hilbert curve*, AIP Conference Proceedings 707, 381 (2004).

### Bissection récursive de coordonnées

`RCB` coupe les cellules en deux par un plan perpendiculaire à un axe, puis coupe chaque moitié de la même façon, jusqu'à obtenir une partie par rang :

1. Chaque cellule est un point, son coin inférieur au `max_level` configuré, qui porte le poids de la cellule.
   Un plan ne divise donc jamais une cellule : une cellule grossière qui le traverse reste en dessous.
2. Le plan est perpendiculaire au plus long côté de la boîte englobante des points à couper.
3. Pour {math}`P` rangs, le plan laisse en dessous de lui un poids aussi proche que possible de {math}`\lfloor P/2 \rfloor / P` du total.
   Les cellules du dessous vont aux {math}`\lfloor P/2 \rfloor` premiers rangs et les autres aux rangs restants : {math}`P` n'a pas besoin d'être une puissance de deux.

Chaque sous-domaine est l'ensemble des cellules dont le coin inférieur se trouve dans une boîte.
La boîte englobante est celle des cellules, pas celle du domaine : un trou ou un coin manquant ne demande aucun traitement particulier.

L'équilibre est limité par le poids d'un plan de cellules, car toutes les cellules d'un même plan vont du même côté.
Chaque coupe manque son objectif d'au plus la moitié de ce poids : le déséquilibre augmente donc quand le nombre de cellules par rang diminue, surtout en 3D.
`SFC`, qui peut couper entre deux cellules quelconques, équilibre mieux.

Le résultat ne dépend ni de la décomposition initiale ni de la partition précédente : un second appel ne fait migrer aucune cellule, aux arrondis près lorsque les sommes des poids ne sont pas exactes.

Toutes les coupes d'une même profondeur de la récursion partagent leurs communications collectives.
Chacune des {math}`\lceil \log_2 P \rceil` profondeurs demande un `all_reduce` pour les boîtes englobantes, puis un `all_reduce` d'au plus {math}`P/2` doubles par étape d'une bissection sur la position des plans.
Le nombre d'étapes est au plus le logarithme en base 2 du plus long côté, en cellules du `max_level`, arrondi à l'entier supérieur.
En plus de ses propres cellules, un rang stocke {math}`O(P)` nombres, quels que soient les niveaux du maillage.

Référence : M. J. Berger et S. H. Bokhari, *A partitioning strategy for nonuniform problems on multiprocessors*, IEEE Transactions on Computers C-36 (1987) 570-580.

### Diffusion

`Diffusion` rééquilibre de façon incrémentale, en ne communiquant qu'avec les voisins MPI, et ne nécessite aucune bibliothèque externe.
Un appel enchaîne trois phases.

1. **Flux.**
   Les rangs et leurs voisinages MPI forment un graphe, sur lequel on résout une équation de la chaleur discrète.
   À chaque itération, chaque rang échange sa charge courante avec ses seuls voisins et ajoute au flux de chaque arête le terme de Cybenko généralisé

   $$
   t_j = \frac{L_j - L_i}{\max(d_i, d_j) + 1},
   $$

   où {math}`L` est la charge et {math}`d` le nombre de voisins d'un rang.
   Le facteur {math}`1/(\max(d_i, d_j) + 1)` garantit la stabilité de l'itération.
   Le solveur s'arrête lorsque tous les termes sur tous les rangs sont inférieurs à {math}`10^{-3}` fois la charge moyenne globale, ou après `diffusion_iterations` itérations.
   Les flux inférieurs à `flux_threshold` fois la charge moyenne globale sont ensuite écartés.
   La charge totale cédée par un rang est plafonnée par `min_retained_load_fraction`.
2. **Couches d'interface.**
   Un flux négatif vers un voisin représente une charge à lui céder.
   Le rang cède d'abord les cellules adjacentes par une face aux cellules du voisin, puis les cellules adjacentes par une face à ce qu'il vient de céder, et ainsi de suite : un front en largeur qui ne traverse que des cellules que le rang possède encore.
   La région cédée reste accolée au voisin, et la région conservée reste connexe.
   L'adjacence est calculée au `min_level` par algèbre d'ensembles et ramenée à chaque niveau avec `.on(level)`, ce qui fonctionne en toute dimension et à travers les sauts de niveau.
   Une cellule grossière au `min_level` est cédée avec toutes les cellules plus fines qu'elle contient, et seulement si elle tient dans le flux restant : un appel ne fait donc jamais dépasser l'équilibre au receveur.
   Les plus gros donneurs sont servis en premier.
3. **Réparation de la connexité.**
   Céder des cellules à plusieurs voisins peut malgré tout scinder la région conservée en poches, surtout en 3D.
   Un remplissage par diffusion au `min_level` étiquette la région conservée, et chaque poche, hormis la plus grande, va au voisin qui la borde le plus.

Le diagramme montre les deux premières phases d'un appel sur deux rangs, avec un poids uniforme.

```{diagram}
:figure: diffusion_layers

L'état initial est volontairement déséquilibré, 75 cellules contre 4, pour qu'un seul appel montre deux couches et la règle qui arrête l'épluchage.
Chaque rang a un voisin, donc le flux vaut la moitié de l'écart de charge : (75 - 4) / 2 = 35,5 cellules du rang 0 vers le rang 1.
Les traits noirs délimitent les cellules de niveau 2, le `min_level` du maillage.
Le rang 0 cède des cellules entières de niveau 2, chacune avec les cellules plus fines qu'elle contient, du bas de chaque couche vers le haut : 4, 10, 7 et 1 cellules dans la couche 1, puis 10 dans la couche 2, comme l'indiquent les nombres dans les cellules.
La cellule de niveau 2 suivante, en tirets rouges, contient 7 cellules, plus que les 3,5 restantes, et arrête l'épluchage : 3,5 est signalé comme flux non satisfait.
```

Propriétés :

- L'équilibre est atteint en plusieurs appels : un appel cède au plus l'épaisseur du sous-domaine en direction d'un voisin, et une cellule grossière plus grande que le flux restant arrête l'épluchage.
  Près de l'équilibre, sur une longue chaîne de rangs, le flux par arête peut descendre sous une cellule grossière, et la partition s'arrête avant l'équilibre parfait.
- Les frontières des sous-domaines sont en escalier, en toute dimension.
- Lorsque l'interface s'épuise avant que le flux soit satisfait, le déficit est signalé dans `LoadBalanceStats::unmet_flux`.
- Un rang sans voisin MPI participe quand même aux opérations collectives et ne cède rien.
  À partir d'un état où certains rangs ne détiennent aucune cellule, par exemple après `concentrate_on()`, les rangs qui détiennent les cellules n'ont aucun voisin MPI, si bien que `Diffusion` ne déplace aucune cellule.
  Utilisez une stratégie globale pour sortir d'un tel état.

Communication : point à point avec les voisins (maillages voisins, degrés, charges), un `all_reduce` booléen par itération de flux et un `all_reduce` scalaire pour la charge moyenne.
Les charges ne sont jamais rassemblées.

Référence : G. Cybenko, *Dynamic load balancing for distributed memory multiprocessors*, J. Parallel Distrib. Comput. 7 (1989) 279-301.

### Partitionneurs de graphe

`Metis` (ParMETIS) et `Scotch` (PT-Scotch) partitionnent le graphe des cellules et minimisent la coupe d'arêtes, qui approche le nombre de valeurs de cellules fantômes échangées entre rangs.
Ne les appelez pas tant qu'un rang ne détient aucune cellule.
Avec ParMETIS 4.0.3, un tel rang affiche `PARMETIS ERROR adjncy is NULL` et l'exécution se bloque.

```c++
#include <samurai/load_balancing/load_balancer.hpp>
#include <samurai/load_balancing/strategies/metis.hpp>
#include <samurai/load_balancing/strategies/scotch.hpp>

namespace lb = samurai::load_balancing;

auto metis_balancer  = lb::make_load_balancer<lb::Metis>();
auto scotch_balancer = lb::make_load_balancer<lb::Scotch>();

lb::MetisOptions options{.adaptive = true};
auto adaptive_metis_balancer = lb::make_load_balancer(lb::LoadBalanceConfig{}, lb::Metis{options});
```

#### Graphe des cellules

`build_cell_graph()`, dans `graph.hpp`, construit le graphe distribué utilisé par les deux stratégies :

- chaque cellule locale est un sommet.
  Son poids est le poids de la cellule multiplié par 100 et divisé par le poids moyen des cellules du rang, arrondi, et au moins égal à 1 ;
- chaque interface entre deux cellules adjacentes par une face est une arête de poids 1, y compris les interfaces à travers un saut de niveau, à travers les frontières MPI et à travers les frontières périodiques.
  Une cellule grossière face à plusieurs cellules fines a une arête par cellule fine ;
- chaque sommet porte les coordonnées du centre de la cellule, pour le mode géométrique de ParMETIS.

```{diagram}
:figure: cell_graph_edges

Le graphe des cellules d'un maillage gradué de 28 cellules de niveaux 2 et 3, découpé en deux rangs par la courbe de Hilbert : un sommet au centre de chaque cellule, une arête entre deux cellules qui partagent une face.
En *a*, une cellule de niveau 2 a une arête vers chacune des deux cellules de niveau 3 le long de sa face inférieure, dont l'une franchit la frontière entre les rangs.
En *b*, une cellule de niveau 2 et une cellule de niveau 3 ne se touchent que par un coin et ne partagent aucune arête.
Sur les 48 arêtes, 8 traversent un saut de niveau et 10 relient les deux rangs.
```

Les cellules des voisins MPI sont numérotées après un échange de leurs maillages, et les arêtes à travers les frontières MPI sont rendues symétriques par un échange point à point, comme l'exigent PT-Scotch et ParMETIS.
Les plages de numéros de sommets sont partagées par un `all_gather`.

(reference-load-balancing-parmetis)=

#### ParMETIS

ParMETIS ne reçoit que les poids des sommets (`wgtflag = 2`).

- Le **partitionnement géométrique en k parties** (`MetisOptions::adaptive = false`, le défaut) appelle `ParMETIS_V3_PartGeomKway` avec les centres des cellules.
  En cas d'échec, par exemple sur des coordonnées dégénérées, `ParMETIS_V3_PartKway` est appelée à la place.
- Le **repartitionnement adaptatif** (`MetisOptions::adaptive = true`) appelle `ParMETIS_V3_AdaptiveRepart` avec la partition courante comme point de départ, `itr = 1000` et une taille de redistribution de 1000 par sommet.
  `itr` est le rapport entre le temps de communication et le temps de redistribution des données : une valeur élevée favorise une faible coupe d'arêtes, une valeur faible favorise une faible redistribution des données, et le [manuel de ParMETIS 4.x](https://github.com/KarypisLab/ParMETIS/blob/main/manual/manual.pdf) (section 5.2) recommande 1000 lorsque ce rapport est inconnu.

Un code de retour de ParMETIS différent de `METIS_OK` est levé sous forme de `std::runtime_error` sur le rang qui le reçoit.

#### PT-Scotch

`Scotch` construit le graphe distribué avec `SCOTCH_dgraphBuild`, avec des poids de sommets et d'arêtes, et appelle `SCOTCH_dgraphPart` avec autant de parties que de rangs et une stratégie `SCOTCH_STRATBALANCE` dont le paramètre d'équilibre est `ScotchOptions::imbalance_tolerance`.
Une erreur de PT-Scotch est levée sous forme de `std::runtime_error`.

(reference-load-balancing-choosing)=

## Choisir une stratégie

Cette section compare les stratégies.
Les recommandations découlent de la conception de chaque stratégie ; les chiffres proviennent du benchmark et de la démo décrits dans {ref}`reference-load-balancing-tools`.

| Situation | Stratégie | Raison |
| --- | --- | --- |
| Par défaut, sans bibliothèque externe | `SFC<Hilbert>` | Équilibre en un appel avec quelques `all_reduce` ; sous-domaines compacts. |
| Moins de faces entre sous-domaines, sans bibliothèque externe | `RCB` | Équilibre en un appel ; sous-domaines en forme de boîtes, au prix d'un équilibre moins fin que celui de `SFC`. |
| Volume de cellules fantômes minimal | `Metis`, avec `adaptive = true` dans un calcul adaptatif | Minimise la coupe d'arêtes ; le mode adaptatif part de la partition courante pour limiter la migration. Construit le graphe des cellules et nécessite ParMETIS. |
| Rééquilibrage incrémental, communication avec les seuls voisins | `Diffusion` | Ne déplace des cellules que vers les voisins MPI ; équilibre en plusieurs appels. |
| Clés les moins coûteuses, localité secondaire | `SFC<Morton>` | Même algorithme que Hilbert, clés plus simples, sous-domaines moins compacts. |
| Référence, sans équilibrage | `Void` | Ne déplace rien. |

`Scotch` partitionne de zéro à chaque appel, sans partir de la partition courante.
Utilisez-la pour une partition ponctuelle plutôt que pour rééquilibrer à chaque adaptation.

### Coût du partitionnement

`bench_load_balancing` a mesuré le coût suivant pour un appel à `partition()` sur 4 processus, sur un maillage périodique uniforme :

| Stratégie | `partition()` par appel |
| --- | --- |
| `SFC<Morton>`, `SFC<Hilbert>` | environ 1 ms |
| `Diffusion` | un peu plus de 1 ms |
| `Metis` | environ 10 ms (construction du graphe et ParMETIS) |
| `Scotch` | 100 à 200 ms |

La migration et la reconstruction du maillage qui suivent ne dépendent pas de la stratégie qui a produit les destinations.

```{admonition} TODO : conditions des chiffres de partitionnement
:class: warning

Ces chiffres ont été ajoutés avec le module dans [#443](https://github.com/hpc-maths/samurai/pull/443), qui ne précise pas comment ils ont été obtenus.
Le benchmark utilise un maillage 128 x 128 en 2D (niveau 7) et un maillage 16 x 16 x 16 en 3D (niveau 4), 10 itérations chacun.
Mainteneurs : indiquez de quel maillage proviennent les chiffres, le matériel (CPU, nombre de cœurs, réseau d'interconnexion), le compilateur et sa version, la bibliothèque MPI, les versions de ParMETIS et de PT-Scotch, et le commit ou la version de {{ project }} utilisés.
```

### Équilibre et migration sur la démo

La comparaison de l'équilibre et des cellules migrées dans cette section (`SFC<Hilbert>` et `Scotch` atteignent un déséquilibre proche de 0, `Metis` a la plus faible coupe d'arêtes, `Diffusion` migre le moins de cellules par appel) a été mesurée sur `demos/mpi/load_balancing.cpp` avec 2 et 4 processus et un poids uniforme.
Avec ses valeurs par défaut, la démo advecte un disque de rayon 0,2 sur un carré unité périodique, niveaux 4 à 10, `epsilon = 2e-4`, temps final 0,1, et rééquilibre au pas de temps 1 puis tous les 10 pas de temps.

```{admonition} TODO : conditions de la comparaison sur la démo
:class: warning

[#443](https://github.com/hpc-maths/samurai/pull/443) ne consigne pas cette comparaison.
Mainteneurs : indiquez la dimension, les options de ligne de commande, le matériel, le compilateur et sa version, et le commit ou la version de {{ project }} utilisés, ou publiez les fichiers CSV écrits par `--lb-stats-file`.
```

(reference-load-balancing-tools)=

## Outils de comparaison des stratégies

Cette section décrit la démo, le benchmark et les tests du module.

### Démo

`demos/mpi/load_balancing.cpp` produit `mpi-load-balancing-2d` et `mpi-load-balancing-3d` ; la dimension est fixée à la compilation par `SAMURAI_LB_DIM`.
La démo advecte un disque (2D) ou une sphère (3D) sur un maillage adaptatif périodique avec la stratégie donnée en ligne de commande, et donne la même solution quelle que soit la stratégie.

```bash
mpiexec -n 4 ./mpi-load-balancing-2d --lb-strategy sfc-hilbert \
    --lb-weight level --lb-stats-file stats.csv
mpiexec -n 4 ./mpi-load-balancing-3d --lb-strategy diffusion
```

| Option | Défaut | Signification |
| --- | --- | --- |
| `--lb-strategy` | `sfc-hilbert` | `void`, `sfc-morton`, `sfc-hilbert`, `rcb`, `diffusion`, et `metis` ou `scotch` si la compilation les inclut. |
| `--lb-weight` | `uniform` | `uniform`, ou `level` pour `2^(l - min_level)`. |
| `--nt-loadbalance` | 10 | Rééquilibre (ou vérifie, avec `--lb-threshold`) au pas de temps 1, puis à chaque multiple de N. |
| `--lb-threshold` | 0 | S'il est supérieur à 0, ne rééquilibre que si `required()` vaut `true` avec ce seuil. |
| `--lb-stats-file` | aucun | Ajoute une ligne CSV par rééquilibrage (rang 0) : pas de temps, temps, stratégie, poids, rangs, déséquilibre avant et après, cellules migrées. |
| `--lb-skew` | désactivé | Déplace toutes les cellules vers le rang 0 avant la boucle en temps. Inutilisable avec `metis` et `scotch` ; `diffusion` ne déplace aucune cellule depuis cet état. |
| `--lb-sfc-interval` | désactivé | Utilise des atomes intervalles avec les stratégies SFC. |
| `--lb-diffusion-iterations`, `--lb-diffusion-flux-threshold`, `--lb-diffusion-min-retained` | valeurs par défaut de `DiffusionOptions` | Règlent les {ref}`options de la diffusion <reference-load-balancing-options>`. |

### Benchmark

`benchmark/benchmark_load_balancing.cpp` produit `bench_load_balancing` (`-DBUILD_BENCHMARKS=ON -DWITH_MPI=ON`).
Pour chaque stratégie, il chronomètre `partition()` seule, en 2D et en 3D sur des maillages périodiques uniformes (128 x 128 et 16 x 16 x 16), 10 itérations chacun.
Pour `SFC`, `RCB` et `Diffusion`, il chronomètre aussi un `load_balance()` complet à partir d'un état où le rang 0 détient toutes les cellules ; `Metis` et `Scotch` sont exclus de ce cas, car elles ne peuvent pas s'exécuter avec des rangs vides.
`Diffusion` ne déplace aucune cellule depuis cet état : son temps de passe complète mesure donc le coût d'une passe qui ne migre rien.

```bash
mpiexec -n 4 ./benchmark/bench_load_balancing
```

### Tests

- Les tests MPI se trouvent dans `tests/mpi` et s'exécutent sur 2, 3 et 4 processus (`ctest -R test_lb`).
  `check_lb_invariants`, dans `tests/mpi/mpi_test_utils.hpp`, vérifie qu'aucune cellule n'est perdue ni dupliquée et que chaque valeur de champ suit sa cellule.
- `tests/test_load_balancing_weight.cpp` teste les politiques de poids sans MPI.
- `tests/test_load_balancing.py` exécute la démo pour chaque stratégie disponible, en 2D et en 3D, sur 2 et 4 processus.
  Il vérifie que le champ final coïncide avec celui de l'exécution séquentielle `void` à une tolérance absolue de {math}`10^{-12}` près (avec `python/compare.py`), et que le déséquilibre après un rééquilibrage descend au moins une fois sous 0,1.
  Il est ignoré lorsque `mpiexec`, `python/compare.py` ou les exécutables de la démo sont absents.
  Donnez à `SAMURAI_MPI_BUILD_DIR` le répertoire de compilation MPI lorsque ce n'est pas `../build` ou `../build-mpi` par rapport à `tests/`.
