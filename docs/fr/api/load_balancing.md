# Équilibrage de charge

Cette page documente le module d'équilibrage de charge de {{ project }}, dans l'espace de noms `samurai::load_balancing`.
Le pilote `samurai::load_balancing::LoadBalancer` demande à une stratégie le rang de destination de chaque cellule locale, puis déplace les cellules et les valeurs des champs fournis vers leur nouveau rang.
La stratégie décide où vont les cellules : une courbe de remplissage (`SFC<Morton>` ou `SFC<Hilbert>`), une bissection récursive de coordonnées (`RCB`), une diffusion entre rangs voisins (`Diffusion`) ou un partitionneur de graphe (`Metis`, `Scotch`).
Une politique de poids donne le coût de chaque cellule, de sorte que les stratégies équilibrent le travail plutôt que le nombre de cellules.
Chaque brique a son propre en-tête dans `include/samurai/load_balancing/` ; chaque section indique les en-têtes concernés.
Pour la conception, le comportement de chaque stratégie et leur comparaison, consultez la {doc}`référence sur l'équilibrage de charge <../reference/load_balancing>`.

Le pilote, les stratégies, `imbalance` et `require_balance` n'existent que si {{ project }} est compilé avec `WITH_MPI=ON`.
`Metis` requiert en outre `SAMURAI_WITH_PARMETIS=ON`, et `Scotch` requiert `SAMURAI_WITH_PTSCOTCH=ON` : inclure leur en-tête sans l'option provoque une erreur de compilation.
Les politiques de poids, `LoadBalanceStats` et `local_load` sont aussi disponibles sans MPI.

## Pilote

`samurai/load_balancing/load_balancer.hpp` déclare le pilote.
`make_load_balancer<Strategy>(config, strategy)` le construit ; les deux arguments sont facultatifs.
`required` indique, de manière identique sur tous les rangs, si le déséquilibre dépasse le seuil fixé par la configuration.
`load_balance` partitionne le maillage et migre les cellules et les champs ; tous les champs doivent être définis sur le même maillage, et après l'appel l'objet maillage de l'appelant contient le nouveau maillage.
`load_balance_with_stats` effectue le même travail et renvoie les mesures décrites dans {ref}`api-load-balancing-metrics`.
Avec un seul processus MPI, ces trois fonctions ne font rien.

```{doxygenclass} samurai::load_balancing::LoadBalancer
:members:
:undoc-members:
```

```{doxygenfunction} samurai::load_balancing::make_load_balancer
```

`samurai/load_balancing/config.hpp` déclare la configuration du pilote.
`LoadBalanceConfig` ne contient que les réglages propres au pilote ; chaque stratégie reçoit ses options dans sa propre structure.
Aucun code du module ne lit `verbose` : le positionner n'a aucun effet.

```{doxygenstruct} samurai::load_balancing::LoadBalanceConfig
:members:
```

## Stratégies

Une stratégie est une classe dotée de deux membres :

- `partition(mesh, weight)` renvoie un champ `int` sur `mesh` contenant le rang de destination de chaque cellule locale ;
- `name()` renvoie le nom enregistré dans `LoadBalanceStats::strategy_name`.

Une stratégie ne migre jamais de cellules et ne modifie jamais le maillage.
Le concept `PartitionStrategy` exprime ce contrat, et `load_balance` l'exige.
Une stratégie susceptible de ne pas réussir à transférer la charge qu'elle a calculée peut aussi fournir `double last_unmet_flux() const`, que le pilote recopie dans `LoadBalanceStats::unmet_flux`.

```{doxygenconcept} samurai::load_balancing::PartitionStrategy
```

| Stratégie | En-tête | `name()` |
| --- | --- | --- |
| `Void` | `strategies/void.hpp` | `void` |
| `SFC<Morton>`, `SFC<Hilbert>` | `strategies/sfc.hpp` | `sfc-morton-cell`, `sfc-hilbert-cell`, ou `-interval` au lieu de `-cell` avec des atomes intervalles |
| `RCB` | `strategies/rcb.hpp` | `rcb` |
| `Diffusion` | `strategies/diffusion.hpp` | `diffusion` |
| `Metis` | `strategies/metis.hpp` | `metis`, ou `metis-adaptive` lorsque `MetisOptions::adaptive` vaut `true` |
| `Scotch` | `strategies/scotch.hpp` | `scotch` |

### Void

`Void` garde chaque cellule sur son rang.
Elle mesure le coût fixe du pilote et fournit une exécution de référence que l'équilibrage de charge ne doit pas modifier.

```{doxygenclass} samurai::load_balancing::Void
:members:
:undoc-members:
```

### Courbes de remplissage

`SFC<Curve>` trie les cellules le long d'une courbe de remplissage et découpe la courbe en un tronçon de poids égal par rang.
La courbe est `Morton` (ordre Z, dans `sfc/morton.hpp`) ou `Hilbert` (dans `sfc/hilbert.hpp`) ; toutes deux dérivent de `SFCCurve`, qui associe aux coordonnées entières d'une cellule une clé de 64 bits.
Les clés utilisent 32 bits par coordonnée en 2D et 21 bits en 3D : les coordonnées des cellules, ramenées au niveau maximal, doivent tenir dans ces bits.

Par défaut, chaque cellule est un atome de partition.
`SFC(curve, true)` ou `with_interval_atoms()` fait plutôt de chaque intervalle en x un atome : la recherche des coupures porte sur moins de clés, et un intervalle n'est jamais réparti entre deux rangs.

```{doxygenclass} samurai::load_balancing::SFC
:members:
:undoc-members:
```

```{doxygenclass} samurai::load_balancing::Morton
```

```{doxygenclass} samurai::load_balancing::Hilbert
```

```{doxygenclass} samurai::load_balancing::SFCCurve
:members:
:undoc-members:
```

### Bissection récursive de coordonnées

`RCB` coupe les cellules en deux par un plan, puis chaque moitié en deux, jusqu'à obtenir une partie de même poids par rang.
Un plan ne divise jamais une cellule, et les cellules d'un même plan vont du même côté : l'équilibre est exact au poids d'un plan de cellules près.

```{doxygenclass} samurai::load_balancing::RCB
:members:
:undoc-members:
```

### Diffusion

`Diffusion` calcule des flux de charge entre rangs voisins à l'aide d'une équation de la chaleur discrète sur le graphe du voisinage MPI, puis cède des couches de cellules le long de chaque interface au voisin qui doit recevoir de la charge.
Elle n'échange de données qu'avec les voisins MPI ; ses seules opérations collectives sont un `all_reduce` par itération du solveur de flux et un pour la charge totale.

```{doxygenclass} samurai::load_balancing::Diffusion
:members:
:undoc-members:
```

```{doxygenstruct} samurai::load_balancing::DiffusionOptions
:members:
```

### Partitionneurs de graphe

`Metis` et `Scotch` construisent le graphe distribué des cellules, dont les arêtes relient les cellules qui partagent une face, et le transmettent à ParMETIS ou à PT-Scotch.
Tous deux partitionnent en autant de parties qu'il y a de processus MPI.

```{doxygenclass} samurai::load_balancing::Metis
:members:
:undoc-members:
```

```{doxygenstruct} samurai::load_balancing::MetisOptions
:members:
```

```{doxygenclass} samurai::load_balancing::Scotch
:members:
:undoc-members:
```

```{doxygenstruct} samurai::load_balancing::ScotchOptions
:members:
```

## Politiques de poids

`samurai/load_balancing/weight.hpp` déclare les politiques de poids, dans l'espace de noms `samurai::load_balancing::weight`.
Une politique de poids est n'importe quel appelable qui prend une cellule et renvoie son coût positif ou nul sous forme de `double` ; les fonctions ci-dessous construisent les plus courantes.

```{doxygenfunction} samurai::load_balancing::weight::uniform
```

```{doxygenfunction} samurai::load_balancing::weight::per_level
```

```{doxygenfunction} samurai::load_balancing::weight::from_field
```

(api-load-balancing-metrics)=

## Mesures

`samurai/load_balancing/metrics.hpp` déclare les mesures de la charge et du déséquilibre.
Le déséquilibre global est la plus grande charge d'un rang divisée par la charge moyenne, moins 1 : il vaut 0 pour un équilibre parfait.

```{doxygenstruct} samurai::load_balancing::LoadBalanceStats
:members:
```

```{doxygenfunction} samurai::load_balancing::local_load
```

```{doxygenfunction} samurai::load_balancing::imbalance
```

```{doxygenfunction} samurai::load_balancing::require_balance
```
