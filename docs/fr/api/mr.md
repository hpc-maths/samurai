# Adaptation par multirésolution

Cette page documente l'adaptation par multirésolution de {{ project }}.
`samurai::make_MRAdapt` prend les champs qui pilotent l'adaptation et renvoie un objet `samurai::Adapt` ; appelé avec un `samurai::mra_config`, cet objet calcule les détails des champs, marque les cellules à conserver, à raffiner ou à déraffiner, reconstruit le maillage et y transfère les champs.
`samurai::mra_config` contient le seuil `epsilon`, la régularité (`regularity`) et le choix des détails relatifs.
Incluez `samurai/mr/adapt.hpp` pour disposer de tous ces éléments.
Pour adapter un maillage dans une boucle en temps, consultez le {doc}`guide pratique de l'adaptation <../howto/adapt>` ; pour le maillage lui-même, consultez {doc}`mesh`.

## Critère d'adaptation

`samurai::mra_config` stocke quatre valeurs, que l'on fixe avec des mutateurs chaînables et que l'on lit avec les accesseurs du même nom :

| Mutateur | Valeur par défaut | Option de ligne de commande |
| --- | --- | --- |
| `epsilon(double)` | `1e-4` | `--mr-eps` |
| `regularity(double)` | `1` | `--mr-reg` |
| `relative_detail(bool)` | `false` | `--mr-rel-detail` |
| `max_iterations(std::size_t)` | non borné | aucune |

Chaque appel de l'adaptation appelle `parse_args()` sur la configuration : les options de ligne de commande remplacent donc les valeurs fixées dans le code.
`max_iterations` n'a pas d'option de ligne de commande, pour qu'elle ne puisse pas limiter aussi l'adaptation initiale.
La valeur 0 est rejetée par une exception `std::invalid_argument`.

```{doxygenclass} samurai::mra_config
:members:
:undoc-members:
```

## Créer l'adaptation

`make_MRAdapt` prend un ou plusieurs champs définis sur le même maillage, éventuellement précédés d'une fonction de prédiction.
Sans fonction de prédiction, l'adaptation transfère les champs par la prédiction de l'ordre fixé par le `prediction_stencil_radius` de la configuration du maillage.
Les surcharges qui prennent un argument template `bool` fixent l'argument `enlarge_` de `samurai::Adapt`, que l'adaptation ne lit pas.

```{doxygenfile} adapt.hpp
:sections: innernamespace func
```

`keep_boundary_refined` marque comme conservées les cellules du niveau maximal situées le long du bord du domaine.
L'adaptation l'appelle lorsque le programme est lancé avec `--refine-boundary`.

## Lancer l'adaptation

Un appel à l'objet `samurai::Adapt` répète le marquage et la mise à jour du maillage au plus `min(max_iterations, max_level - min_level)` fois, et s'arrête dès que le maillage ne change plus.
Les champs passés après la configuration suivent le nouveau maillage sans piloter l'adaptation.
La surcharge qui prend `eps` et `regularity` sous forme de nombres est dépréciée.
`adapt_to_initial_condition` construit le maillage adapté d'une condition initiale, donnée comme une fonction d'un point : le résultat est celui du maillage uniforme qui contient les moyennes de la condition initiale sur les cellules, déraffiné d'un niveau à la fois depuis le plus fin, identique bit à bit pour les cellules comme pour les valeurs.
Sur un domaine périodique dans toutes les directions et sans trou, elle calcule les niveaux les plus fins un bloc à la fois au lieu de stocker le maillage uniforme ; `samurai::initial_condition_blocks` fixe les blocs, qui modifient la mémoire et le temps de l'appel, jamais son résultat.
Sur tout autre domaine, elle construit le maillage uniforme au niveau maximal.

```{doxygenstruct} samurai::initial_condition_blocks
:members:
```

Une condition initiale enveloppée dans `samurai::box_evaluable` est aussi évaluée sur des boîtes, avec des coordonnées `samurai::enclosure`, de sorte que l'appel saute les régions où elle est constante, avec le même résultat.

```{doxygenfunction} samurai::box_evaluable
```

```{doxygenclass} samurai::enclosure
:members:
```

```{doxygenclass} samurai::decision
:members:
```

```{doxygenclass} samurai::Adapt
:members:
:undoc-members:
```
