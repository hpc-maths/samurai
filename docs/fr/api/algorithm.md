# Boucles et recherche de cellules

Cette page documente `samurai/algorithm.hpp` : les fonctions de boucle qui parcourent les niveaux, les intervalles ou les cellules d'un maillage, et les fonctions qui retrouvent une cellule à partir de ses coordonnées ou de ses indices.
Pour choisir et écrire une boucle, consultez le {doc}`guide pratique sur les boucles <../howto/loop>` et le {doc}`tutoriel sur les boucles sur les cellules et les intervalles <../tutorial/algorithm>`.

## Surcharges des boucles

La référence ci-dessous liste toutes les surcharges déclarées dans `algorithm.hpp` ; le tableau les regroupe par fonction.
Appelée sur un maillage, une boucle parcourt la collection `cells` du maillage (`mesh[mesh_id_t::cells]`).

| Fonction | Parcourt | Arguments acceptés |
| --- | --- | --- |
| `for_each_level` | chaque niveau, sous la forme `f(level)` | un `CellArray` ou un maillage ; les niveaux vides sont ignorés sauf si `include_empty_levels` vaut `true` |
| `for_each_interval` | chaque intervalle, sous la forme `f(level, interval, index)` | un `LevelCellArray` ou un `CellArray` (`const` ou non), un maillage ou une expression ensembliste |
| `for_each_meshinterval` | chaque intervalle, sous la forme `f(mesh_interval)` | un `LevelCellArray`, un `CellArray` ou une expression ensembliste, avec le type `MeshInterval` en argument template |
| `for_each_cell` | chaque cellule, sous la forme `f(cell)` | un `LevelCellArray`, un `CellArray`, un maillage ou un `hold<Mesh>` ; un maillage et une expression ensembliste ; un maillage avec un niveau, un intervalle et les indices dans les autres directions |
| `parallel_for_each_cell`, `parallel_for_each_meshinterval` | comme `for_each_cell` et `for_each_meshinterval` | respectivement un `LevelCellArray` et une expression ensembliste |

`for_each_cell` et `for_each_meshinterval` prennent aussi un argument template `samurai::Run` : `Run::Parallel` appelle la version `parallel_`, qui répartit le travail sur des tâches OpenMP, et `Run::Sequential` (la valeur par défaut) appelle la version séquentielle.

```{remark}
La surcharge `for_each_cell(lca, subset_operator<F, CT...> set, f)` prend un `samurai::subset_operator`, une classe que `algorithm.hpp` déclare mais qu'aucun en-tête ne définit : cette surcharge ne peut pas être appelée.
Pour parcourir les cellules d'une expression ensembliste, passez le maillage et l'expression : `for_each_cell(mesh, set, f)`.
```

## Recherche de cellules

`find` prend les coordonnées entières d'une cellule dans un `LevelCellArray` et renvoie la position, parmi les intervalles selon x, de l'intervalle qui la contient, ou -1 si aucun intervalle ne la contient.
`find_on_dim` cherche une coordonnée parmi les intervalles d'une direction, entre deux positions, et renvoie `std::numeric_limits<std::size_t>::max()` si aucun intervalle ne la contient.

`find_cell` renvoie la cellule d'un `LevelCellArray`, d'un `CellArray` ou d'un maillage qui contient un point donné par ses coordonnées cartésiennes, ou qui contient une cellule donnée par ses indices.
Sur un `CellArray` ou un maillage, les indices sont exprimés au niveau `level_ref`, par défaut le niveau maximal, et les niveaux sont parcourus du plus grossier au plus fin.
Si aucune cellule ne correspond, la cellule renvoyée a une `length` nulle.

## Référence

```{doxygenfile} algorithm.hpp
```
