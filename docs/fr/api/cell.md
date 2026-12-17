# Structure Cell

`samurai::Cell` est l'hypercube repéré par un niveau et des coordonnées entières, accompagné de son indice dans le stockage d'un champ.
{{ project }} ne stocke pas les cellules : les boucles, par exemple `samurai::for_each_cell`, construisent une `Cell` à partir d'un intervalle au moment où elles le parcourent.
La structure fournit le coin, le centre et les centres des faces de la cellule en coordonnées réelles, ainsi que sa longueur.
Pour parcourir les cellules d'un maillage, consultez le {doc}`guide pratique sur les boucles <../howto/loop>` ; pour le lien entre une cellule et son intervalle, consultez les {ref}`cell properties <cell>` dans le tutoriel sur les intervalles.

```{doxygenstruct} samurai::Cell
:members:
```
