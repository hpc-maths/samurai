# Structure Interval

`samurai::Interval` est la suite semi-ouverte `[start, end)` de coordonnées entières selon x à un niveau donné, l'unité à partir de laquelle {{ project }} construit ses maillages.
Son membre `index` indique où se trouvent les valeurs de l'intervalle dans le stockage d'un champ : la valeur de la cellule de coordonnée `i` se trouve à la position `index + i`.
La structure fournit aussi l'arithmétique qui permet de déplacer un intervalle dans l'espace (`+`, `-`), de le mettre à l'échelle (`*`, `/`) et de changer son niveau (`>>`, `<<`).
Pour une introduction guidée aux intervalles et à la façon dont ils décrivent un maillage, consultez le {doc}`tutoriel sur les intervalles <../tutorial/interval>`.

```{doxygenstruct} samurai::Interval
:members:
```
