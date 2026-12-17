# Guide pratique : parcourir les cellules d'un maillage samurai

Ce guide explique comment parcourir les cellules d'un maillage samurai, soit une cellule à la fois avec `samurai::for_each_cell`, soit un intervalle de cellules à la fois avec `samurai::for_each_interval`, et comment affecter les valeurs d'un champ dans les deux cas.

## Avant de commencer

Il vous faut un maillage samurai. Si vous n'en avez pas encore, consultez le {doc}`guide pratique sur les maillages <mesh>`. Les exemples qui affectent des valeurs à un champ créent aussi un champ scalaire ; le {doc}`guide pratique sur les champs <field>` explique comment faire.

Appelées sur un maillage, les deux boucles parcourent les cellules qui portent la solution (`mesh[mesh_id_t::cells]`), quel que soit leur niveau. Pour parcourir d'autres cellules, comme les cellules fantômes, passez un sous-maillage ou une expression ensembliste à la place du maillage : voir {ref}`howto-loop-choose-cells`.

## Parcourir les cellules

`samurai::for_each_cell` appelle une fonction une fois par cellule et lui passe un `samurai::Cell`. L'exemple suivant crée un maillage multirésolution 2D sur la boîte $[0, 1]^2$ avec un niveau minimal de 2 et un niveau maximal de 5, puis affiche le niveau et le centre de chaque cellule :

```{literalinclude} snippet/loop/for_each_cell_mesh.cpp
  :language: c++
```

Un maillage multirésolution démarre avec toutes ses cellules au niveau maximal : le programme affiche donc 1024 lignes ($32 \times 32$ cellules au niveau 5). Les cellules arrivent ligne par ligne, de gauche à droite dans chaque ligne :

```{literalinclude} snippet/loop/for_each_cell_mesh_output.txt
  :language: text
```

Outre `level` et `center()`, une cellule fournit sa longueur (`cell.length`), son centre selon une direction (`cell.center(d)`) et sa position dans le stockage du champ (`cell.index`). La liste complète figure sur la {doc}`page d'API de Cell <../api/cell>`.

## Affecter les valeurs d'un champ cellule par cellule

Dans la boucle, `u[cell]` donne la valeur du champ `u` sur cette cellule, en lecture comme en écriture. L'exemple suivant initialise un champ scalaire `u` avec une gaussienne centrée en $(0.5, 0.5)$, $u(x, y) = e^{-20\left((x - 0.5)^2 + (y - 0.5)^2\right)}$ :

```{literalinclude} snippet/loop/for_each_cell_field.cpp
  :language: c++
```

`cell.center(0)` et `cell.center(1)` sont les coordonnées $x$ et $y$ du centre de la cellule ; l'exemple leur retranche 0.5 pour obtenir la distance au centre de la gaussienne. Le programme n'affiche rien ; pour examiner le champ, sauvegardez-le comme l'explique le {doc}`guide pratique sur la sauvegarde <save>`.

Pour un champ vectoriel, `field[cell]` contient toutes les composantes de la cellule. Ajoutez un second `[]` pour accéder à une composante :

```cpp
field[cell][component_index] = value;
```

## Parcourir les intervalles

Un intervalle est une suite de cellules consécutives selon $x$, de même niveau et de mêmes indices $y$ (et $z$). `samurai::for_each_interval` appelle une fonction une fois par intervalle avec trois arguments : le niveau, l'intervalle et `index`, un tableau de taille $dim - 1$ qui contient les indices des autres directions ($y$, $z$). Travailler sur des intervalles entiers permet d'écrire des expressions vectorisées plutôt qu'une instruction par cellule. Pour en savoir plus sur les intervalles, consultez le {doc}`tutoriel sur les intervalles <../tutorial/interval>`.

L'exemple suivant affiche le niveau, l'intervalle et l'indice $y$ de chaque intervalle du même maillage que ci-dessus :

```{literalinclude} snippet/loop/for_each_interval_mesh.cpp
  :language: c++
```

Toutes les cellules sont au niveau 5 : il y a donc un intervalle par ligne, et le programme affiche 32 lignes, avec `y` allant de 0 à 31. Un intervalle s'affiche sous la forme `[start,end)@offset:step`, où `start` et `end` sont le premier indice et l'indice qui suit le dernier selon $x$, `offset` est le décalage qui donne la position des cellules dans le stockage du champ, et `step` est le pas entre les indices. Voici les premières lignes et la dernière :

```{literalinclude} snippet/loop/for_each_interval_mesh_output.txt
  :language: text
```

Chaque ligne correspond à un appel de la fonction.
Le premier appel reçoit la ligne du bas du maillage : `level` vaut 5, `i` est l'intervalle $[0, 32)$, c'est-à-dire les cellules 0 à 31 de la ligne, et `index[0]`, l'indice $y$ de la ligne, vaut 0.

```{diagram}
:figure: interval_arguments

La première ligne affichée et les cellules que désignent ses arguments.
Toutes les lignes du maillage sont au niveau 5 ; l'intervalle du premier appel, la ligne du bas, est hachuré en rouge.
```

## Affecter les valeurs d'un champ intervalle par intervalle

L'exemple suivant initialise la même gaussienne que ci-dessus, sur le même maillage, un intervalle à la fois :

```{literalinclude} snippet/loop/for_each_interval_field.cpp
  :language: c++
```

Dans la boucle :

- `h = mesh.cell_length(level)` est la longueur des cellules de l'intervalle, et `o = mesh.origin_point()` est le coin inférieur de la boîte.
- `j = index[0]` est l'indice $y$ de l'intervalle.
- `xt::arange(i.start, i.end)` énumère les indices $x$ des cellules de l'intervalle. En ajoutant 0.5, en multipliant par `h` et en ajoutant `o[0]`, on obtient les coordonnées $x$ des centres des cellules, sous forme d'expression xtensor. L'exemple retranche ensuite 0.5, la coordonnée $x$ du centre de la gaussienne.
- `y` est la coordonnée $y$ des centres des cellules de la ligne, moins 0.5 : un simple nombre.
- `u(level, i, j)` est une vue sur les valeurs du champ pour les cellules de l'intervalle. Lui affecter une expression xtensor écrit toutes ces valeurs d'un coup.

Comme dans la version par cellule, le programme n'affiche rien.

Pour un champ vectoriel, placez l'indice de la composante en premier :

```cpp
field(component_index, level, i, j) = value;
```

En 3D, ajoutez l'indice $z$ après `j` : `field(level, i, j, k)`.

```{warning}
`u(level, i, j)` est une vue xtensor, et non un nombre : les fonctions mathématiques de la bibliothèque standard comme `std::sin` et `std::exp` ne l'acceptent donc pas. Utilisez à la place les fonctions de xtensor, comme `xt::sin` et `xt::exp`, ainsi que le fait l'exemple.
```

(howto-loop-choose-cells)=

## Choisir les cellules à parcourir

Un maillage samurai stocke plusieurs ensembles de cellules, sélectionnés par une valeur de `mesh_id_t`. `for_each_cell(mesh, f)` et `for_each_interval(mesh, f)` utilisent `mesh[mesh_id_t::cells]`. Passez un autre ensemble pour parcourir d'autres cellules :

```{literalinclude} snippet/loop/choose_cells.cpp
  :language: c++
  :start-at: using mesh_id_t
  :end-at: samurai::for_each_cell(mesh, ghosts
  :dedent:
```

`mesh[id]` contient tous les niveaux et `mesh[id][level]` un seul niveau. Une expression ensembliste est n'importe quelle expression de l'algèbre d'ensembles (`intersection`, `union_`, `difference`, `translate`, ...) ; `for_each_interval(set, f)` parcourt ses intervalles et `for_each_cell(mesh, set, f)` ses cellules.

Les ensembles disponibles dépendent du type de maillage :

| `mesh_id_t` | Maillage uniforme | Maillage multirésolution | Maillage AMR | Cellules |
| --- | --- | --- | --- | --- |
| `cells` | oui | oui | oui | les cellules qui portent la solution |
| `cells_and_ghosts` | oui | oui | oui | les cellules et leurs cellules fantômes |
| `proj_cells` | | oui | oui | les cellules calculées par projection de champ depuis le niveau plus fin |
| `pred_cells` | | | oui | les cellules remplies par l'opérateur de prédiction |
| `union_cells` | | oui | | les cellules utilisées par l'analyse multirésolution |
| `all_cells` | | oui | oui | toutes les cellules stockées par le maillage |

## Exécuter la boucle sur les cellules en parallèle

`samurai::for_each_cell` accepte un argument template optionnel qui détermine le mode d'exécution de la boucle. Avec `samurai::Run::Parallel`, les cellules de chaque niveau sont réparties en tâches OpenMP :

```{literalinclude} snippet/loop/for_each_cell_parallel.cpp
  :language: c++
  :start-at: auto set_value
  :end-at: samurai::for_each_cell<
  :dedent:
```

La boucle ne s'exécute en parallèle que si samurai est compilé avec OpenMP : activez l'option CMake `WITH_OPENMP=ON` lors de la compilation de samurai, ou `SAMURAI_WITH_OPENMP=ON` dans un projet qui trouve samurai avec `find_package`. Sinon, elle s'exécute séquentiellement. La fonction est alors appelée depuis plusieurs threads à la fois : elle ne doit donc écrire que dans des données qui appartiennent à la cellule courante. Le mode par défaut, `samurai::Run::Sequential`, parcourt les cellules dans l'ordre présenté plus haut. `samurai::for_each_interval` n'a pas de variante parallèle.

## Pour aller plus loin

- {doc}`Sauvegardez un champ <save>` pour examiner les valeurs affectées, et {doc}`tracez-le <plot>`.
- {doc}`Tutoriel sur les boucles <../tutorial/algorithm>` : quand parcourir les cellules et quand parcourir les intervalles.
- {doc}`Tutoriel sur les intervalles <../tutorial/interval>` : comment samurai stocke un maillage sous forme d'intervalles.
- {doc}`Page d'API des algorithmes <../api/algorithm>` : toutes les surcharges des fonctions de boucle.
