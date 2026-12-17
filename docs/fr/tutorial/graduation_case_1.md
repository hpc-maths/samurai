# Graduation, cas 1 : cellules sans chevauchement

Dans ce tutoriel, nous partons d'un maillage 2D formé de cellules de plusieurs niveaux qui ne se chevauchent pas, et nous raffinons des cellules jusqu'à ce que le maillage soit gradué.
Le programme complet est la démo {download}`graduation_case_1.cpp <../../../demos/tutorial/graduation_case_1.cpp>`.

Cette page fait partie de la {doc}`série sur la graduation <graduation>`, qui indique ce dont vous avez besoin avant de commencer.

## Compiler et lancer la démo

Depuis la racine du dépôt, compilez la cible de la démo et lancez-la avec `--with-corner` :

```bash
cmake --build build --target tutorial-graduation-case-1
./build/demos/tutorial/tutorial-graduation-case-1 --with-corner
```

Avec `--with-corner`, la graduation examine aussi les cellules qui se touchent par un coin, de sorte que le résultat est gradué ; [la section sur le stencil](#choose-the-directions) explique pourquoi l'exécution par défaut ne suffit pas.

La démo écrit deux maillages dans le répertoire courant : `graduation_case_1_before_graduation` et `graduation_case_1_after_graduation`, chacun sous la forme d'un fichier `.xdmf` accompagné de son fichier de données `.h5`.
Ouvrez les deux fichiers `.xdmf` dans votre visualiseur pour comparer le maillage avant et après la graduation.

La démo accepte les options suivantes :

| Option | Défaut | Effet |
| --- | --- | --- |
| `--starting-level` | 1 | Niveau du maillage uniforme dont part le générateur. |
| `--max-refinement-level` | 7 | Niveau le plus fin que le générateur peut atteindre. |
| `--with-corner` | désactivée | Ajoute les quatre directions diagonales aux quatre directions des axes du stencil, pour que la graduation trouve aussi les cellules qui se touchent par un coin (voir [la section sur le stencil](#choose-the-directions)). |
| `--path` | répertoire courant | Répertoire des fichiers de sortie. |
| `--filename` | `graduation_case_1` | Préfixe des noms des fichiers de sortie. |

`--help` les affiche avec les options communes à tous les programmes {{ project }}.

## Générer un maillage aléatoire

Nous construisons le maillage initial dans le domaine $[0, 1] \times [0, 1]$ avec cette fonction :

```{literalinclude} ../../../demos/tutorial/graduation_case_1.cpp
:language: c++
:start-at: auto generate_mesh
:end-before: int main(
```

`start_level` est le niveau du maillage uniforme de départ, et `max_level` le niveau le plus fin qu'une cellule peut atteindre.

La fonction commence par un maillage uniforme au niveau `start_level` :

```{literalinclude} ../../../demos/tutorial/graduation_case_1.cpp
:language: c++
:start-at: constexpr std::size_t dim = 2;
:end-at: ca[start_level] = {start_level, box};
:dedent:
```

Une {cpp:class}`samurai::Box` d'entiers est définie par ses coins minimal et maximal, en indices de cellules.
Au niveau $l$, la longueur d'une cellule est $\Delta x = 2^{-l}$, donc $2^{l}$ cellules couvrent $[0, 1]$ dans chaque direction : la boîte va de $(0, 0)$ à $(2^{l}, 2^{l})$, et `1 << start_level` calcule $2^{l}$.
Nous affectons cette boîte au niveau `start_level` du {cpp:class}`samurai::CellArray`.

`xt::random::seed(42)` fixe la graine du générateur aléatoire de xtensor : la démo construit ainsi le même maillage à chaque exécution.

La fonction raffine ensuite des cellules au hasard, `max_level - start_level` fois, pour que les cellules les plus fines puissent atteindre `max_level`.
Chaque passe parcourt les intervalles du maillage :

```{literalinclude} ../../../demos/tutorial/graduation_case_1.cpp
:language: c++
:start-at: samurai::for_each_interval(ca,
:end-at: ca = {cl, true};
:dedent:
```

{cpp:func}`samurai::for_each_interval` appelle la lambda pour chaque intervalle de chaque niveau.
La lambda reçoit le niveau, l'intervalle selon x et un tableau `index` qui contient les indices selon les autres directions : en 2D, `index` contient l'indice en y.

Pour chaque intervalle, `xt::random::choice` tire `true` ou `false` pour chaque cellule.
Une cellule pour laquelle le tirage donne `true` est remplacée par ses quatre filles au niveau `level + 1` : les lignes `2 * index` et `2 * index + 1`, et les colonnes `2 * i` et `2 * i + 1`.
Une cellule pour laquelle le tirage donne `false` est conservée telle quelle.
Nous ajoutons les nouvelles cellules à une {cpp:class}`samurai::CellList`, plus rapide à remplir qu'un {cpp:class}`samurai::CellArray`.

À la fin de chaque passe, `ca = {cl, true}` construit le nouveau {cpp:class}`samurai::CellArray` à partir de la {cpp:class}`samurai::CellList`.
L'argument `true` demande au tableau de cellules (cell array) de calculer l'indice de chaque intervalle : cet indice donne la position de l'intervalle dans le tableau de données d'un champ attaché au maillage.
Nous en avons besoin, car nous attachons un champ au maillage à l'étape suivante.

La Fig. 1 de {ref}`plate-graduation-meshes` montre le maillage que construit la démo : des cellules voisines peuvent différer de plusieurs niveaux.

```{plate} Le maillage de la démo avant et après la graduation
:figure: graduation_meshes
:label: plate-graduation-meshes

**Fig. 1.** Le maillage que construit `generate_mesh`, enregistré sous `graduation_case_1_before_graduation` : 1156 cellules, du niveau 2 au niveau 7.
Ce maillage n'est pas gradué : il n'est représenté ici que pour montrer le problème que résout la graduation.
*a*, une cellule de niveau 2 touche des cellules de niveau 7 le long de sa face supérieure, soit cinq niveaux d'écart.

**Fig. 2.** Le même maillage après la graduation, enregistré sous `graduation_case_1_after_graduation` : gradué, il compte 1621 cellules, du niveau 3 au niveau 7.
Les 557 cellules hachurées en [rouge]{.sm-red} ont été ajoutées par la graduation.
*b*, à l'emplacement de la cellule de *a*, des cellules de niveaux 3, 4, 5 et 6 rejoignent les cellules de niveau 7 en montant d'un niveau à la fois.

*Les deux maillages sont les fichiers que la démo enregistre avec `--with-corner` et ses niveaux par défaut, `--starting-level 1` et `--max-refinement-level 7`.*
```

## Trouver les cellules à raffiner

Le maillage est gradué lorsqu'aucune cellule de niveau $l$ n'a de voisine à un niveau $L \leq l - 2$.
Pour trouver les cellules qui enfreignent cette règle, nous utilisons l'algèbre d'ensembles de {{ project }} : nous translatons les cellules du niveau $l$ d'une cellule dans une direction donnée, puis nous les intersectons avec les cellules d'un niveau $L \leq l - 2$.
Une intersection non vide est une cellule grossière de niveau $L$ qui touche une cellule de niveau $l$ : il faut la raffiner.

Nous stockons cette décision dans un champ nommé `tag`, avec un booléen par cellule :

```{literalinclude} ../../../demos/tutorial/graduation_case_1.cpp
:language: c++
:start-at: auto tag = samurai::make_scalar_field<bool>
:end-at: tag.fill(false);
:dedent:
```

`true` signifie que la cellule doit être raffinée, `false` qu'elle est conservée.
Nous partons de `false` partout.

L'intersection est calculée pour chaque paire de niveaux et chaque direction d'un stencil :

```{literalinclude} ../../../demos/tutorial/graduation_case_1.cpp
:language: c++
:start-at: for (std::size_t level = min_level + 2;
:end-before: // Build the refined mesh
:dedent:
```

`s` est une ligne du stencil, c'est-à-dire un vecteur de translation : `{1, 0}` déplace les cellules d'une cellule vers la droite, et `{1, 1}` d'une cellule vers la droite et d'une cellule vers le haut.
L'expression ensembliste {cpp:func}`samurai::intersection` de `translate(ca[level], s)` et de `ca[level_below]` est calculée par défaut sur le plus fin de ses niveaux, `level`.
Ce sont les cellules grossières que nous voulons marquer : la projection d'ensemble `.on(level_below)` ramène donc le résultat au niveau `level_below`.

```{diagram}
:figure: graduation_translation

Une fenêtre du maillage de la Fig. 1, pour `level` = 5, `level_below` = 3 et la ligne s = {1, 1}.
La flèche déplace une cellule de niveau 5 de s ; les cinq cellules déplacées qui tombent dans une cellule de niveau 3 forment l'intersection, $[4, 5)$ sur les lignes 19 à 23 du niveau 5.
`.on(3)` la ramène à $[1, 2)$ sur les lignes 4 et 5 du niveau 3 : les deux cellules de niveau 3 sont marquées.
```

Appeler l'expression ensembliste avec une lambda exécute celle-ci sur chaque intervalle du résultat.
La lambda reçoit l'intervalle `i` selon x et le tableau `index` qui contient l'indice en y, et `tag(level_below, i, index[0])` donne les valeurs de `tag` sur ces cellules.
Nous les mettons à `true`.

(choose-the-directions)=

## Choisir les directions

Par défaut, la démo prend comme stencil les quatre directions des axes, et `--with-corner` y ajoute les quatre directions diagonales :

```{literalinclude} ../../../demos/tutorial/graduation_case_1.cpp
:language: c++
:start-at: std::vector<xt::xtensor_fixed<int, xt::xshape<dim>>> stencil
:end-before: while (true)
:dedent:
```

Une cellule fine de niveau $l$ et une cellule grossière de niveau $L \leq l - 2$ peuvent se toucher de deux façons : par une face, lorsqu'elles partagent une partie d'un côté, ou par un coin, lorsqu'elles ne partagent qu'un sommet.
Une ligne `s` du stencil ne trouve la cellule grossière que si elle déplace la cellule fine à l'intérieur de celle-ci.
Le stencil des axes, `{1, 0}`, `{-1, 0}`, `{0, 1}` et `{0, -1}`, ne trouve que les contacts par une face : un vecteur d'axe déplace la cellule fine sur une cellule qui partage un côté avec elle, jamais sur une cellule qui ne partage qu'un sommet.
Avec le stencil par défaut, un saut de deux niveaux ou plus à travers un coin subsiste donc dans le maillage.
Les vecteurs diagonaux `{1, 1}`, `{-1, -1}`, `{-1, 1}` et `{1, -1}` trouvent les contacts par un coin : le vecteur qui pointe vers le sommet partagé tombe dans la cellule grossière.
Avec `--with-corner`, le stencil contient les huit vecteurs et trouve les deux types de contact.

```{diagram}
:figure: graduation_directions

Les deux stencils de la démo, chacun représenté par ses vecteurs, appliqués à un contact par une face et à un contact par un coin entre une cellule de niveau $l$, pleine, et une cellule de niveau $l - 2$.
Une copie déplacée qui tombe dans la cellule grossière est en rouge, et la cellule grossière est alors marquée, hachurée en rouge.
Le stencil des axes manque le contact par un coin.
```

Sans `--with-corner`, la démo aboutit à 1525 cellules au lieu de 1621, et une cellule de niveau 4 touche encore une cellule de niveau 6 par un coin.
`samurai::make_graduation` raffine encore ce maillage, jusqu'à 1621 cellules.

## Construire le maillage raffiné

Une fois le champ `tag` rempli, nous en déduisons le nouveau maillage :

```{literalinclude} ../../../demos/tutorial/graduation_case_1.cpp
:language: c++
:start-after: // Build the refined mesh
:end-at: samurai::CellArray<dim> new_ca = {cl, true};
:dedent:
```

{cpp:func}`samurai::for_each_cell` appelle la lambda pour chaque cellule du maillage.
`cell.indices` contient les coordonnées entières de la cellule, et `tag[cell]` son marquage.
Une cellule marquée est remplacée par ses quatre filles, et toute autre cellule est conservée.

## Répéter jusqu'à ce que le maillage soit gradué

Un seul raffinement ne suffit pas toujours.
Si une cellule de niveau $L = 1$ touche une cellule de niveau $l = 5$, la raffiner crée des cellules de niveau 2, qui restent à trois niveaux du niveau 5.

```{diagram}
:figure: graduation_passes

Un maillage 1D de $[0, 1)$ où une cellule de niveau 1 touche des cellules de niveau 5, chaque cellule portant son niveau, gradué avec le stencil $\{1\}, \{-1\}$.
Chaque passe divise la cellule qui touche une cellule plus fine d'au moins deux niveaux, et les nouvelles cellules sont en [rouge]{.sm-red} : trois passes font descendre les niveaux un par un, et la quatrième ne marque rien.
```

Nous répétons donc le marquage et le raffinement jusqu'à ce que le maillage ne change plus :

```{literalinclude} ../../../demos/tutorial/graduation_case_1.cpp
:language: c++
:start-at: while (true)
:end-before: samurai::save(path, fmt::format("{}_after_graduation"
:dedent:
```

`new_ca == ca` compare les deux tableaux de cellules : quand aucune cellule n'a été marquée, le nouveau maillage est égal à l'ancien et la boucle s'arrête.
Sinon, `std::swap` fait du nouveau maillage le maillage courant.

Sur le maillage de la Fig. 1, la boucle divise 92, 48, 13 puis 2 cellules en quatre passes, et la cinquième passe n'en marque aucune.
La Fig. 2 de {ref}`plate-graduation-meshes` montre le maillage gradué.

## Ce que nous avons construit

Nous avons rendu un maillage gradué avec trois outils de {{ project }} : un champ booléen pour marquer les cellules, des expressions ensemblistes construites avec {cpp:func}`samurai::translate` et {cpp:func}`samurai::intersection` pour trouver les cellules à raffiner, et une {cpp:class}`samurai::CellList` pour construire le maillage raffiné.
Dans votre propre code, `samurai::make_graduation(ca)` fait ce travail, et {cpp:func}`samurai::is_graduated` vérifie le résultat (voir {doc}`graduation`).

## Pour aller plus loin

- {doc}`graduation_case_2` applique la même graduation à un maillage dont les niveaux se chevauchent.
- {doc}`graduation_case_3` maintient un maillage gradué pendant qu'un critère le raffine.
