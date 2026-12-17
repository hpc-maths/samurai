# Graduation, cas 3 : garder un maillage gradué pendant le raffinement

Dans ce tutoriel, nous partons d'un maillage gradué et nous le raffinons selon un critère.
Un champ booléen `tag` marque les cellules que le critère veut raffiner, et nous le modifions avant le raffinement pour que le nouveau maillage soit lui aussi gradué.
C'est ainsi qu'une adaptation de maillage conserve la graduation : dans {{ project }}, {cpp:func}`samurai::graduation` fait ce travail sur les marqueurs des maillages AMR.
Le programme complet est la démo {download}`graduation_case_3.cpp <../../../demos/tutorial/graduation_case_3.cpp>`.

Cette page fait partie de la {doc}`série sur la graduation <graduation>`, qui indique ce qu'il vous faut avant de commencer.

## Compiler et lancer la démo

Depuis la racine du dépôt, compilez la cible de la démo et lancez-la :

```bash
cmake --build build --target tutorial-graduation-case-3
./build/demos/tutorial/tutorial-graduation-case-3
```

La démo affiche une ligne par passe de raffinement, `Iteration for remove intersection: <n>`, et écrit le maillage final dans le répertoire courant sous la forme de `graduation_case_3.xdmf` et de son fichier de données `.h5`.

La démo accepte les options suivantes :

| Option | Valeur par défaut | Effet |
| --- | --- | --- |
| `--starting-level` | 1 | Niveau du maillage initial uniforme. |
| `--maximum-level` | 6 | Niveau le plus fin du maillage raffiné. |
| `--with-graduation` | activée | Modifie les marqueurs pour que le maillage raffiné soit gradué. Passez `--with-graduation=false` pour raffiner sans graduation. |
| `--path` | répertoire courant | Répertoire des fichiers de sortie. |
| `--filename` | `graduation_case_3` | Préfixe des noms des fichiers de sortie. |

`--help` les affiche avec les options communes à tous les programmes {{ project }}.

## Créer le maillage initial

Nous partons d'un maillage uniforme au niveau `start_level` sur le domaine $[-2, 2] \times [-2, 2]$ :

```{literalinclude} ../../../demos/tutorial/graduation_case_3.cpp
:language: c++
:start-at: auto generate_mesh
:end-before: int main(
```

Au niveau $l$, la longueur d'une cellule vaut $2^{-l}$ : la boîte des indices de cellules va donc de $-2 \cdot 2^{l}$ à $2 \cdot 2^{l}$ dans chaque direction, ce que calcule `2 << start_level`.
Un maillage à un seul niveau est gradué.

## Marquer les cellules selon un critère

Le critère raffine toute cellule qui contient un point de la courbe

$$
\begin{cases}
x = \sin(a t + \delta) \\
y = \sin(b t)
\end{cases}
\qquad \text{for} \quad t \in [0, 2 \pi),
$$ (eq-graduation-curve)

avec $a = 3$, $b = 2$ et $\delta = \frac{\pi}{2}$.

Nous stockons la décision dans un champ nommé `tag`, avec un booléen par cellule, initialisé à `false` partout.
Nous testons ensuite le critère sur chaque cellule :

```{literalinclude} ../../../demos/tutorial/graduation_case_3.cpp
:language: c++
:start-at: auto tag = samurai::make_scalar_field<bool>
:end-before: // graduation
:dedent:
```

{cpp:func}`samurai::for_each_cell` appelle la lambda pour chaque cellule du maillage.
`cell.corner()` donne le coin inférieur gauche de la cellule et `cell.length` sa longueur.
Nous échantillonnons la courbe {eq}`eq-graduation-curve` en $2^{m + 4}$ valeurs de $t$, où $m$ vaut `max_level`, et nous marquons la cellule dès qu'un point tombe strictement à l'intérieur.

## Construire le maillage raffiné

À partir des marqueurs, nous construisons le nouveau maillage avec une {cpp:class}`samurai::CellList` :

```{literalinclude} ../../../demos/tutorial/graduation_case_3.cpp
:language: c++
:start-at: samurai::CellList<dim> cl;
:end-at: samurai::CellArray<dim> new_ca = {cl, true};
:dedent:
```

{cpp:func}`samurai::for_each_interval` parcourt les cellules intervalle par intervalle.
`interval.start + interval.index` est la position de la première cellule de l'intervalle dans le tableau de données de `tag`, et `itag` suit les cellules de l'intervalle.
Une cellule marquée de niveau inférieur à `max_level` est remplacée par ses quatre enfants, et toute autre cellule est conservée.

Chaque passe raffine une cellule d'au plus un niveau.
La démo répète le marquage et le raffinement jusqu'à ce que le maillage ne change plus, pour que les cellules le long de la courbe atteignent `max_level`.
La boucle commence avant la création de `tag` :

```{literalinclude} ../../../demos/tutorial/graduation_case_3.cpp
:language: c++
:start-at: std::size_t ite = 0;
:end-at: std::cout << "Iteration for remove intersection: "
:dedent:
```

La boucle se termine après la construction de `new_ca`, lorsque le nouveau maillage est égal à l'ancien :

```{literalinclude} ../../../demos/tutorial/graduation_case_3.cpp
:language: c++
:start-at: if (new_ca == ca)
:end-before: samurai::save(path, filename, ca);
:dedent:
```

Sans graduation, la démo aboutit au maillage de la Fig. 1 de {ref}`plate-graduation-case-3`.
Il n'est pas gradué : les cellules les plus fines le long de la courbe touchent des cellules plus grossières de plusieurs niveaux.

```{plate} Le maillage raffiné le long de la courbe, sans et avec graduation
:figure: refined_meshes
:label: plate-graduation-case-3

**Fig. 1.** Le maillage raffiné sans graduation, enregistré avec `--with-graduation=false` : 640 cellules des niveaux 1 à 4, non gradué.
Les 496 cellules de niveau 4, hachurées en [rouge]{.sm-red}, suivent la courbe.
*a*, une cellule de niveau 1 touche des cellules de niveau 4 le long de sa face gauche, soit un écart de trois niveaux.

**Fig. 2.** Le maillage raffiné avec graduation : 1228 cellules des niveaux 1 à 4, gradué.
Les 1008 cellules de niveau 4 forment une bande plus large autour de la courbe.
*b*, à l'emplacement de la cellule de *a*, des cellules de niveaux 3 et 2 descendent depuis le niveau 4 un niveau à la fois.

*Les deux maillages sont les fichiers que la démo enregistre avec `--maximum-level 4`, deux niveaux de moins que sa valeur par défaut, pour que les cellules les plus fines restent visibles.
Avec la valeur par défaut `--maximum-level 6`, la démo aboutit à 3088 cellules sans graduation et à 6652 avec.
La démo teste un nombre fini de points de la courbe : entre deux d'entre eux, la courbe peut couper le coin d'une cellule plus grossière, comme c'est le cas à quelques endroits de la Fig. 1.*
```

## Modifier les marqueurs pour garder le maillage gradué

Le maillage avant raffinement est gradué.
Quand nous raffinons une cellule de niveau $l$, ses enfants de niveau $l + 1$ ne doivent pas toucher de cellules de niveau $l - 1$.
Donc, si une cellule de niveau $l$ est marquée, nous marquons aussi les cellules de niveau $l - 1$ qui la touchent.

Comme dans le {doc}`cas 1 de graduation <graduation_case_1>`, nous trouvons ces cellules en translatant les cellules du niveau $l$ dans chaque direction d'un stencil et en les intersectant avec les cellules du niveau $l - 1$.
Nous insérons cette étape entre le critère et la construction du nouveau maillage :

```{literalinclude} ../../../demos/tutorial/graduation_case_3.cpp
:language: c++
:start-at: // graduation
:end-before: samurai::CellList<dim> cl;
:dedent:
```

L'expression ensembliste `intersection(translate(ca[level], s), ca[level - 1])` n'a pas de `.on()` : elle est donc calculée sur le niveau le plus fin, `level`.
Ses intervalles contiennent des indices de cellules fines, `i_f` selon x et `j_f` selon y :

- `tag(level, i_f - s[0], j_f - s[1])` donne les marqueurs des cellules fines que la translation a amenées sur ces positions.
  Nous les utilisons comme masque : seules les cellules grossières touchées par une cellule fine marquée doivent être marquées.
- `i_f >> 1` et `j_f >> 1` donnent les indices des cellules grossières de niveau `level - 1` qui contiennent ces positions.
- `samurai::apply_on_masked(dst, mask, func)` appelle `func` sur chaque élément de `dst` pour lequel `mask` vaut `true`. Ici, elle met à `true` le marqueur des cellules grossières.

Nous séparons l'intervalle en ses éléments pairs et ses éléments impairs, car deux cellules fines partagent chaque cellule grossière.
Sur un intervalle complet, `i_f >> 1` serait environ deux fois plus court que le masque, et les deux ne seraient pas alignés.
Avec `even_elements()` ou `odd_elements()`, l'intervalle a un pas de 2 : chaque cellule fine correspond alors à une cellule grossière différente, et `i_f >> 1` a autant d'éléments que le masque.
Ces fonctions renvoient un intervalle invalide lorsqu'il ne reste aucun élément, ce que vérifie `is_valid()`.

Le schéma ci-dessous suit un intervalle de l'exécution de {ref}`plate-graduation-case-3`, au niveau 4, pour la ligne `s = {1, 1}` du stencil.

```{diagram}
:figure: even_odd_split

L'intervalle $[5, 11)$ de la ligne $j_f = 12$, séparé en ses éléments pairs, puis en ses éléments impairs, tous deux de pas 2.
Dans chaque moitié, la démo calcule le masque `tag(4, i_f - 1, 11)` sur `i_f`, une valeur par élément, en [rouge]{.sm-red} là où il est vrai.
`i_f >> 1` donne une cellule de niveau 3 par élément ; là où le masque est vrai, cette cellule est marquée, hachurée en [rouge]{.sm-red}.
Les cellules fines 6 et 7 partagent la cellule grossière 3 : chaque moitié de la séparation l'atteint une fois.
```

Marquer une cellule de niveau $l - 1$ peut imposer de marquer une cellule de niveau $l - 2$, et ainsi de suite.
Nous allons donc du niveau le plus fin vers le plus grossier : chaque niveau reçoit les marqueurs du niveau supérieur avant de transmettre les siens au niveau inférieur.

La Fig. 2 de {ref}`plate-graduation-case-3` montre le maillage raffiné avec la graduation.
Des bandes de cellules de niveaux intermédiaires séparent les cellules les plus fines des cellules grossières.

## Ce que nous avons construit

Nous avons gardé un maillage gradué pendant qu'un critère le raffinait, en transmettant avant le raffinement les marqueurs de chaque niveau aux cellules plus grossières qui les touchent.
{cpp:func}`samurai::graduation` applique cette idée aux marqueurs des maillages AMR, et les démos AMR, comme `demos/FiniteVolume/AMR_Burgers_Hat.cpp`, l'appellent à chaque adaptation de maillage.

## Pour aller plus loin

- {doc}`graduation` présente les fonctions de graduation de la bibliothèque.
- Le {doc}`guide pratique sur le maillage <../howto/mesh>` montre comment régler la largeur de graduation d'un maillage.
