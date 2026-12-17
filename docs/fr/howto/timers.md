# Guide pratique : mesurer le temps d'exécution avec des chronomètres

Les chronomètres mesurent le temps écoulé (temps réel) dans certaines parties d'un programme samurai, ce qui vous permet de savoir où une simulation passe son temps.
samurai intègre des chronomètres dans ses propres fonctions (adaptation du maillage, mise à jour des cellules fantômes, sauvegarde des données, ...), et vous pouvez ajouter les vôtres autour de n'importe quelle partie de votre code.
Les chronomètres n'enregistrent rien sauf si vous lancez le programme avec l'option `--timers`.

## Avant de commencer

- Votre programme appelle `samurai::initialize` au début de `main` et `samurai::finalize` à la fin.
  `initialize` enregistre l'option `--timers` et démarre le chronomètre `total runtime` ; `finalize` l'arrête et affiche le rapport.
  Consultez le [guide pratique sur les options de ligne de commande](options.md) si votre programme ne les appelle pas encore.
- Votre code inclut `samurai/timers.hpp` pour créer ses propres chronomètres.

## Afficher le rapport des chronomètres

Lancez votre programme avec l'option `--timers` :

```bash
./my_program --timers
```

Lorsque le programme atteint `samurai::finalize`, il affiche un tableau de tous les chronomètres qui ont tourné.
Sans `--timers`, les chronomètres sont désactivés : les démarrer et les arrêter n'a aucun effet et rien n'est affiché, vous pouvez donc laisser vos propres chronomètres dans le code de production.

## Chronométrer un bloc de code avec `ScopedTimer`

Pour chronométrer un bloc, créez un `samurai::ScopedTimer` à son début.
Le chronomètre démarre à sa construction et s'arrête quand il sort de la portée.
Le programme suivant chronomètre l'initialisation d'un champ :

```{literalinclude} snippet/timers/scoped_timer.cpp
:language: c++
```

Préférez `ScopedTimer` aux appels explicites : le chronomètre s'arrête à chaque sortie de la portée, y compris lors d'un `return` anticipé.

## Démarrer et arrêter un chronomètre explicitement

Lorsque le code à chronométrer ne tient pas dans une seule portée, appelez `start` et `stop` sur le registre global `samurai::times::timers` avec le même nom.
Les lignes suivantes chronomètrent la même initialisation que ci-dessus :

```{literalinclude} snippet/timers/custom_timer.cpp
:language: c++
:start-at: samurai::times::timers.start
:end-at: samurai::times::timers.stop
:dedent:
```

Le reste du programme, dans `docs/source/howto/snippet/timers/custom_timer.cpp`, est identique à l'exemple avec `ScopedTimer`.

`stop` doit correspondre à un chronomètre démarré avec le même nom et toujours en cours.
Sinon, lorsque vous lancez le programme avec `--timers`, il écrit `[Timers::stop] No active timer named '<name>' on the stack!` sur la sortie d'erreur standard et s'arrête.

## Imbriquer des chronomètres

Un chronomètre démarré pendant qu'un autre tourne devient son enfant dans le rapport.
L'ordre des appels définit l'imbrication, sans rien à configurer.
Tous les chronomètres de votre programme sont des enfants de `total runtime`, car `samurai::initialize` démarre ce chronomètre en premier.

Le programme suivant résout $\partial_t u = u (1 - u)$ par la méthode d'Euler explicite.
Il chronomètre l'initialisation, la boucle en temps complète et deux étapes à l'intérieur de la boucle :

```{literalinclude} snippet/timers/nested_timers.cpp
:language: c++
```

Un chronomètre de même nom démarré sous deux parents différents donne deux lignes distinctes, une sous chaque parent.
Un chronomètre démarré plusieurs fois sous le même parent donne une seule ligne : son temps s'additionne et son nombre d'appels augmente.

## Mesurer le débit en cellules

Pour savoir combien de cellules par seconde une étape traite, indiquez le nombre de cellules qu'elle a traitées à chaque arrêt :

- avec des appels explicites, utilisez `samurai::times::timers.stop(name, nb_cells)` ;
- avec un `ScopedTimer`, appelez `set_cells(nb_cells)` avant la fin de la portée.

Comptez les cellules avec `mesh.nb_cells(mesh_id_t::cells)`, comme le fait l'exemple.
Sans argument, `mesh.nb_cells()` renvoie la taille du stockage du champ, qui inclut les cellules fantômes.

Les nombres s'additionnent sur tous les appels.
Si au moins un chronomètre a un nombre non nul, le rapport ajoute une colonne `Mcells/s` : le nombre total de cellules divisé par le temps total, en millions de cellules par seconde.
Pour les chronomètres sans nombre de cellules, cette colonne reste vide.

## Lire le rapport

Lancez le programme de la section précédente avec `--timers` sur un seul processus :

```bash
./nested_timers --timers
```

Il affiche ce rapport (les temps varient d'une exécution à l'autre) :

```text
 Timers
Timer                              Elapsed (s)  % total   % parent   Calls   Mcells/s
-------------------------------------------------------------------------------------
total runtime                            0.170   100.0%                  1
+-- time loop                            0.167    98.2%      98.2%       1
|   +-- update                           0.091    53.5%      54.5%     100     1152.2
|   `-- rhs computation                  0.076    44.6%      45.5%     100     1380.0
+-- init field                           0.002     1.4%       1.4%       1
+-- update_sub_mesh                      0.000     0.2%       0.2%       1
|   `-- update_meshid_neighbour          0.000     0.0%       0.0%       1
+-- construct_union                      0.000     0.1%       0.1%       1
+-- construct_corners                    0.000     0.0%       0.0%       1
+-- renumbering                          0.000     0.0%       0.0%       1
+-- construct_subdomain                  0.000     0.0%       0.0%       1
+-- exchange neighbour meshes            0.000     0.0%       0.0%       1
+-- update_mesh_neighbour                0.000     0.0%       0.0%       1
`-- update_meshid_neighbour              0.000     0.0%       0.0%       1
-------------------------------------------------------------------------------------
(untimed)                                0.000     0.1%
-------------------------------------------------------------------------------------
total runtime                            0.170   100.0%
```

Les lignes `update_sub_mesh`, `construct_union` et les autres sous `init field` sont des chronomètres intégrés à samurai : `samurai::mra::make_mesh` les lance lorsqu'il construit le maillage.

- `Elapsed (s)` : temps total passé dans le chronomètre, sur l'ensemble de ses appels.
- `% total` : part de `total runtime`.
- `% parent` : part du chronomètre parent.
- `Calls` : nombre d'arrêts du chronomètre.
- `(untimed)` : la part de `total runtime` qu'aucun enfant direct de `total runtime` ne couvre.

Sous chaque parent, les enfants sont triés par temps décroissant.
En couleur, les lignes racines sont en gras et les autres lignes sont en rouge à partir de 20 % du temps total, en jaune de 5 % à 20 % et en vert en dessous de 5 %.
Si la somme des enfants directs de `total runtime` dépasse son temps, par exemple parce que deux d'entre eux se chevauchent, la ligne `(untimed)` affiche `(overlap / pause-resume timers)` à la place.

## Exécuter avec MPI

Avec MPI, chaque rang mesure ses propres temps.
Lors de l'appel à `samurai::finalize`, le rang 0 rassemble les temps de tous les rangs et affiche un rapport unique, avec le minimum, le maximum et la moyenne sur les rangs pour chaque chronomètre.
Les colonnes `[r]` donnent le rang qui a atteint le minimum et le maximum, ce qui révèle les déséquilibres de charge.
`% total`, `% parent`, l'ordre de tri et `(untimed)` utilisent la moyenne.

Lancez le programme avec `mpirun` et `--timers` :

```bash
mpirun -np 4 ./nested_timers --timers
```

Le même programme sur 4 rangs affiche :

```text
 Timers
Timer                                Min (s)   [r]    Max (s)   [r]    Ave (s)  % total   % parent   Calls
----------------------------------------------------------------------------------------------------------
total runtime                          0.047   [1]      0.054   [0]      0.051   100.0%                  1
+-- time loop                          0.046   [1]      0.052   [0]      0.050    96.9%      96.9%       1
|   +-- update                         0.025   [1]      0.029   [2]      0.027    52.6%      54.3%     100
|   `-- rhs computation                0.020   [1]      0.025   [0]      0.023    44.2%      45.6%     100
+-- init field                         0.001   [2]      0.001   [3]      0.001     1.6%       1.6%       1
+-- update_mesh_neighbour              0.000   [0]      0.000   [2]      0.000     0.6%       0.6%       1
+-- exchange neighbour meshes          0.000   [3]      0.000   [1]      0.000     0.2%       0.2%       1
+-- update_sub_mesh                    0.000   [1]      0.000   [0]      0.000     0.2%       0.2%       1
|   `-- update_meshid_neighbour        0.000   [0]      0.000   [2]      0.000     0.1%      28.1%       1
+-- construct_corners                  0.000   [0]      0.000   [3]      0.000     0.1%       0.1%       1
+-- update_meshid_neighbour            0.000   [1]      0.000   [3]      0.000     0.1%       0.1%       1
+-- construct_subdomain                0.000   [0]      0.000   [2]      0.000     0.0%       0.0%       1
+-- construct_union                    0.000   [2]      0.000   [3]      0.000     0.0%       0.0%       1
`-- renumbering                        0.000   [3]      0.000   [2]      0.000     0.0%       0.0%       1
----------------------------------------------------------------------------------------------------------
(untimed)                                                     0.000     0.1%
----------------------------------------------------------------------------------------------------------
total runtime (ave)                                           0.051   100.0%
```

Le rapport MPI n'a pas de colonne `Mcells/s`, même si vous fournissez des nombres de cellules.

```{important}
Démarrez les mêmes chronomètres, sous les mêmes parents, sur tous les rangs.
Le rang 0 associe les temps des autres rangs à sa propre liste de chronomètres : un chronomètre qui ne tourne que sur certains rangs fausse le rapport et peut faire planter le programme.
```

## Voir aussi

- [Guide pratique sur les options de ligne de commande](options.md) : les autres options qu'enregistre `samurai::initialize`.
- `include/samurai/timers.hpp` : les classes `samurai::Timers` et `samurai::ScopedTimer`.
