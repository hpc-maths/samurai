# Guide pratique : exécuter un noyau sur les cellules d'une expression ensembliste avec une table d'entrées

Ce guide montre comment exécuter un calcul de façon répétée sur les cellules que sélectionne une expression ensembliste, sans parcourir l'expression ensembliste à chaque fois.
Vous décrivez les cellules une seule fois, dans une table, et vous écrivez un noyau appelé une fois par cellule.
Le maillage conserve le résultat du parcours et le restitue à chaque appel.
C'est ainsi que la mise à jour des cellules fantômes de {{ project }} remplit ses cellules fantômes.

## Avant de commencer

- Vous disposez d'un maillage et d'un champ. Consultez le {doc}`guide pratique sur le maillage <mesh>` et le {doc}`guide pratique sur les champs <field>`.
- Vous savez construire une expression ensembliste. Consultez la {doc}`référence de l'algèbre d'ensembles <../reference/subset>`.
- Votre calcul s'exécute de nombreuses fois entre deux modifications du maillage. Une table est enregistrée la première fois qu'elle est demandée, et abandonnée lorsque le maillage reconstruit ses cellules : elle n'est rentable que si elle est lue plus d'une fois.
- Votre expression ensembliste ne dépend que du maillage et de quelques paramètres : des entiers (un niveau, un nombre de couches), des énumérations ou des tableaux d'entiers de taille fixe, comme des directions.

Les exemples proviennent d'un seul programme, `docs/source/howto/snippet/entry_tables/entry_table.cpp`, compilé avec `-DBUILD_SNIPPETS=ON`.
Incluez `samurai/tables.hpp` pour utiliser les tables d'entrées (entry tables).

## Décrire une table de stencil

Une table de stencil applique un stencil à chaque cellule d'une expression ensembliste.
Créez-la avec `samurai::stencil_table(set_function, stencil)` :

- `set_function` construit l'expression ensembliste à partir du maillage et des paramètres de la table. Ce doit être une lambda sans capture : passez en paramètres ce dont l'ensemble dépend, afin que la table ne dépende que du maillage et de ces paramètres.
- `stencil` donne les cellules d'une entrée, sous forme de décalages par rapport à la cellule de l'ensemble. L'ordre des décalages fixe le rôle de chaque cellule dans le noyau.

La table suivante sélectionne, à un niveau donné, les cellules dont la cellule suivante selon $x$ est aussi une cellule, et fournit chacune d'elles avec sa cellule suivante :

```{literalinclude} snippet/entry_tables/entry_table.cpp
  :language: c++
  :start-at: // The cells of one level
  :end-before: auto du
  :dedent:
```

## Exécuter un noyau sur une table

Appelez `samurai::for_each_entry(mesh, table(parameters...), kernel)`.
Les paramètres sont transmis à la fonction d'ensemble après le maillage ; ici, il s'agit du niveau.
Un paramètre garde le type que vous lui donnez, et ce type fait partie du nom de la table : donnez toujours un niveau avec le même type, par exemple `std::size_t`, sinon la même table est enregistrée une fois par type.
Le noyau est appelé une fois par cellule de l'ensemble, avec les cellules de son stencil : `s[0]`, `s[1]`, ... dans l'ordre du stencil.
Lisez et écrivez n'importe quel champ du maillage avec `field[s[k]]`.
Les champs n'ont pas besoin de partager le maillage de la table : un champ est lu au moyen des indices de stockage de la table ; ne donnez donc au noyau que des champs dont le maillage a les mêmes cellules que celui de la table, par exemple des champs construits sur ce maillage ou sur une copie de celui-ci.
Une entrée `s` n'est valide que pendant l'appel du noyau qui la reçoit : copiez ce dont vous avez besoin, jamais une référence à `s` ou à ses cellules.
Ici, le noyau calcule, pour chaque cellule, la différence avec sa cellule suivante, trois fois de suite :

```{literalinclude} snippet/entry_tables/entry_table.cpp
  :language: c++
  :start-at: // the kernel: the difference
  :end-at: differences per step
  :dedent:
```

Le premier appel pour un niveau enregistre sa table.
Les appels suivants lisent la table : l'expression ensembliste n'est plus parcourue.
Les cellules arrivent dans l'ordre du parcours de l'ensemble.

Pour un champ vectoriel, `field[s[k]]` donne les `n_comp` valeurs de la cellule.
Elles se combinent avec `+`, `-`, `*` et `/`, avec une autre cellule ou avec un nombre, composante par composante et dans le type qu'aurait la même expression sur des nombres.
Une affectation, ou une affectation composée comme `+=`, écrit chaque composante, et un nombre affecté à une cellule est écrit dans chacune de ses composantes.
Un noyau écrit avec ces opérations fonctionne donc aussi bien sur des champs scalaires que sur des champs vectoriels.

`field[s[k]]` désigne les valeurs contenues dans le champ et n'est utilisable que dans l'expression où il apparaît : avec `auto v = field[s[k]];`, aucune opération n'accepte `v` pour un champ vectoriel, pas même via `std::move(v)`.
Pour conserver une copie, indiquez son type : `samurai::cell_value_t<decltype(field)> v = field[s[k]];` est un nombre pour un champ scalaire et un `samurai::CellValue` de `n_comp` nombres pour un champ vectoriel ; le même noyau fonctionne donc sur les deux.
Pour initialiser une somme, utilisez `samurai::zero_value(field)` : un nombre pour un champ scalaire, `n_comp` nombres pour un champ vectoriel.
Les comparaisons et les fonctions comme `std::abs` prennent une composante à la fois : `field[s[k]][c]`.

Un tableau d'entiers de taille fixe peut aussi être un paramètre, par exemple une direction : déclarez-le comme `samurai::DirectionVector<dim>` (ou `std::array<int, n>`) dans la fonction d'ensemble, et passez-le à la table.
Une expression xtensor comme `-dir` est d'abord évaluée, et désigne la même table que sa valeur.

Si la fonction d'ensemble a besoin d'un tableau de cellules d'un niveau (level cell array) temporaire, renvoyez le tableau de cellules d'un niveau construit à partir de l'expression ensembliste, `lca_type(expression)` : une expression ne doit pas faire référence à un tableau de cellules d'un niveau qui disparaît avec la fonction.

## Passer les valeurs en paramètres, pas en captures

Le maillage retrouve une table d'après sa fonction d'ensemble et ses paramètres.
Une valeur capturée par la fonction d'ensemble échapperait à ce nom : la table enregistrée pour une valeur serait relue pour une autre, sans la moindre erreur.
C'est pourquoi la fonction d'ensemble et la fonction de stencil d'une table ne doivent rien capturer.

```c++
int layer = 1;
auto t    = samurai::stencil_table( // does not compile: the set function captures layer
    [&](const auto& mesh, std::size_t level)
    {
        // ... uses layer
    },
    stencil);
```

Passez plutôt la valeur en paramètre, et capturez-la si besoin dans une lambda qui enveloppe la table : cette lambda ne fait que construire le nom de la table, elle peut donc capturer ce qu'elle veut.

```c++
auto t = samurai::stencil_table(
    [](const auto& mesh, std::size_t level, int layer)
    {
        // ... uses layer
    },
    stencil);

int layer     = 1;
auto at_layer = [&](std::size_t level)
{
    return t(level, layer);
};
samurai::for_each_entry(mesh, at_layer(level), kernel); // the table of layer 1
layer = 2;
samurai::for_each_entry(mesh, at_layer(level), kernel); // the table of layer 2
```

## Atteindre des cellules à d'autres niveaux

Un `samurai::LevelStencil<N, dim>` associe à chaque cellule du stencil un décalage de niveau : `level_shift[k]` niveaux plus fin (valeur positive) ou plus grossier (valeur négative).
Ses décalages partent de la position de la cellule à ce niveau : $2^{shift} x$ pour un niveau plus fin, $x / 2^{-shift}$ arrondi à l'entier inférieur pour un niveau plus grossier.
Par exemple, la cellule et sa mère :

```c++
samurai::LevelStencil<2, dim> cell_and_parent{{0, -1}, {}};
cell_and_parent.offsets.fill(0);
```

`s.coords` donne les coordonnées de la cellule de l'ensemble, pour distinguer les filles d'une même mère.

La fonction d'ensemble doit sélectionner des cellules dont toutes les cellules du stencil appartiennent au maillage de référence : sinon, la table lève `std::out_of_range` en indiquant la cellule.
Lorsqu'une cellule du stencil peut manquer, passez `samurai::MissingCells::skip` comme dernier argument de `stencil_table` : les cellules dont le stencil est incomplet n'ont pas d'entrée.

## Calculer le stencil à partir des paramètres

Lorsque le stencil dépend des paramètres de la table, donnez une fonction à la place du stencil : une lambda sans capture qui prend les paramètres, sans le maillage, et renvoie un `Stencil` ou un `LevelStencil`.

```c++
auto layered = samurai::stencil_table(set_function,
                                      [](std::size_t level, std::size_t layer)
                                      {
                                          samurai::Stencil<2, dim> stencil{};
                                          stencil(1, 0) = static_cast<int>(layer);
                                          return stencil;
                                      });
```

Les paramètres suffisent alors à nommer la table.
La fonction s'exécute lors de l'enregistrement de la table ; une fonction qui renvoie un `LevelStencil` s'exécute aussi à chaque appel, pour les décalages de niveau du noyau : veillez donc à ce qu'elle soit peu coûteuse.

## Fournir chaque cellule avec ses filles

`samurai::children_table(set_function, max_depth)` fournit chaque cellule de l'ensemble avec ses filles dans le maillage de référence, un niveau plus bas.
Les cellules de l'ensemble doivent être des cellules du maillage de référence : sinon, la table lève `std::out_of_range`.
Lorsqu'une cellule n'y a pas de filles et que `max_depth` vaut 2 ou plus, elle reçoit à la place ses descendantes jusqu'à `max_depth` niveaux plus bas.
Le noyau reçoit `e.cell` et `e.children`, une séquence de cellules :

```{literalinclude} snippet/entry_tables/entry_table.cpp
  :language: c++
  :start-at: // The cells of the reference mesh
  :end-at: means of children
  :dedent:
```

Les filles arrivent dans l'ordre d'un parcours d'ensemble : $x$ varie le plus vite.
Comme pour une entrée de stencil, `e` et sa séquence de filles ne sont valides que pendant l'appel du noyau.

## Écrire une autre famille

`stencil_table` et `children_table` sont des raccourcis pour `samurai::table(set_function, family)`, avec les familles stencil et filles de `samurai/tables/stencil.hpp` et `samurai/tables/children.hpp`.
Si aucune ne convient, écrivez votre propre famille : une struct trivialement copiable dont les données membres sont des entiers de 8 octets, dotée de trois fonctions ou types membres.
La table ne fait que copier la famille dans ses clés : celle-ci n'a pas besoin de constructeur par défaut, et ses membres peuvent être `const`.

- `row_type` est ce que la table conserve, une struct trivialement copiable.
- `record` parcourt l'ensemble avec `samurai::for_each_table_interval(mesh, set, f)` et émet les lignes avec `emit(row)`.
- `visitor` renvoie l'objet qui appelle le noyau sur une ligne, `visit(row, pool, kernel)`.

La famille suivante fournit au noyau chaque cellule de l'ensemble, une à la fois.
Une ligne est un intervalle de l'ensemble, conservé sous la forme de l'indice de stockage de sa première cellule et de sa longueur :

```{literalinclude} snippet/entry_tables/entry_table.cpp
  :language: c++
  :start-at: // A family
  :end-before: int main
```

Une table de cette famille sélectionne ses cellules avec une fonction d'ensemble, comme toute autre table, ici sans paramètres :

```{literalinclude} snippet/entry_tables/entry_table.cpp
  :language: c++
  :start-at: // A table of the family above
  :end-at: cells at the finest level
  :dedent:
```

Une ligne dont le nombre de cellules varie conserve un `samurai::PoolRange` : `record` le remplit avec `emit.new_range()` et `emit.add(range, index)`, une séquence à la fois, et le visiteur le lit avec `samurai::cells_of(pool, range)`.
La {doc}`référence des tables d'entrées <../reference/entry_tables>` détaille ce contrat, et les deux familles de la bibliothèque en sont des exemples.

## Exécuter sans tables

Donnez la valeur `0` à la variable d'environnement `SAMURAI_ENTRY_TABLES` pour que chaque `for_each_entry` parcoure son expression ensembliste à chaque appel :

```bash
SAMURAI_ENTRY_TABLES=0 ./my_program
```

Le noyau et les résultats sont identiques ; seul le temps d'exécution change.
Seul cas particulier : une table qui lève une exception, pour un stencil incomplet ou une cellule hors du maillage de référence ; avec les tables, aucun noyau n'a été exécuté quand l'exception est propagée, alors que sans tables le noyau a déjà été exécuté sur les cellules qui précèdent celle qui la provoque.
C'est le moyen de comparer les deux chemins, ou d'économiser la mémoire occupée par les tables.
Dans un programme, `samurai::set_entry_tables_enabled(false);` produit le même effet pour les appels qui suivent, depuis n'importe quel thread : les tables déjà enregistrées restent dans leur maillage jusqu'à ce qu'il reconstruise ses cellules.

## Savoir quand une table est abandonnée

Les tables d'un maillage disparaissent avec ses cellules : après une adaptation du maillage ou un équilibrage de charge, qui donnent au maillage de nouvelles cellules, l'appel suivant enregistre de nouveau la table.
La copie d'un maillage démarre sans tables, et l'échange de deux maillages échange leurs tables.

Une table ne suit pas une modification apportée au maillage via ses accesseurs non const, comme `mesh.cfg()` ou `mesh[mesh_id_t::cells]`.
Après une telle modification, appelez `mesh.clear_entry_tables()` : les appels suivants enregistrent de nouveau les tables à partir des nouvelles cellules.

## Étapes suivantes

- {doc}`Boucler sur les cellules <loop>` : les boucles à utiliser lorsque le calcul ne s'exécute qu'une fois.
- {doc}`Référence de l'algèbre d'ensembles <../reference/subset>` : les expressions ensemblistes qu'une table peut sélectionner.
- {doc}`Référence des tables d'entrées <../reference/entry_tables>` : comment les tables sont enregistrées, stockées et lues, à l'intention des contributeurs.
- {doc}`Mesurer le temps d'exécution <timers>` : repérer les calculs qui justifient une table.
