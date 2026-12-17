# Tables d'entrées

Une table d'entrées conserve ce que produit le parcours d'une expression ensembliste : un noyau appliqué de façon répétée sur le même maillage n'a ainsi pas à reparcourir l'expression ensembliste à chaque fois.
Le maillage enregistre une table la première fois qu'on la lui demande et l'abandonne quand ses cellules changent.
Cette page décrit comment les tables sont construites, stockées et lues, ainsi que les règles sur lesquelles repose chaque partie.
Elle s'adresse aux contributeurs qui modifient les tables ou ajoutent une famille ; pour les utiliser, consultez le {doc}`guide pratique <../howto/entry_tables>`.

La page comporte une section par partie de l'implémentation :

- {ref}`reference-entry-tables-design` présente les couches et le vocabulaire ;
- {ref}`reference-entry-tables-engine` décrit le registre, les clés et les deux chemins d'un appel ;
- {ref}`reference-entry-tables-generic` décrit `Table`, sa clé et ses paramètres ;
- {ref}`reference-entry-tables-family` énonce le contrat d'une famille ;
- {ref}`reference-entry-tables-stencil` et {ref}`reference-entry-tables-children` décrivent les deux familles de la bibliothèque ;
- {ref}`reference-entry-tables-cells` décrit comment un noyau lit et écrit les champs ;
- {ref}`reference-entry-tables-ghosts` énumère les tables de la mise à jour des cellules fantômes ;
- {ref}`reference-entry-tables-errors`, {ref}`reference-entry-tables-tests` et {ref}`reference-entry-tables-limits` énumèrent les erreurs, les tests et les limites connues.

(reference-entry-tables-design)=

## Conception

### Couches

Les tables forment quatre couches, chacune dans son propre en-tête.
Une couche ne connaît que les couches situées en dessous d'elle.

| Couche | En-tête | Espace de noms | Rôle |
| --- | --- | --- | --- |
| Références de cellules | `samurai/tables/cell_ref.hpp` | `samurai` | `CellRef`, `CellValue`, `CellProxy` : ce qu'un noyau lit et écrit par `field[cell]` |
| Moteur | `samurai/tables/entry_table.hpp` | `samurai::detail` (et `PoolRange`, `cells_of`, `entry_tables_enabled` dans `samurai`) | le registre d'un maillage, les clés, l'enregistrement et les deux chemins d'un appel |
| Tables génériques | `samurai/tables/table.hpp` | `samurai` | `Table` : une fonction d'ensemble et une famille ; `for_each_entry` ; le contrat d'une famille |
| Familles | `samurai/tables/stencil.hpp`, `samurai/tables/children.hpp` | `samurai` | ce que contient une entrée et comment le noyau la voit |

```{diagram}
:svg: figures/entry_tables_layers.svg

Les en-têtes des tables d'entrées ; une flèche va d'un en-tête vers un en-tête qu'il inclut. Le maillage ne dépend que du moteur, les familles des tables génériques.
```

`samurai/tables.hpp` inclut les tables génériques et les deux familles : c'est l'en-tête qu'incluent les utilisateurs.
`samurai/tables/row_lookup.hpp` contient `detail::RowLookup`, la recherche dans une ligne d'un tableau de cellules d'un niveau (level cell array), qu'utilisent les deux familles.
Le maillage n'inclut que le moteur (`mesh.hpp` contient un `EntryTableStore`), si bien qu'un maillage ne dépend pas des familles.

### Un parcours, deux destinations

Chaque appel passe par `detail::for_each_table_entry(mesh, key, kernel)`.
L'expression ensembliste n'est construite et parcourue qu'à l'intérieur d'un seul appel, `key.produce(mesh, emit)`, et `emit` décide du sort des entrées.
Pour une table, `produce` décode les paramètres, construit l'ensemble avec la fonction d'ensemble et le passe au `record` de la famille, qui le parcourt et émet les lignes ; une clé écrite à la main a son propre `produce`.

```{diagram}
:svg: figures/entry_tables_flow.svg

Les deux chemins d'un appel. Avec les tables (en bleu), le premier appel enregistre la table par `produce` et un `EntryRecorder`, les suivants bouclent sur ses entrées. Sans les tables (en vert), `produce` transmet chaque entrée au noyau par un `EntryForwarder`. Les deux chemins exécutent le même `produce` (en rouge), dont le `record` est celui de la famille : la famille des enfants ouvre une tranche de la réserve par cellule, la famille stencil en ouvre une pour les séries de son stencil et une par ligne.
```

Le noyau est le même dans les deux chemins : seule change la provenance des entrées.
C'est ce qui permet à `SAMURAI_ENTRY_TABLES=0` de comparer les deux chemins bit à bit.

### Vocabulaire

Fonction d'ensemble
: Une lambda sans capture qui construit une expression ensembliste, ou un tableau de cellules d'un niveau, à partir du maillage et des paramètres d'une table.

Famille
: Une petite structure qui indique ce que conserve une table (ses lignes), comment les enregistrer à partir de l'ensemble (`record`) et comment le noyau les voit (`visitor`).

Clé
: Ce qui désigne une table dans le registre d'un maillage : son type et ses octets. Une clé donne le type de ses entrées et les produit.

Ligne, entrée
: Ce que conserve une table, les unes à la suite des autres : une structure trivialement copiable. Une ligne de stencil couvre des cellules consécutives ; une entrée de la famille des enfants couvre une seule cellule. Le moteur appelle les unes et les autres des *entrées*.

Réserve (pool)
: Un vecteur d'indices de stockage conservé à côté des entrées d'une table, pour les entrées dont le nombre de cellules varie.

Noyau
: La fonction que l'utilisateur passe à `for_each_entry`. Le visiteur de la famille l'appelle une fois par cellule, avec ce que présente la famille (une entrée de stencil, une cellule et ses enfants).

(reference-entry-tables-engine)=

## Moteur

### Clés

Une clé est tout type qui satisfait `detail::check_entry_table_key<Key>()` :

- `typename Key::entry_type` est le type des entrées, trivialement copiable ;
- la clé est trivialement copiable et a des représentations d'objet uniques (pas d'octets de remplissage), ou bien elle est vide ;
- `key.produce(mesh, emit)` parcourt l'ensemble et appelle `emit` (voir {ref}`reference-entry-tables-emit`).

Deux clés désignent la même table lorsqu'elles ont le même type et les mêmes octets.
Les octets sont hachés avec `std::hash<std::string_view>` sur `std::bit_cast<std::array<char, sizeof(Key)>>(key)` et comparés avec `std::memcmp`.
C'est pourquoi une clé n'a pas d'octets de remplissage : leur valeur est indéterminée, et deux clés égales pourraient avoir des hachés différents.
Une clé vide désigne une seule table par maillage.

`Table` construit ses clés sous la forme `detail::table_key` (voir {ref}`reference-entry-tables-generic`).
Le moteur accepte aussi des clés écrites à la main, qu'utilisent les tests du moteur.

### Registre

`detail::EntryTableStore` est un membre de `Mesh_base` (`m_entry_tables`).
Il indexe les tables sur deux niveaux :

1. le type de la clé, par l'adresse de `table_type_tag<Key>`, un membre modèle `static inline char` : une adresse par type de clé, sans RTTI ; il est modifiable afin qu'aucun éditeur de liens ne fusionne deux étiquettes, octets identiques en lecture seule, en une seule adresse ;
2. la valeur de la clé, dans un `std::unordered_map<Key, EntryTable<entry_type>, KeyBytesHash, KeyBytesEqual>` contenu dans un `std::any`.

```{diagram}
:svg: figures/entry_tables_store.svg

À gauche, le registre d'un maillage : un dictionnaire par type de clé, puis une table par valeur de clé. À droite, les octets de la clé d'une table de stencil à deux cellules de stencil en 2D et à deux paramètres, un niveau et une direction.
```

`EntryTable<Entry>` vaut `{std::vector<Entry> entries; std::vector<std::size_t> pool;}`.
`store.get(key, mesh)` renvoie une référence à la table de `key`, enregistrée la première fois ; la référence reste valide jusqu'à `clear()`.

Des bibliothèques partagées compilées avec une visibilité cachée peuvent avoir chacune leur propre adresse de `table_type_tag` pour un même type de clé.
Chacune enregistre et lit alors ses propres tables sans jamais lire celles d'une autre, si bien que les résultats restent corrects.

### Durée de vie des tables

Les tables sont un cache des cellules du maillage, et elles disparaissent avec les cellules à partir desquelles elles ont été enregistrées.
Un maillage est construit avec de nouvelles cellules et un registre vide : `finalize_mesh`, où chaque constructeur construit les cellules, commence par le vider.
L'adaptation et l'équilibrage de charge construisent un nouveau maillage et l'échangent avec l'ancien, si bien que les anciennes tables disparaissent avec les anciennes cellules.
Une mise à jour des maillages voisins (`update_mesh_neighbour`, `update_neighbour_subdomain`, `update_meshid_neighbour`) ne modifie pas les cellules du maillage et conserve ses tables ; elle abandonne les tables de chaque copie voisine qu'elle reçoit en place.
Elle rafraîchit des copies de même géométrie, c'est son contrat : les tables qui lisent les copies des voisins, comme celles des échanges périodiques, restent valides, de même que le plan des échanges entre sous-domaines (`Mesh_base::exchange_plan()`).
D'autres cellules font un nouveau maillage, dont la construction abandonne toutes les tables et enregistre à nouveau le plan.

| Opération sur le maillage | Effet sur les tables |
| --- | --- |
| construction par copie | la copie démarre sans tables |
| affectation par copie | les tables de la cible sont abandonnées, aucune n'est copiée |
| déplacement, `swap` | les tables suivent les cellules |
| modification par un accesseur non const (`mesh.cfg()`, `mesh[mesh_id_t::cells]`, ...) | aucun : appelez `mesh.clear_entry_tables()` ensuite |
| maillage voisin reçu de nouveau lors d'une mise à jour MPI | les tables de cette copie sont abandonnées |

Une copie ne partage jamais de tables : ce sont un cache, et la copie enregistre les siennes à la première utilisation.
C'est pour cette raison que le registre définit ses opérations de copie, puisque `std::shared_mutex` n'est pas copiable.

`entry_tables_enabled()` lit un `std::atomic<bool>`, initialisé une fois à partir de la variable d'environnement `SAMURAI_ENTRY_TABLES` (`0` désactive les tables) et modifié par `set_entry_tables_enabled(bool)`.
Lorsqu'il vaut `false`, chaque appel prend le chemin sans tables ; les tables déjà enregistrées restent dans leur maillage.

### Threads

Plusieurs threads peuvent appeler `for_each_entry` sur un même maillage :

- une recherche prend le `std::shared_mutex` du registre en mode partagé ;
- une table manquante est enregistrée hors du verrou, afin qu'une fonction d'ensemble puisse elle-même lire d'autres tables, puis insérée sous le verrou exclusif avec `try_emplace` : lorsque deux threads enregistrent la même table, la première insérée est conservée et l'autre est abandonnée.

`set_entry_tables_enabled` peut être appelée depuis n'importe quel thread : un appel déjà en cours conserve le chemin sur lequel il a démarré.
`tests/test_entry_table.cpp` lit les tables d'un même maillage depuis huit threads.

(reference-entry-tables-emit)=

### Destination des émissions de `produce`

`produce` reçoit un objet `emit` doté de trois opérations :

| Opération | Effet |
| --- | --- |
| `emit(entry)` | livre une entrée complète |
| `emit.new_range()` | renvoie un `PoolRange{first = pool.size(), count = 0}` : une tranche vide à la fin de la réserve |
| `emit.add(range, index)` | ajoute `index` à la fin de la réserve et incrémente `range.count` |

Les deux implémentations partagent `detail::PoolWriter`, qui contient `new_range` et `add`, et ne diffèrent que par `emit(entry)` :

- `detail::EntryRecorder` ajoute l'entrée à la table en cours d'enregistrement ;
- `detail::EntryForwarder` appelle immédiatement le noyau.

Sa réserve vit pendant tout le parcours, comme celle d'une table, de sorte qu'une tranche ouverte avant un `emit` reste valide jusqu'à la fin.

```{diagram}
:svg: figures/entry_tables_pool.svg

Une table des enfants enregistre trois cellules : chaque entrée conserve un `PoolRange` dans la réserve. En dessous, le chevauchement contre lequel `emit.add()` se prémunit par une assertion.
```

Une entrée conserve des positions dans la réserve, jamais des pointeurs : la réserve peut être réallouée en grandissant.
`add` ajoute toujours à la fin de la réserve, si bien qu'une famille remplit une tranche à la fois : elle ouvre une tranche, y ajoute ses indices, puis ouvre la suivante.
Deux tranches ouvertes avant d'être remplies commenceraient à la même position ; `add` le détecte par une assertion en mode Debug.

`detail::call_kernel` appelle `kernel(entry, pool)` lorsque le noyau prend la réserve, `kernel(entry)` sinon.

(reference-entry-tables-generic)=

## Tables génériques

### `Table` et sa clé

`samurai::table(set_fn, family)` renvoie une `Table<SetFn, Family>`.
`table(parameters...)` renvoie la clé de la table pour ces paramètres, une `detail::table_key<SetFn, Family, Params...>` :

```text
table_key<SetFn, Family, Params...>
  family_holder<Family>     the family, omitted when it is empty
  params_holder<n_slots>    std::array<std::size_t, n_slots>, omitted when there are none
```

Les bases vides n'ajoutent aucun octet, si bien qu'une table sans paramètres et à famille sans état a une clé vide.
Le type de la clé porte le type de la fonction d'ensemble (chaque lambda a son propre type) et les types des paramètres.

`key.produce(mesh, emit)` décode les paramètres, appelle `SetFn{}(mesh, params...)` et passe l'ensemble à `family.record(mesh, set, emit, params...)`.
`for_each_entry(mesh, key, kernel)` construit le visiteur une seule fois, `family.visitor(params...)`, et l'appelle sur chaque ligne : `visit(row, pool, kernel)`.

La fonction d'ensemble et la fonction de stencil d'une table de stencil sont construites par défaut à chaque utilisation : c'est pourquoi elles doivent être vides et constructibles par défaut. `Table` et `StencilFnFamily` refusent par un `static_assert` une capture, ainsi qu'une capture par défaut telle que `[&]` (qui rend une lambda non constructible par défaut même lorsqu'elle ne capture rien).
Une capture masquerait en outre à la clé ce dont dépend l'ensemble.

### Paramètres

`detail::parameter<P>` indique comment un paramètre est conservé dans la clé :

| Type du paramètre | Emplacements | Décodé en |
| --- | --- | --- |
| entier ou énumération | 1 | `static_cast<P>` |
| `std::array<I, N>`, `I` entier | `N` | le même tableau |
| `xt::xtensor_fixed<I, xt::xshape<N>>` (dont `DirectionVector<N>`) | `N` | le même tableau |

Un emplacement est un `std::size_t` : un type entier plus large que `std::size_t`, comme `__int128`, fait échouer un `static_assert`.
`detail::table_parameter` évalue une expression xtensor telle que `-dir` avec `xt::eval` avant de la conserver : la clé de `t(level, -dir)` est celle de `t(level, DirectionVector<dim>(-dir))`.
Tout autre type fait échouer un `static_assert`.

Le type d'un paramètre fait partie du type de la clé : un niveau passé une fois comme `std::size_t` et une fois comme `int` désigne deux tables.
Pour accepter un autre genre de paramètre, ajoutez une spécialisation de `detail::parameter` avec `slots`, `encode(p, code)` et `decode(code)`, et gardez un encodage injectif : deux paramètres qui sélectionnent des ensembles différents doivent donner des emplacements différents.

### `for_each_table_interval`

`for_each_table_interval(mesh, set, f)` appelle `f(mesh_interval)` sur les intervalles de `set`, par `for_each_meshinterval<Mesh::mesh_interval_t>`.
Lorsque `set` est un tableau de cellules d'un niveau, elle l'enveloppe d'abord dans `self(set)`.
Les deux familles parcourent leur ensemble avec elle, et toute famille devrait faire de même.

(reference-entry-tables-family)=

## Contrat d'une famille

Une famille est une structure trivialement copiable dont les membres de données sont des entiers de 8 octets : elle fait partie de la clé, comparée par ses octets.
`Table` la copie dans chaque clé : une famille n'a pas besoin de constructeur par défaut et peut avoir des membres `const`. Une famille vide est une base privée de la clé, ce qui préserve la clé de tout octet de remplissage : elle ne doit pas être `final`.

```c++
struct my_family
{
    template <class... Params>
    using row_type = ...; // what the table keeps, trivially copyable

    template <class Mesh, class Set, class Emit, class... Params>
    void record(const Mesh& mesh, Set& set, Emit& emit, const Params&... params) const;

    template <class... Params>
    auto visitor(const Params&... params) const; // returns visit(row, pool, kernel)
};
```

- `row_type` peut dépendre des paramètres, comme pour un stencil calculé à partir d'eux.
- `record` parcourt `set` avec `for_each_table_interval` et émet des lignes. Une ligne dont le nombre de cellules varie conserve un `PoolRange`, rempli avec `emit.new_range()` et `emit.add()`.
- `visitor` renvoie un appelable `visit(row, pool, kernel)` qui appelle `kernel` une fois par cellule de la ligne, avec ce que présente la famille ; il lit les tranches avec `cells_of(pool, range)`.

Une famille décide de la granularité de ses lignes.
Une ligne qui couvre des cellules consécutives garde la table petite et la boucle du noyau serrée ; une ligne par cellule est plus simple et convient aux entrées de taille variable.

La famille `EachCell` du {doc}`guide pratique <../howto/entry_tables>` (`docs/source/howto/snippet/entry_tables/entry_table.cpp`), avec une ligne par intervalle et une cellule par appel du noyau, est un exemple minimal complet ; `CellFamily` dans `tests/test_stencil_table.cpp` est la même famille, sous test.

(reference-entry-tables-stencil)=

## Famille stencil

### Stencils

Un `Stencil<N, dim>` place `N` cellules sur le niveau de la cellule de l'ensemble.
Un `LevelStencil<N, dim>` ajoute un décalage de niveau par cellule : la cellule `k` se trouve `level_shift[k]` niveaux plus fin (décalage positif) ou plus grossier (décalage négatif), à `offsets(k, .)` de la position de la cellule à ce niveau, $x \, 2^{s}$ pour un niveau plus fin et $\lfloor x / 2^{-s} \rfloor$ pour un niveau plus grossier (`detail::shifted_position`).
Un `Stencil` est traité comme un `LevelStencil` à décalages de niveau nuls (`detail::as_level_stencil`).

`stencil_table(set_fn, stencil)` accepte :

| Stencil | Famille | Conservé dans la clé |
| --- | --- | --- |
| une valeur `Stencil` ou `LevelStencil` | `StencilFamily<N, dim, skip>` | les décalages de niveau et les décalages |
| une lambda sans capture, des paramètres vers un stencil | `StencilFnFamily<StencilFn, skip>` | rien : les paramètres désignent la table |

Une fonction de stencil renvoie un `Stencil`, un `LevelStencil` ou un type dérivé de l'un d'eux, et s'exécute à l'enregistrement de la table.
Lorsqu'elle renvoie un `LevelStencil`, `visitor` l'exécute de nouveau à chaque appel, pour les décalages de niveau ; lorsqu'elle renvoie un `Stencil`, les décalages de niveau sont nuls et elle ne s'exécute pas.

### Séries

`detail::stencil_runs` regroupe les cellules d'un stencil en séries : même décalage de niveau, mêmes décalages selon $y$ et $z$, décalages consécutifs selon $x$, quel que soit leur ordre dans le stencil.
Lorsque toutes les cellules d'une série sont dans le maillage de référence, elles se trouvent dans un même intervalle de celui-ci, puisque les intervalles adjacents sont fusionnés : elles sont donc voisines dans le stockage.
Une ligne de la table conserve un indice de stockage par série, celui de sa première cellule, au plus petit décalage selon $x$, et en déduit les autres.
Les séries viennent dans l'ordre de leur première cellule dans le stencil, puis selon $x$.

| Stencil | Cellules | Séries |
| --- | --- | --- |
| stencil en étoile de rayon 1, 2D | 5 | 3 |
| la cellule fantôme et ses enfants, 3D (`field_projection_table`) | 9 | 5 |
| la cellule fantôme et la boîte de rayon 1 autour de son parent, 3D (`field_prediction_table`) | 28 | 10 |
| décalages $-2$ et $+2$ selon $x$ | 2 | 2 : non consécutifs |

### Lignes

Une table de stencil conserve des `detail::StencilRow<dim>` :

```c++
struct StencilRow
{
    std::size_t len;                       // consecutive cells of the set along x
    std::array<std::ptrdiff_t, dim> first; // coordinates of the first one
    std::size_t at;                        // where the pool keeps the first cell of each run, for the first one
};
```

La réserve de la table commence par `run[k]` et `dx[k]` pour chaque cellule `k` du stencil, écrits une seule fois à l'enregistrement de la table, afin que le visiteur n'ait pas à regrouper les cellules à chaque appel.
Elle contient ensuite, à partir de `at`, l'indice de stockage `start[g]` de la première cellule de chaque série `g` du stencil de la cellule `first`.
La cellule `x` de la ligne a sa cellule de stencil `k` à l'indice de stockage `start[run[k]] + dx[k] + shifted_position(x, shift[k]) - shifted_position(first[0], shift[k])`, où `dx[k]` est son décalage selon $x$ par rapport à la première cellule de sa série.
Une ligne n'est valide que si cette formule vaut pour toutes ses cellules, c'est-à-dire si chaque série reste dans un seul intervalle du maillage de référence le long de la ligne.
Un noyau qui lit des lignes, comme `project_row` ou `predict_row`, obtient les débuts avec `detail::run_starts<n_runs>(row, pool)`, un `std::span` de `n_runs` indices de stockage.

### Enregistrement

`detail::record_stencil_rows` vérifie que le stencil a la dimension du maillage (`static_assert`), puis, pour chaque intervalle de l'ensemble :

1. Elle vérifie que chaque cellule du stencil tombe sur un niveau du maillage de référence ; sinon, l'intervalle n'obtient aucune ligne avec `MissingCells::skip`, ou la table lève une exception.
2. Elle construit un `detail::RowLookup` par ligne du maillage de référence qu'atteint le stencil.
   Les séries de même décalage de niveau et de mêmes décalages selon $y$ et $z$ partagent leur recherche.
   Un `RowLookup` trouve les intervalles d'une ligne d'un tableau de cellules d'un niveau, en essayant d'abord le dernier intervalle trouvé, puisque les recherches progressent selon $x$ croissant.
3. Lorsque la série de la première cellule de l'intervalle commence, et que la série de la dernière cellule se termine, dans un même intervalle de leur ligne, les séries de toutes les cellules intermédiaires s'y trouvent aussi : l'intervalle forme une seule ligne.
   Une recherche par série le vérifie, de sa première cellule à sa dernière.
4. Sinon, elle recherche chaque cellule, à raison d'une recherche par série, et commence une nouvelle ligne chaque fois qu'une série change d'intervalle, ce qui se produit à travers un trou du maillage de référence.
   Une cellule dont une cellule de stencil manque n'obtient aucune entrée avec `MissingCells::skip` ; sans cette option, la table lève une exception.

```{diagram}
:svg: figures/entry_tables_stencil_rows.svg

Un stencil qui enjambe un trou de la ligne de référence. Les cellules dont la cellule de stencil tombe dans le trou n'obtiennent aucune entrée, et la cellule qui les suit commence une nouvelle ligne : sa cellule de stencil se trouve dans un autre intervalle.
```

### Visiteur

```{diagram}
:svg: figures/entry_tables_level_shifts.svg

Les cellules de stencil de six cellules consécutives d'une ligne, pour un décalage de niveau de +1, 0 et -1.
```

`detail::StencilVisitor` passe au noyau un `StencilEntry<N, dim>` par cellule, sous forme de référence `const` :

- `s[k]` est le `CellRef` de la cellule `k` du stencil, pour chaque cellule du stencil, reconstruit à partir de la première cellule de sa série ;
- `s.indices` contient leurs indices de stockage et `s.coords` les coordonnées de la cellule de l'ensemble.

Sur un seul niveau, le visiteur incrémente chaque indice de un d'une cellule à la suivante.
Avec des décalages de niveau, une cellule de stencil située `s` niveaux plus fin avance de $2^{s}$ cellules, et une cellule de stencil située `s` niveaux plus grossier avance d'une cellule toutes les $2^{s}$ cellules.
L'entrée est réutilisée d'une cellule à la suivante : elle n'est valide que pendant l'appel du noyau.

(reference-entry-tables-children)=

## Famille des enfants

`children_table(set_fn, max_depth)` donne chaque cellule de l'ensemble avec ses enfants dans le maillage de référence, un niveau plus bas ou, lorsqu'elle n'en a pas à ce niveau, jusqu'à `max_depth` niveaux plus bas.

Elle conserve un `detail::ChildrenTableEntry{cell, children}` par cellule, `children` étant un `PoolRange`.
`ChildrenFamily::record` recherche, pour chaque intervalle de l'ensemble :

- la ligne de l'intervalle dans le maillage de référence, pour l'indice de stockage de chaque cellule : une cellule hors du maillage de référence lève une exception ;
- les lignes des enfants `depth` niveaux plus bas, construites la première fois que cette profondeur est nécessaire, la dernière direction variant le plus lentement.

Les enfants viennent dans l'ordre d'un parcours d'ensemble, $x$ variant le plus vite.
Le visiteur passe au noyau un `ChildrenEntry{cell, children}`, `children` étant un `CellRange` sur la réserve.

(reference-entry-tables-cells)=

## Références de cellules

### Champs scalaires et vectoriels

`field[CellRef{index}]` lit le stockage du champ à `index` :

- sur un champ scalaire, il renvoie une référence à la valeur ;
- sur un champ vectoriel, il renvoie un `CellProxy<T, n_comp>` sur les `n_comp` valeurs de la cellule, à `data() + index * n_comp`.

Le proxy suppose que les valeurs d'une cellule sont contiguës dans le stockage (tableau de structures), ce que garantit le conteneur xtensor, et le conteneur Eigen dès lors qu'il stocke ses lignes en ordre ligne par ligne ([#835](https://github.com/hpc-maths/samurai/pull/835)).

### Le proxy est un temporaire

```{diagram}
:svg: figures/entry_tables_proxy.svg

Le stockage d'un champ vectoriel et le proxy d'une de ses cellules ; ce que le proxy accepte en tant que temporaire, et ce qu'il refuse une fois nommé.
```

Un proxy nommé serait un alias de la cellule, là où le même code sur un champ scalaire copie la valeur.
Chaque membre de `CellProxy` est qualifié `&&`, et chaque opération prend ses opérandes par valeur.
Un temporaire `u[c]` est passé sans copie, grâce à l'élision de copie garantie, alors qu'un proxy nommé, même via `std::move`, exige le constructeur de copie de `CellProxy`, qui est supprimé ; `CellProxy` n'a pas non plus de constructeur de déplacement.
Aucune opération n'accepte donc un proxy nommé :

| Code | Résultat |
| --- | --- |
| `u[c] = v[a] - v[b];` | les composantes de `c`, écrites une à une |
| `u[c][0]` | une référence à la composante 0 |
| `CellValue<double, n> w = v[a];` | une copie des valeurs |
| `cell_value_t<decltype(v)> w = v[a];` | la même copie, un nombre pour un champ scalaire |
| `auto p = v[a]; p[0]; p + w; w = p; w = std::move(p);` | ne compile pas |

`operator[]` est l'accès public à une composante, qualifié `const&&`.
Dans les opérateurs, le paramètre qui contient un proxy est une lvalue : ils lisent donc les composantes par le `at(c)` privé, par l'intermédiaire de `detail::CellAccess`.
Prendre les opérandes par valeur copie aussi une seule fois un opérande numérique : `v[c] /= v[c][0]` divise chaque composante par la première telle qu'elle était avant l'appel.

### Arithmétique

`+`, `-`, `*`, `/` et les affectations composées prennent des cellules (valeurs ou proxys temporaires) et des nombres, composante par composante ; un nombre vaut pour le même nombre dans chaque composante.
`detail::componentwise` donne à chaque composante du résultat le type de la même expression sur des nombres, promotion entière comprise, de sorte que `(v[a] + v[b]) / 2` sur `std::uint8_t` donne le résultat du code scalaire.

Le concept `detail::cell_operands<A, B>` ne retient un opérateur que lorsqu'au moins un opérande est une cellule et que les cellules ont la même taille ; sinon, l'opérateur sort de l'ensemble des surcharges.
`zero_value(field)` est un zéro du type d'une cellule : un nombre, ou un `CellValue` de `n_comp` zéros.

(reference-entry-tables-ghosts)=

## Tables de la mise à jour des cellules fantômes

La projection de champ, la prédiction, les conditions aux limites et les copies périodiques de la mise à jour des cellules fantômes lisent leurs cellules dans ces tables, toutes dans `samurai::detail`.
Leurs paramètres sont le niveau et, le cas échéant, la direction et la couche de fantômes.

| Table | En-tête | Famille | Cellules | Lue par |
| --- | --- | --- | --- | --- |
| `field_projection_table<dim>` | `algorithm/ghost_entries.hpp` | stencil | les cellules fantômes de projection de champ et leurs enfants | `update_ghost_mr`, noyau de ligne `project_row` |
| `field_prediction_table<dim, radius>` | `algorithm/ghost_entries.hpp` | stencil | les cellules fantômes de prédiction et les cellules grossières à moins de `radius` de leur parent | `update_ghost_mr`, noyau de ligne `predict_row` |
| `bc_projection_table` | `bc/outer_ghost_tables.hpp` | enfants | les cellules fantômes de C.L. remplies par la moyenne de leurs enfants | `project_bc` |
| `bc_prediction_table` | `bc/outer_ghost_tables.hpp` | stencil | les cellules fantômes de C.L. situées sous une couche de C.L. plus grossière, après leur parent | `predict_bc` |
| `boundary_cell_extrapolation_table`, `inner_ghost_extrapolation_table` | `bc/outer_ghost_tables.hpp` | stencil | les stencils en ligne des couches de fantômes plus éloignées | `update_further_ghosts_by_polynomial_extrapolation` |
| `corner_extrapolation_table`, `corner_mirror_table` | `bc/outer_ghost_tables.hpp` | stencil | les cellules fantômes de coin diagonales, extrapolées ou obtenues par symétrie | `update_outer_corners_by_polynomial_extrapolation` |
| `corner_copies_table` | `bc/outer_ghost_tables.hpp` | `CornerCopiesFamily` | les cellules fantômes de coin hors diagonale, copies de celle de la diagonale | `update_outer_corners_by_polynomial_extrapolation` |
| `corner_below_table` | `bc/outer_ghost_tables.hpp` | stencil | les cellules fantômes de coin des niveaux plus grossiers, après leur enfant le plus proche du coin | `project_corner_below` |
| `periodic_copies` | `algorithm/update_periodic.hpp` | clé écrite à la main | les lignes de cellules fantômes périodiques et de leurs images sur ce rang | `update_ghost_periodic`, `update_tag_periodic` |

`bc_projection_table` et `bc_prediction_table` trouvent les cellules le long du bord par `domain_boundary_outer_layer`, qui intersecte les cellules d'un niveau avec la face du domaine, `mesh.domain_face(level, direction)`.
Le maillage calcule les faces une fois pour tous les niveaux, comme il le fait pour ses coins.
`CornerCopiesFamily` conserve une tranche de la réserve par cellule de coin, puisque le nombre de copies dépend de la largeur de fantômes et de la direction.
`periodic_copies` émet des paires de lignes, `at[0]` pour les cellules fantômes et `at[1]` pour leurs images, toutes deux détenues par ce rang.
Les cellules fantômes périodiques échangées avec un voisin MPI ne forment pas une table d'entrées : ce sont des tranches du plan d'échanges, `received_periodic_ghosts[d]` et `sent_periodic_images[d]` dans chaque `NeighbourExchangePlan::Exchange`.

(reference-entry-tables-errors)=

## Erreurs

| Situation | Comportement |
| --- | --- |
| une fonction d'ensemble ou une fonction de stencil avec captures, ou écrite avec une capture par défaut (`[&]`, `[=]`) | `static_assert` |
| un paramètre qui n'est ni un entier, ni une énumération, ni un tableau d'entiers, ou qui est plus large que `std::size_t` | `static_assert` |
| un stencil dont la dimension n'est pas celle du maillage | `static_assert` |
| une cellule de stencil hors du maillage de référence, ou sur un niveau qu'il n'a pas | `std::out_of_range` nommant la cellule ; aucune entrée avec `MissingCells::skip` |
| une cellule d'une table des enfants hors du maillage de référence | `std::out_of_range` |
| deux tranches de la réserve remplies en même temps | `assert` en mode Debug |
| un `CellProxy` nommé utilisé par une opération | ne compile pas |

Une exception levée pendant l'enregistrement d'une table laisse le registre sans cette table : l'appel suivant l'enregistre de nouveau.
Avec les tables, aucun noyau ne s'est exécuté quand l'exception sort ; sans les tables, le noyau s'est déjà exécuté sur les lignes émises avant la cellule qui lève l'exception.

(reference-entry-tables-tests)=

## Tests

| Fichier | Ce qu'il vérifie |
| --- | --- |
| `tests/test_entry_table.cpp` | le moteur avec des clés écrites à la main : les mêmes entrées avec et sans tables, une table par clé, huit threads, copie, déplacement et échange du registre ; la mise à jour des cellules fantômes de champs sur des maillages différents, ou partageant un maillage depuis deux threads ; la détection des NaN de l'extrapolation |
| `tests/test_stencil_table.cpp` | les familles : les cellules de `for_each_stencil` en 1D, 2D et 3D, périodique ou non ; `LevelStencil` ; `MissingCells::skip` et les exceptions ; les paramètres ; une famille écrite dans le test ; les références de cellules ; les séries d'un stencil et un indice de réserve par série |
| `tests/test_entry_table_ghosts.cpp`, `tests/test_entry_table_ghosts_3d.cpp` | la mise à jour des cellules fantômes, champs scalaires et vectoriels : les cellules fantômes intérieures au domaine identiques bit à bit à celles des opérateurs discrets sur les champs qu'elles remplacent, les cellules fantômes extérieures au domaine identiques avec et sans tables |
| `tests/test_periodic.cpp`, `tests/test_domain_with_hole.cpp` | `update_tag_periodic` lorsqu'une ligne de cellules fantômes chevauche ses images ; les faces d'un domaine troué, avant et après adaptation |
| `tests/mpi/test_ghost_update_parallel.cpp` | les marqueurs périodiques ne dépendent pas de la décomposition |
| `tests/entry_table_test_utils.hpp`, `tests/entry_table_ghost_test_utils.hpp` | ce que partagent les tests : `WithEntryTables`, `fill_all`, `same_bits`, `with_adapted_field` ; la comparaison des cellules fantômes avec les opérateurs discrets sur les champs |

Chaque test des familles s'exécute avec et sans tables, par `WithEntryTables`, qui remplace `SAMURAI_ENTRY_TABLES` ; les tests qui comptent les enregistrements ne s'exécutent qu'avec les tables.
Une modification d'une famille se vérifie en comparant bit à bit, sur un maillage adapté, ce que donne la table avec ce que donne l'opération qu'elle remplace.

(reference-entry-tables-limits)=

## Limites connues

Ces limites découlent de la conception décrite ci-dessus ; chacune est un point de départ pour une amélioration.

- **Les tables ne dépendent que du maillage.** Un ensemble qui dépend des valeurs d'un champ, comme les cellules où `u > 0`, ne peut pas être conservé : rien n'abandonne la table quand le champ change.
- **Pas de captures.** Une fonction d'ensemble reçoit tout par ses paramètres. Autoriser les captures par valeur exigerait de les distinguer des captures par référence et des pointeurs capturés, ce que C++20 ne permet pas. Une table détenue par l'utilisateur, enregistrée pour un maillage et enregistrée de nouveau quand un compteur de génération du maillage change, accepterait n'importe quelle lambda.
- **Le type d'un paramètre désigne la table.** Ramener tous les entiers à un seul type les confondrait, au prix de conversions implicites dans l'appel à la fonction d'ensemble.
- **Tables périmées après une modification en place.** Une modification du maillage par un accesseur non const ne vide pas le registre : c'est à l'utilisateur d'appeler `clear_entry_tables()`. Rendre immuables les membres dont dépend une table, ou doter le maillage d'un compteur de génération que vérifient les tables, supprimerait cette étape.
- **Coût d'enregistrement.** Une table est enregistrée une fois par clé et par maillage, et deux fois lorsque deux threads la demandent en même temps. Le chemin sans tables conserve toute la réserve pendant le parcours, aussi grande que celle de la table.
- **Les fonctions de stencil qui renvoient un `LevelStencil`** s'exécutent à chaque appel, pour les décalages de niveau du visiteur.
- **Cellules nommées.** Une fonction générique ne peut pas prendre en paramètre une cellule d'un champ vectoriel, puisqu'un proxy nommé est refusé : elle prend une copie, `cell_value_t<Field>`, et écrit par le champ et un `CellRef`.
- **Comparaisons et fonctions de cellules.** `<`, `std::abs` et leurs semblables s'appliquent à une composante à la fois.
