# Fonctionnement interne des schémas à flux

Un schéma conservatif non linéaire à flux peut évaluer une direction de deux façons : le parcours historique, qui parcourt les interfaces au moyen d'expressions ensemblistes à chaque appel, et les tables de flux, qui parcourent une liste d'indices de stockage enregistrée une fois pour toutes.
Cette page suit un petit maillage à travers les deux chemins, puis décrit les parties de `include/samurai/schemes/fv/flux_based/` qui les mettent en œuvre.
Elle s'adresse aux contributeurs qui modifient ces en-têtes et aux utilisateurs qui veulent savoir ce que fait `scheme(u)` ; pour écrire un schéma, voyez le {doc}`guide pratique <../howto/fv_scheme>`, et pour les types exposés à l'utilisateur et les schémas fournis, la {doc}`référence des schémas de volumes finis <finite_volume_schemes>`.

Les premières sections expliquent le mécanisme : {ref}`reference-flux-based-cached`, {ref}`reference-flux-based-equation`, {ref}`reference-flux-based-example`, {ref}`reference-flux-based-evaluation`, {ref}`reference-flux-based-tables`, {ref}`reference-flux-based-fallback`, {ref}`reference-flux-based-kernels`, {ref}`reference-flux-based-level-jumps` et {ref}`reference-flux-based-costs`.
Les annexes, à partir de {ref}`reference-flux-based-design`, recensent les en-têtes, les classes, les réglages, l'algèbre, l'assemblage, les erreurs, les tests et les limites connues.

Tous les noms ci-dessous appartiennent à l'espace de noms `samurai`, ou à `samurai::detail` lorsque le texte écrit `detail::`.

(reference-flux-based-cached)=

## Ce que les tables de flux mettent en cache

Les deux chemins font le même calcul : ils visitent les mêmes interfaces, dans le même ordre, évaluent le même flux sur les mêmes valeurs du stencil et l'ajoutent aux mêmes cellules avec les mêmes facteurs.
Ils diffèrent par la façon dont ils trouvent les interfaces :

- sans tables, chaque évaluation reconstruit les expressions ensemblistes des interfaces et les parcourt avec les itérateurs d'interfaces de `interface.hpp` ;
- avec tables, ce parcours est enregistré une fois sous forme de lignes d'indices de stockage et de facteurs (`detail::FluxRow`), et chaque évaluation lit les lignes.

Ce qui est mis en cache, par maillage et par clé (direction, stencil, `include_boundary_fluxes()`, et `finer_level_flux()` lorsqu'il ne vaut pas 0), tant que les cellules du maillage ne changent pas :

- les indices de stockage des cellules du stencil de chaque interface ;
- les indices de stockage des deux cellules qui reçoivent son flux ;
- les facteurs de contribution des deux côtés et la longueur de cellule avec laquelle le flux est calculé.

Ce qui n'est pas mis en cache : les valeurs du champ, les flux, les contributions à la sortie, les conditions aux limites et la mise à jour des cellules fantômes.
Chaque appel continue de mettre à jour les cellules fantômes, d'appliquer les conditions aux limites et d'évaluer chaque flux.

Comme la clé ne désigne pas le schéma, deux schémas ayant le même stencil, la même direction et le même réglage de bord partagent une même table d'un maillage.

(reference-flux-based-equation)=

## Le calcul

Pour une direction `d`, une interface a une cellule $C_0$ avant elle et une cellule $C_1$ après elle.
Le flux $F$ de l'interface est le flux dans le sens positif de la direction `d`, calculé à partir des valeurs des cellules du stencil et de la longueur de cellule $h$.
Le schéma l'ajoute aux deux cellules, avec des signes opposés :

$$
\text{output}(C_0) \mathrel{+}= a_0\,F, \qquad \text{output}(C_1) \mathrel{-}= a_1\,F,
$$

$a_0$ et $a_1$ étant les facteurs de contribution des deux cellules.
Sommé sur les interfaces d'une cellule, cela donne $\big(F_{\text{right}} - F_{\text{left}}\big)/h$ en 1D : le schéma calcule la divergence du flux, avec un signe plus, et un pas de temps s'écrit `u - dt * scheme(u)`.
Une interface de bord n'a qu'une cellule ; le côté manquant ne reçoit rien.

Chaque terme correspond à un membre d'une ligne de flux :

| Terme | Membre de `FluxRow` |
| --- | --- |
| $C_0$, $C_1$ | `receiving_cell[0]`, `receiving_cell[1]` (`no_flux_cell` pour un côté manquant) |
| les valeurs du stencil | `stencil[s]`, l'indice de stockage de la cellule `s` du stencil |
| $F$ | la valeur que renvoie le noyau (ou la fonction de flux) |
| $a_0$, $a_1$ | `contribution_factor[0]`, `contribution_factor[1]` |
| $h$ | `cell_length` |

Le facteur d'une cellule est `detail::flux_h_factor<dim>(h_face, h_cell)` $= h_\text{face}^{\,\text{dim}-1} / h_\text{cell}^{\,\text{dim}}$, la mesure de la face divisée par la mesure de la cellule :

| Interface | `h_face` | $a_0$ | $a_1$ |
| --- | --- | --- | --- |
| même niveau $l$ | $h_l$ | `flux_h_factor(h_l, h_l)` | `flux_h_factor(h_l, h_l)` |
| saut de niveau, cellule grossière du côté 0 | $h_{l+1}$ | `flux_h_factor(h_{l+1}, h_l)` | `flux_h_factor(h_{l+1}, h_{l+1})` |
| saut de niveau, cellule grossière du côté 1 | $h_{l+1}$ | `flux_h_factor(h_{l+1}, h_{l+1})` | `flux_h_factor(h_{l+1}, h_l)` |
| bord au niveau $l$ | $h_l$ | le côté qui a une cellule : `flux_h_factor(h_l, h_l)` | |

À un saut de niveau, le flux est calculé au niveau le plus fin, une fois par interface fine, et une cellule grossière reçoit les flux de ses $2^{\text{dim}-1}$ voisines fines, chacun avec le facteur de la cellule grossière.
Avec des flux aux niveaux plus fins (voir {ref}`reference-flux-based-finer-level`), `h_face` est la longueur de cellule du niveau de calcul.

(reference-flux-based-example)=

## Exemple fil rouge

Un maillage 1D avec `min_level(2)`, `max_level(3)`, deux cellules au niveau 2 sur $[0, 0.5]$ et quatre cellules au niveau 3 sur $[0.5, 1]$, et un schéma dont le stencil a 2 cellules (décalages `{0, 1}`), avec les flux de bord :

```c++
auto config = samurai::mesh_config<1>().min_level(2).max_level(3);
samurai::CellList<1> cl;
cl[2][{}].add_interval({0, 2});
cl[3][{}].add_interval({4, 8});
auto mesh = samurai::mra::make_mesh(cl, config);
```

```{diagram}
:svg: figures/flux_based_example.svg

L'exemple fil rouge. Chaque case est une cellule (trait plein) ou une cellule fantôme du maillage de référence (pointillés), étiquetée par son indice de stockage. Sous chaque interface figure la ligne de la table de flux de la direction 0 qui la contient et, pour la ligne 2, qui compte trois interfaces, `2.ii`, où `ii` est l'interface dans la ligne.
```

**Stockage.**
Chaque champ stocke ses valeurs dans l'ordre du maillage de référence, cellules et cellules fantômes confondues.
Ici, l'intervalle $[-2, 5)$ du niveau 2 occupe les indices de stockage 7 à 13, donc les cellules 0 et 1 du niveau 2 sont 9 et 10 ; l'intervalle $[2, 10)$ du niveau 3 occupe les indices 14 à 21, donc les cellules 4 à 7 du niveau 3 sont 16 à 19.
Les cellules fantômes 8, 15 et 20 contiennent les valeurs que leur donnent les conditions aux limites et la prédiction.

**Interfaces.**
Le parcours historique trouve, dans cet ordre : les interfaces entre cellules du niveau 2, celles entre cellules du niveau 3, le saut de niveau entre 10 et 16, puis les interfaces de bord de chaque niveau.
La table de flux de la direction 0 les enregistre en cinq lignes ; voici les valeurs que donne `FluxRowsKey::produce` sur ce maillage :

| Ligne | `interface_count` | `stencil` | `receiving_cell` | `contribution_factor` | `cell_length` | Nature |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | `{9, 10}` | `{9, 10}` | `{4, 4}` | 0.25 | niveau 2, entre 9 et 10 |
| 2 | 3 | `{16, 17}` | `{16, 17}` | `{8, 8}` | 0.125 | niveau 3, les trois interfaces de 16 à 19 |
| 3 | 1 | `{15, 16}` | `{10, 16}` | `{4, 8}` | 0.125 | saut de niveau : le stencil lit la cellule fantôme 15, le flux va à la cellule grossière 10 |
| 4 | 1 | `{8, 9}` | `{no_flux_cell, 9}` | `{0, 4}` | 0.25 | bord gauche, en $x = 0$ |
| 5 | 1 | `{19, 20}` | `{19, no_flux_cell}` | `{8, 0}` | 0.125 | bord droit, en $x = 1$ |

Tous les modes valent `consecutive`.
La ligne 3 montre la différence entre le stencil et les cellules réceptrices : le flux est calculé au niveau 3 à partir de la cellule fantôme 15 (la moitié droite de la cellule 10, prédite) et de la cellule 16, et il va à la cellule 10 elle-même, avec le facteur d'une cellule du niveau 2.

**Une ligne, interface par interface.**
`apply_flux_rows` place un pointeur par cellule du stencil, `values[s] = input + stencil[s] * n_comp`, et un par cellule réceptrice, puis les avance tous d'une cellule par interface.
Pour la ligne 2, avec `n_comp = 1` :

| `ii` | `values` pointe vers | flux | contributions |
| --- | --- | --- | --- |
| 0 | 16, 17 | $F_{16,17}$ = `kernel(direction, values, 0.125, flux)` | `output[16] += 8 F`, `output[17] -= 8 F` |
| 1 | 17, 18 | $F_{17,18}$ | `output[17] += 8 F`, `output[18] -= 8 F` |
| 2 | 18, 19 | $F_{18,19}$ | `output[18] += 8 F`, `output[19] -= 8 F` |

C'est pourquoi `stencil[s] + ii` est valide : l'enregistreur n'émet une ligne de `n` interfaces que si chaque cellule du stencil et chaque cellule réceptrice des `n` interfaces est stockée à des indices consécutifs.

**Contributions finales.**
Après les cinq lignes, en notant $F_{i,j}$ le flux calculé sur les cellules $i$ et $j$ du stencil :

| Cellule | `output` | Lignes |
| --- | --- | --- |
| 9 | $4\,(F_{9,10} - F_{8,9})$ | 1, 4 |
| 10 | $4\,(F_{15,16} - F_{9,10})$ | 3, 1 |
| 16 | $8\,(F_{16,17} - F_{15,16})$ | 2, 3 |
| 17 | $8\,(F_{17,18} - F_{16,17})$ | 2 |
| 18 | $8\,(F_{18,19} - F_{17,18})$ | 2 |
| 19 | $8\,(F_{19,20} - F_{18,19})$ | 5, 2 |

Avec le flux décentré amont $F_{i,j} = u_i$, les tables et le parcours historique donnent la même sortie sur ce maillage, bit à bit.

(reference-flux-based-evaluation)=

## Une évaluation

### De `scheme(u)` aux directions

`scheme(u)`, `scheme.apply(output, u)`, `scheme(d, u)` et `scheme.apply(d, output, u)` sont des membres de `FVScheme`.
Chacun :

1. met à jour les cellules fantômes de `u`, et du champ de paramètres s'il y en a un, lorsqu'elles ne sont pas à jour (`update_ghosts_if_needed`) ; un schéma dont le stencil n'a qu'une cellule ignore `u` ;
2. démarre un chronomètre nommé d'après le schéma ;
3. construit `make_explicit(scheme)`, un `Explicit<Scheme>`, pour cet appel seulement ;
4. appelle son `apply_to(u)` ou son `apply(output, u)` (ou la surcharge avec `d`).

`apply_to` crée le champ de sortie, nommé `"<scheme name>(<field name>)"`, le remplit de zéros et appelle `apply`.
`ExplicitFVScheme::apply(output, input)` lève `std::invalid_argument` lorsque `cfg::stencil_size` dépasse `max_stencil_size()` de la configuration du maillage, puis appelle `apply(d, output, input)` pour chaque direction `d` dans l'ordre croissant.
`scheme(d, u)` appelle directement `apply(d, ...)`, sans cette vérification.

Chaque spécialisation de `Explicit` redéfinit `apply(d, output, input)` :

| Schéma | `apply(d, output, input)` |
| --- | --- |
| `LinearHomogeneous` | conditions aux limites de `d` ; `for_each_interior_interface_and_coeffs<Run::Parallel, Get::Intervals>`, les coefficients étant appliqués à des intervalles entiers ; les interfaces de bord si elles sont incluses |
| `LinearHeterogeneous` | conditions aux limites de `d` ; `for_each_interior_interface_and_coeffs`, en séquentiel, cellule par cellule ; les interfaces de bord si elles sont incluses |
| `NonLinear` `FluxBasedScheme` | conditions aux limites de `d` ; le rapport de `d` ; les tables de flux si le rapport indique qu'elles sont utilisées, le parcours historique sinon |
| `FluxKernelScheme` | de même, avec le noyau à la place de la fonction de flux |

Les conditions aux limites de `d` sont appliquées par `FVScheme::apply_directional_bc(input, d)`, qui remplit les cellules fantômes de `d` hors du domaine seulement lorsque le domaine n'est pas une boîte (sur une boîte, la mise à jour des cellules fantômes de l'étape 1 les a déjà remplies) ; avec MPI, elle envoie ensuite les cellules fantômes d'un coin rentrant depuis le rang de leur cellule de bord (voir la {doc}`référence des sous-domaines MPI <mpi_subdomains>`).
Les familles linéaires exécutent toujours le parcours historique ; le reste de la page porte sur la direction non linéaire.

### La direction non linéaire

```{diagram}
:svg: figures/flux_based_flow.svg

Une direction non linéaire. Le rapport l'envoie vers les tables de flux (bleu) ou vers le parcours historique (vert). Sur les tables, la clé trouve les lignes dans le maillage, ou les enregistre au premier appel qui suit un changement des cellules ; l'entrée, préparée une fois si le noyau le demande, est lue à travers les lignes. Les deux chemins se terminent par la même opération pour chaque interface (rouge).
```

`Explicit<...>::apply(d, output, input)`, pour un `FluxBasedScheme` `NonLinear` et pour un `FluxKernelScheme` :

1. appelle `scheme().apply_directional_bc(input, d)` ;
2. construit le rapport de `d` (voir {ref}`reference-flux-based-fallback`) et l'enregistre dans le schéma avec `record_flux_tables_report` ;
3. si le rapport indique `used`, appelle `detail::apply_flux_tables<cfg>(kernel, stencil, include_boundary_fluxes(), d, input, output)` et retourne (voir {ref}`reference-flux-based-reading`) ;
4. sinon, exécute le parcours historique.

```{diagram}
:svg: figures/flux_based_objects.svg

Les objets d'une évaluation. `FluxKernelScheme` dérive directement de `FVScheme`, et non de `FluxBasedScheme`. `scheme(u)` construit un `Explicit` à chaque appel ; l'`Explicit` d'un schéma à noyau possède un adaptateur historique, un `FluxBasedScheme` sans fonction de flux, construit lors de son premier repli. Tous deux lisent les tables de flux conservées par le maillage.
```

Les deux classes de schémas et les deux chemins donnent quatre combinaisons :

| | Tables de flux | Parcours historique |
| --- | --- | --- |
| `FluxBasedScheme` | **Appelé par interface :** `FunctionFluxKernel<cfg>`, qui enveloppe `cons_flux_function`. **Par interface :** copie des `S` valeurs dans un `StencilValues`, un appel de `std::function`, copie du flux en sortie. **Direction :** rendue constante de compilation dans `run_flux_rows`, puis ignorée par la fonction. **`prepare` :** aucun. **Restrictions :** flux conservatif seulement, pas de champ de paramètres, flux aux niveaux plus fins seulement là où le parcours historique les calcule (un stencil pair, ou des valeurs copiées) et avec une boîte de prédiction contenue dans les cellules fantômes, tables non demandées par défaut, `data.cells` construit par défaut (voir l'avertissement de {ref}`reference-flux-based-fallback`). | **Appelé par interface :** `applied_flux_function(d)`, une `std::function`. **Par interface :** les itérateurs donnent les cellules du stencil, leurs valeurs sont copiées dans un `StencilValues`, un appel de `std::function`, contributions ajoutées avec `omp atomic`. **Direction :** non transmise. **`prepare` :** aucun. **Restrictions :** aucune ; ce chemin traite les flux non conservatifs, les flux aux niveaux plus fins et les champs de paramètres. |
| `FluxKernelScheme` | **Appelé par interface :** le noyau lui-même, inliné dans la boucle. **Par interface :** un appel sur des pointeurs vers l'entrée ou vers le tampon préparé, sans copie. **Direction :** rendue constante de compilation une fois par table, dans `run_flux_rows`. **`prepare` :** une fois par cellule stockée, avant la boucle. **Restrictions :** celles de la classe (pas de champ de paramètres, champs xtensor, les deux vérifiés à la compilation) ; flux aux niveaux plus fins seulement là où le parcours historique les calcule (un stencil pair, ou des valeurs copiées) et avec une boîte de prédiction contenue dans les cellules fantômes. | **Appelé par interface :** `KernelFluxFunction<cfg, Kernel, d>`, via l'adaptateur historique, un `FluxBasedScheme` construit au premier repli de l'`Explicit`. **Par interface :** valeurs copiées dans des tableaux, puis `call_flux_kernel`. **Direction :** rendue constante de compilation une fois par direction et par appel, avant le parcours. **`prepare` :** chaque cellule du stencil, à chaque interface. **Restrictions :** celles de la classe seulement (pas de champ de paramètres, champs xtensor) ; traite les flux aux niveaux plus fins. |

`Explicit<FluxKernelScheme>` conserve son adaptateur dans un `std::shared_ptr`.
Avant chaque utilisation, il copie dans l'adaptateur la direction et le stencil de `d` ainsi que les réglages du schéma (`copy_flux_settings`), de sorte qu'aucune modification faite par l'utilisateur entre deux appels n'est perdue.
Comme `scheme(u)` construit un nouvel `Explicit` à chaque appel, un `FluxKernelScheme` qui se replie reconstruit son adaptateur à chaque appel.

### Le parcours historique

`apply_legacy(d, output, input, flux_function)` appelle `_apply<true>` lorsque `args::finer_level_flux` ou le réglage du schéma demande des flux aux niveaux plus fins, et `_apply<false>` sinon.
`_apply<enable_finer_level_flux>` :

1. appelle `for_each_interior_interface_with<Run::Parallel, enable_finer_level_flux>(d, input, flux_function, contrib)`, où `contrib(cell, flux)` ajoute chaque composante de `flux` à `output` en `cell`, sous `#pragma omp atomic update` lorsque OpenMP est activé ;
2. si `include_boundary_fluxes()`, appelle `for_each_boundary_interface_with<Run::Parallel, enable_finer_level_flux>(d, input, flux_function, contrib)`, qui ajoute sans opération atomique.

`for_each_interior_interface_with` lit les niveaux dans `detail::flux_levels(mesh)` :

| Membre de `FluxLevels` | Valeur | Usage |
| --- | --- | --- |
| `min_level` | `max(mesh.min_level(), cells.min_level() - 1)` | premier niveau des deux boucles |
| `max_level` | `min(mesh.max_level(), cells.max_level() + 1)` | dernier niveau des interfaces entre cellules d'un même niveau |
| `jump_max_level` | `max_level` sans MPI ; `min(max_level + 1, mesh.max_level())` avec MPI | les sauts de niveau $l \mid l+1$ sont ceux pour lesquels $l <$ `jump_max_level` |

Les interfaces d'un sous-domaine s'étendent un niveau en dessous et un niveau au-dessus de ses cellules, car un sous-domaine voisin peut être plus grossier ou plus fin.

Pour chaque niveau de la première boucle, il appelle `for_each_interior_interface__same_level<run_type, Get::Intervals>` ; pour chaque niveau de la seconde, `for_each_interior_interface__level_jump_direction` puis `for_each_interior_interface__level_jump_opposite_direction`.
Chacune visite les intervalles d'interfaces d'une expression ensembliste avec un itérateur d'interfaces et un itérateur sur le stencil de calcul, et `process_interior_interfaces` appelle la fonction de flux sur chaque interface de l'intervalle : elle copie les valeurs des cellules du stencil dans un `StencilValues<cfg>`, appelle `flux_function(flux_values, data, values)`, multiplie `flux_values[0]` et `flux_values[1]` par les facteurs de leur côté et les passe à `contrib`.
Les cellules de `data.cells` sont celles de l'itérateur de stencil, valides pendant l'appel.

`for_each_boundary_interface_with` retourne immédiatement dans une direction périodique.
Sinon, pour chaque niveau du maillage, il visite les interfaces de bord dans la direction `d` (la cellule du côté 0), puis celles dans la direction opposée (la cellule du côté 1), et `process_boundary_interfaces` ajoute le flux du côté qui a une cellule, avec le facteur `flux_h_factor(h, h)` du niveau et `data.cell_length` égal à la longueur de la première cellule du stencil.
Les flux de bord sont toujours calculés au niveau de leur cellule, quel que soit `finer_level_flux()`.

(reference-flux-based-finer-level)=

### Flux aux niveaux plus fins

Avec `enable_finer_level_flux`, une interface entre cellules du niveau $l$ (ou un saut de niveau dont le côté fin est au niveau $l$) a son flux calculé au niveau `detail::get_dest_level(l, finer_level_flux, max_level)` : `max_level` pour `-1`, `min(l + finer_level_flux, max_level)` sinon.
`FluxParameters::set_level` en déduit `delta_l = detail::finer_level_delta(l, finer_level_flux, max_level)`, le nombre de niveaux à monter, et `n_fine_fluxes` $= 2^{(\text{dim}-1)\,\delta_l}$, le nombre d'interfaces fines qui couvrent l'interface.
Pour chaque interface, `process_interior_interfaces` calcule le flux de chaque interface fine, les somme dans l'ordre des interfaces fines avec `detail::evaluate_and_sum_fine_fluxes`, puis multiplie la somme par le facteur de chaque côté et la passe à `contrib` une fois par côté ; `h_face`, dans les facteurs et dans `data.cell_length`, est la longueur de cellule du niveau de destination.

Les valeurs du stencil des interfaces fines sont :

- lorsque `delta_l` vaut 0, ou lorsque les valeurs sont copiées (`detail::finer_level_values_copied` : un rayon du stencil de prédiction nul et au plus 4 cellules), les valeurs des cellules grossières du stencil, les mêmes pour chaque interface fine ;
- sinon, prédites avec `detail::FinerLevelPrediction<dim, stencil_size, radius>` (`finer_level_prediction.hpp`), dans un `StencilValues<cfg>` par interface fine, la forme que prend la fonction de flux. Les prédictions de la direction sont construites une fois par parcours, une par `delta_l` (`detail::finer_level_items`), et `set_level` pointe vers celle du niveau.

`FinerLevelPrediction` est la prédiction de rayon `prediction_stencil_radius` écrite comme produit tensoriel de deux matrices 1D denses (`detail::PredictionMatrix1D`, construites par `detail::prediction_matrix_1d`) :

- `along`, dans la direction `d`, donne les `stencil_size` cellules fines du stencil, `stencil_size / 2` de chaque côté de l'interface ;
- `across`, dans chacune des autres directions, donne les $2^{\delta_l}$ enfants d'une cellule grossière ; en 1D, il n'y en a pas.

Les colonnes de chaque matrice sont exactement les cellules grossières que lisent ses lignes, donc la prédiction d'une interface lit une boîte de cellules grossières : `box_offset()` est sa première cellule, exprimée comme décalage par rapport à la cellule à droite de l'interface (la cellule `stencil_size / 2` du stencil), et `box_shape()` son nombre de cellules dans chaque direction.
Cette géométrie est `detail::FinerLevelBox`, la base de `FinerLevelPrediction`, qui la calcule à partir des cartes de prédiction sans construire les coefficients : c'est ce dont ont besoin l'enregistrement d'une table et la décision de repli.
`predict(box)` prend les valeurs d'une composante sur cette boîte, x variant le plus vite, applique `along`, puis `across` dans chacune des autres directions, de la plus basse à la plus haute, et renvoie les `stencil_size` valeurs fines de chaque interface fine ; l'interface fine `c1 + n_children * c2` utilise les enfants `c1` et `c2` dans les autres directions.

Les interfaces d'un intervalle avancent selon x et partagent les lignes de leurs boîtes : `find_coarse_box_rows` cherche, une fois par intervalle, l'indice de stockage de la première cellule de chaque ligne de la boîte de sa première interface, et l'interface `ii` lit `n_x` cellules dans chaque ligne, `ii` cellules plus loin.
`FinerLevelPrediction::predict_fine_stencils(rows, ii, read, write)` les copie dans une boîte `thread_local`, une composante à la fois, appelle `predict` et écrit les valeurs fines du stencil, `[fine flux][stencil cell][component]` ; `read(index, c)` lit la composante `c` d'une cellule stockée et `write(f, s, c, value)` écrit une valeur, via le champ et dans `StencilValues<cfg>` sur le parcours, via un pointeur et dans un `detail::FineStencilValues` sur les tables : ce sont les seules parties de la prédiction qui diffèrent entre les deux.
Écrire les valeurs une seule fois, là où la fonction de flux les lit, compte : prédire dans un `FineStencilValues` puis le copier dans le `StencilValues` ralentit de 4 % le parcours de la démo Burgers WENO5 2D.

La prédiction exige un `stencil_size` pair.
`Explicit` pour `NonLinear` n'instancie `_apply<true>` que lorsque `detail::finer_level_flux_implemented` est vrai (une taille de stencil paire, ou des valeurs copiées), et lève `std::runtime_error` lorsque des flux aux niveaux plus fins sont demandés sur tout autre schéma.

Les tables de flux calculent les flux aux niveaux plus fins avec la même prédiction, ou les mêmes copies, à partir d'une table propre à chaque réglage de `finer_level_flux()` (voir {ref}`reference-flux-based-finer-level-tables`).
Elles ne les calculent pas là où aucun chemin ne le fait, c'est-à-dire pour une taille de stencil impaire dont les valeurs sont prédites (raison `finer_level_flux`), ni lorsque la boîte de la prédiction dépasse la largeur de fantômes du maillage (raison `prediction_beyond_ghosts`) : la direction exécute alors le parcours historique.

(reference-flux-based-tables)=

## Tables de flux

### Lignes

```c++
template <std::size_t S>
struct FluxRow
{
    std::size_t interface_count;
    std::array<std::size_t, S> stencil;        // storage index of each stencil cell, for the first interface
    std::array<std::size_t, 2> receiving_cell; // receiving cell on side 0 and side 1, for the first interface
    std::array<double, 2> contribution_factor; // h_face^(dim-1) / h_cell^dim, on each side
    double cell_length;                        // length of the cells the flux is computed on
    std::array<ReceivingCellMode, 2> mode;     // how the receiving cell of a side moves along the row
};
```

Pour l'interface `ii` d'une ligne (`0 <= ii < interface_count`) :

- la cellule `s` du stencil a l'indice de stockage `stencil[s] + ii` ;
- la cellule qui reçoit le flux du côté `side` a l'indice de stockage `receiving_cell[side] + flux_row_step(mode[side], ii)`, sauf si `receiving_cell[side]` vaut `no_flux_cell`.

`flux_row_step` vaut `ii` pour `consecutive`, `ii >> 1` pour `coarse_even` et `(ii + 1) >> 1` pour `coarse_odd` ; {ref}`reference-flux-based-level-jumps` montre quand chacun est utilisé.
Un indice de stockage `i` pointe vers `input + i * n_comp` dans l'entrée et vers `output + i * output_n_comp` dans la sortie.

(reference-flux-based-key)=

### Clé

`detail::FluxRowsKey<S, dim>` désigne une table de flux dans le magasin du maillage (voir {doc}`entry_tables`).
Elle contient ce dont dépendent les lignes en dehors du maillage, entièrement en `std::size_t`, si bien qu'elle n'a pas d'octets de bourrage :

| Membre | Valeur |
| --- | --- |
| `d` | la direction |
| `include_boundary` | `1` si les interfaces de bord du domaine sont incluses, `0` sinon |
| `stencil` | les `S * dim` décalages des cellules du stencil, cellule par cellule, en complément à deux |

`detail::make_flux_rows_key(d, stencil, include_boundary)` la construit à partir d'un `StencilAnalyzer`.
Les facteurs et les longueurs de cellule ne dépendent que du maillage : ils font donc partie des lignes et non de la clé.

### Cache et durée de vie

`detail::with_flux_rows(mesh, key, f)` appelle `f(std::span<const FluxRow<S>>)` :

- lorsque le maillage possède un magasin de tables d'entrées et que `entry_tables_enabled()` est vrai, avec la table conservée par le maillage sous `key`, enregistrée au premier appel ;
- sinon, avec une table enregistrée pour cet appel et abandonnée ensuite.

Le maillage abandonne ses tables lorsque ses cellules changent, ce qui inclut chaque adaptation et chaque équilibrage de charge ; l'appel suivant les enregistre de nouveau.
`SAMURAI_ENTRY_TABLES=0`, ou `set_entry_tables_enabled(false)`, désactive le magasin.
La {doc}`référence des tables d'entrées <entry_tables>` en donne les règles, y compris la modification d'un maillage par un accesseur non const, après laquelle l'utilisateur appelle `mesh.clear_entry_tables()`.

(reference-flux-based-recording)=

### Enregistrement

`FluxRowsKey::produce(mesh, emit)`, dans `flux_rows_recorder.hpp`, reconstruit le `StencilAnalyzer` et la direction unitaire à partir de la clé, puis visite les interfaces dans l'ordre du parcours historique :

1. pour chaque niveau de `flux_levels(mesh).min_level` à `max_level`, les interfaces entre cellules d'un même niveau, avec `for_each_interior_interface__same_level<Run::Sequential, Get::Intervals, true>` ;
2. pour chaque niveau $l$ inférieur à `jump_max_level`, les sauts de niveau $l \mid l+1$ avec la cellule grossière du côté 0, puis du côté 1, le flux étant calculé au niveau $l+1$ ;
3. sauf si `include_boundary` vaut 0 ou si le maillage est périodique dans la direction `d`, pour chaque niveau du maillage, les interfaces de bord dans la direction `d` (la cellule du côté 0), puis dans la direction opposée (la cellule du côté 1).

Dans une direction périodique, les étapes 1 et 2 visitent aussi les interfaces à travers le bord périodique, comme le fait le parcours historique : les itérateurs intersectent les cellules avec leurs translatées par le décalage périodique et, avec MPI, avec les maillages des voisins et leurs translatées.
Une telle interface est visitée deux fois, une fois depuis chaque côté : l'une des cellules réceptrices est une cellule du sous-domaine, l'autre une cellule fantôme périodique, dont la contribution est écrasée par la mise à jour suivante des cellules fantômes.
Chaque cellule du sous-domaine reçoit ainsi une seule fois le flux de chacune de ses interfaces, et les cellules du stencil situées de l'autre côté du bord périodique sont des cellules fantômes périodiques du maillage de référence, remplies par `update_ghost_periodic`.

Pour chaque intervalle de `n` interfaces fourni par un itérateur, il émet une ligne de `n` interfaces lorsque chaque cellule du stencil et chaque cellule réceptrice est stockée consécutivement le long de l'intervalle, et une ligne par interface sinon (voir {ref}`reference-flux-based-level-jumps`).
Il le vérifie en cherchant, dans le maillage de référence de son niveau, la cellule située `n - 1` interfaces (ou `flux_row_step(mode, n - 1)` cellules réceptrices) après la première, et en comparant les indices de stockage.
Si une ligne a besoin d'une cellule que le maillage de référence ne contient pas, `produce` lève `std::runtime_error("The flux table of a scheme needs a cell that is not in the mesh.")`.

(reference-flux-based-reading)=

### Lecture

`detail::apply_flux_tables<cfg>(kernel, stencil, include_boundary_fluxes, finer_level_flux, d, input, output)`, avec `finer_level_flux` égal à 0 (sinon, voir {ref}`reference-flux-based-finer-level-tables`) :

1. construit la clé avec `make_flux_rows_key(d, stencil, include_boundary_fluxes)` ;
2. appelle `with_flux_rows(mesh, key, ...)` et, sur les lignes, `detail::dispatch_flux_rows<dim, S, n_comp, output_n_comp>(kernel, rows, d, input.data(), stored_cells(input), output.data())`, `stored_cells` étant le nombre de cellules et de cellules fantômes de l'entrée ;
3. met `output.ghosts_updated()` à `false`.

`dispatch_flux_rows` appelle `kernel.run(rows, d, input, n_cells, output)` lorsque le noyau exécute lui-même la boucle (`detail::table_running_flux_kernel`, que satisfait `ErasedFluxKernel`), et `detail::run_flux_rows` sinon.

`run_flux_rows<dim, S, n_comp, output_n_comp>(kernel, rows, d, input, n_cells, output)` transforme `d` en `flux_direction<d>`, prépare l'entrée si le noyau le demande (voir {ref}`reference-flux-based-prepare`) et appelle `detail::apply_flux_rows`.
`apply_flux_rows` exécute sur chaque ligne la boucle de l'{ref}`exemple fil rouge <reference-flux-based-example>`, en sautant tout côté dont la cellule réceptrice vaut `no_flux_cell`.
Lorsque les deux modes valent `consecutive`, les cellules réceptrices avancent par pointeur ; sinon, leur indice est `receiving_cell[side] + flux_row_step(mode[side], ii)`.

(reference-flux-based-finer-level-tables)=

### Tables des flux aux niveaux plus fins

Lorsque `finer_level_flux()` ne vaut pas 0, une direction lit une autre table, dont la clé est `detail::FinerFluxRowsKey<S, dim, radius>`, `radius` étant le rayon du stencil de prédiction du maillage :

| Membre | Valeur |
| --- | --- |
| `interfaces` | la `FluxRowsKey` de la direction |
| `finer_level_flux` | `finer_level_flux()`, en complément à deux |

`detail::make_finer_flux_rows_key<radius>(d, stencil, include_boundary, finer_level_flux)` la construit, si bien que chaque réglage a sa propre table.
Ses entrées sont des `detail::FinerFluxRow<S>` : une `FluxRow<S>`, un `PoolRange box_rows` dans la réserve (pool) de la table (voir `tables/entry_table.hpp`) et le `delta_l` de ses interfaces.
Une ligne contient les lignes de boîte qu'elle lit, et rien de plus : `box_rows.count` est le `box_rows()` de la boîte de son `delta_l`, et vaut 0 pour une ligne qui lit son stencil.

| Ligne | Ce que lit la première interface | Ce que lit l'interface `ii` |
| --- | --- | --- |
| `delta_l` 0, ou valeurs copiées | les cellules du stencil `row.stencil`, `box_rows` vide | les cellules du stencil `ii` plus loin, comme une `FluxRow` |
| `delta_l` > 0, valeurs prédites | la première cellule de chaque ligne de la boîte grossière de `FinerLevelBox`, `cells_of(pool, box_rows)` ; `row.stencil` inutilisé, `no_flux_cell` | `box_shape()[0]` cellules consécutives à partir de chacune d'elles plus `ii` |

`cell_length` est la longueur de cellule du niveau de destination, et les facteurs de contribution sont `flux_h_factor(h_face, h_cell)` avec cette longueur, comme sur le parcours historique.

**Enregistrement.**
`FluxRowsKey::produce` et `FinerFluxRowsKey::produce` partagent `detail::record_flux_rows`, qui visite les interfaces comme décrit dans {ref}`reference-flux-based-recording` ; la première ne passe aucune boîte et un `finer_level_flux` nul.
`FinerFluxRowsKey::produce` construit la `FinerLevelBox` de chaque `delta_l` qu'atteint le maillage, de 1 à `detail::finer_level_max_delta(mesh, finer_level_flux)`, et aucune lorsque les valeurs sont copiées ; elle ouvre une étendue de la réserve pour chaque ligne qui lit une boîte (`emit.new_range()`, `emit.add()`).
Pour une interface du niveau $l$ (le côté fin d'un saut de niveau), l'enregistreur calcule `delta_l = finer_level_delta(l, finer_level_flux, max_level)` ; lorsqu'il ne vaut pas 0, il cherche la première cellule de chaque ligne de la boîte dans le maillage de référence du niveau $l$.
Une ligne couvre les interfaces d'un intervalle lorsque, en plus des cellules du stencil ou des cellules réceptrices, les `box_shape()[0] - 1` cellules qui suivent la dernière interface sont stockées consécutivement ; sinon, il émet une ligne par interface, dont chaque ligne de boîte doit encore être stockée consécutivement, faute de quoi `produce` lève `std::runtime_error("The flux table of a scheme needs a row of cells that is not stored consecutively.")`.
Les interfaces de bord ont un `delta_l` nul, puisque le parcours historique les calcule à leur niveau.

**Lecture.**
`apply_flux_tables` construit cette clé et les prédictions de la direction (`detail::finer_level_predictions<cfg>`, aucune pour des valeurs copiées), une fois par appel : la décision de repli et l'enregistrement ne construisent que des boîtes.
Elle appelle `detail::run_finer_flux_rows` avec les lignes et la réserve, qui transforme `d` en `flux_direction<d>` une fois par table et appelle `detail::apply_finer_flux_rows`.
Pour une ligne de `delta_l` nul, celle-ci appelle le noyau sur les cellules du stencil ; pour une ligne de valeurs copiées, elle l'appelle $2^{(\text{dim}-1)\,\delta_l}$ fois sur les cellules du stencil et somme les flux fins. Les deux sont un `detail::StencilFluxOf`, l'objet fonction de `apply_flux_rows`, dont le `Call` (`PreparingKernelCall`, `CopiedFineFluxesCall`) indique comment le noyau est appelé.
Pour une ligne de valeurs prédites, à chaque interface, `detail::PredictedFineFluxesOf` prédit les valeurs du stencil des interfaces fines avec `predict_fine_stencils`, appelle le noyau sur chacune et somme les flux fins dans leur ordre avec `evaluate_and_sum_fine_fluxes`, puis ajoute la somme aux cellules réceptrices.
Toutes les lignes ajoutent leurs contributions par `detail::add_row_fluxes`, la boucle de `apply_flux_rows`.
Les flux fins sont sommés et ajoutés dans l'ordre du parcours historique : sans OpenMP, un `FluxBasedScheme` donne le même résultat bit à bit avec et sans les tables, comme au niveau des interfaces.

Ce chemin n'a pas de passe `prepare` : le noyau est appelé via `call_flux_kernel`, qui prépare chaque valeur isolément, valeurs prédites comprises, comme sur le parcours historique (voir {ref}`reference-flux-based-prepare`).
Un noyau effacé est appelé par interface, et non via sa fonction de table.

(reference-flux-based-fallback)=

## Repli et rapport

Le choix des tables se fait pour chaque direction, à chaque appel, dans cet ordre :

```text
does the scheme ask for the tables?  (use_flux_tables(), false by default for FluxBasedScheme, true for FluxKernelScheme)
|
+-- no  -> legacy traversal, reason not_requested
|
+-- yes -> detail::flux_tables_fallback<cfg>(mesh, finer_level_flux(), d), first reason that applies:
           unsupported_fields         fields not in xtensor containers, or of different value types (compile time)
           parameter_field            cfg::has_parameter_field                                   (compile time)
           finer_level_flux           finer_level_flux() != 0 and no path computes it: an odd stencil size
                                      whose values are predicted (the legacy traversal throws too)
           stencil_too_large          cfg::stencil_size > mesh.cfg().max_stencil_size()
           prediction_beyond_ghosts   finer_level_flux() != 0 and the box of a prediction reaches beyond the
                                      ghost width: below -ghost_width or above ghost_width - 1 in d, beyond
                                      ghost_width on either side in another direction
           |
           then, for a FluxBasedScheme only:
           no_flux_function           cons_flux_function of d is not set
           non_conservative_flux      flux_function of d is set
           |
           +-- a reason -> legacy traversal, warning if warn_on_flux_tables_fallback()
           +-- none     -> flux tables
```

`stencil_too_large` ne s'observe que via `scheme(d, u)` : `scheme(u)` lève une exception avant d'atteindre la moindre direction.

```{warning}
Sur les tables de flux, un `FluxBasedScheme` appelle sa fonction de flux avec `data.cell_length` renseigné et `data.cells` construit par défaut.
Une fonction de flux qui lit les coordonnées, le niveau ou les indices de ses cellules obtient des valeurs fausses, sans que rien ne le détecte.
C'est pourquoi un `FluxBasedScheme` ne demande pas les tables par défaut ; ne les demandez que pour un flux qui ne lit que les valeurs du stencil et `data.cell_length`.
Un `FluxKernelScheme` n'est pas concerné : un noyau ne voit jamais les cellules.
```

**Directions périodiques.**
Une direction périodique s'exécute sur les tables : celles-ci enregistrent les interfaces à travers le bord périodique telles que le parcours historique les visite (voir {ref}`reference-flux-based-recording`).

### Rapport

`flux_tables_report(d)` renvoie le `FluxTablesReport` du dernier appel de la direction `d` :

| Membre | Signification |
| --- | --- |
| `requested` | `flux_tables_requested()` du schéma |
| `applicable` | aucune raison n'empêche les tables |
| `used` | `requested && applicable` : la direction s'est exécutée sur les tables |
| `reason` | `none` si elles sont utilisées ; la raison bloquante si elles sont demandées mais non applicables ; `not_requested` si elles ne sont pas demandées |

Trois rapports d'une direction :

```text
the tables are used        a non-conservative flux              the scheme does not ask
requested  = true          requested  = true                    requested  = false
applicable = true          applicable = false                   applicable = true
used       = true          used       = false                   used       = false
reason     = none          reason     = non_conservative_flux   reason     = not_requested
```

`not_requested` n'est ni une erreur ni un repli inattendu : c'est le comportement par défaut d'un `FluxBasedScheme`, et `applicable` indique tout de même si les tables auraient pu s'exécuter.
Avec `warn_on_flux_tables_fallback()`, une direction qui demande les tables et se replie affiche, la première fois puis de nouveau chaque fois que sa raison change :

```text
Warning: the scheme 'my_scheme' runs without flux tables in the direction 0: the flux of this direction is a non-conservative function.
```

Avec MPI, chaque rang conserve le rapport de son propre objet schéma, et chaque rang qui se replie affiche l'avertissement.

### Vérifier un schéma sur les tables

```c++
scheme.use_flux_tables();
scheme.warn_on_flux_tables_fallback();
auto with_tables = scheme(u);
for (std::size_t d = 0; d < dim; ++d)
{
    const auto& report = scheme.flux_tables_report(d);
    std::cout << d << ": " << report.used << ", " << samurai::to_string(report.reason) << "\n";
}
scheme.use_flux_tables(false);
auto legacy = scheme(u);
```

Comparez ensuite `with_tables` et `legacy` sur les cellules :

- sans OpenMP, un `FluxBasedScheme` dont le flux ne lit que les valeurs du stencil et `data.cell_length` donne le même résultat bit à bit ;
- avec OpenMP, le parcours historique ajoute les contributions d'une cellule dans un ordre qui lui est propre, et les deux résultats diffèrent d'erreurs d'arrondi ;
- un `FluxKernelScheme` et le même flux écrit sous forme de `std::function` ne concordent qu'aux erreurs d'arrondi près, car le compilateur peut contracter ou réordonner les opérations du noyau inliné ;
- un écart plus grand avec un `FluxBasedScheme` signale en général une fonction de flux qui lit `data.cells`.

(reference-flux-based-kernels)=

## Noyaux de flux

### Contrat

Un noyau de flux d'un schéma de dimension `dim`, dont le champ d'entrée a `n_comp` composantes de type `T`, dont le stencil a `S` cellules et dont le flux a `output_n_comp` composantes, est un type appelable sous la forme `kernel(direction, values, h, flux)` sur un noyau `const` :

| Argument | Type | Signification |
| --- | --- | --- |
| `direction` | `flux_direction<d>` | la direction de l'interface ; elle se convertit en `std::size_t`, donc le noyau peut prendre un `std::size_t` ou un `flux_direction<d>` avec `d` paramètre de template |
| `values` | `const std::array<const T*, S>&` | pour chaque cellule du stencil, dans l'ordre du stencil, un pointeur vers ses `n_comp` valeurs |
| `h` | `double` | la longueur des cellules sur lesquelles le flux est calculé |
| `flux` | `T*` | les `output_n_comp` composantes du flux dans le sens positif de la direction `d` ; le noyau les affecte toutes |

Les concepts de `flux_kernel.hpp` le vérifient :

| Concept ou trait | Vrai lorsque |
| --- | --- |
| `flux_kernel<Kernel, T, S, dim>` | `Kernel` est invocable comme ci-dessus avec `flux_direction<d>` pour tout `d < dim`, et a `prepare` dans toutes les directions ou dans aucune |
| `preparing_flux_kernel<Kernel, T, dim>` | `Kernel` a `prepare` dans toutes les directions |
| `detail::prepares_in_direction<Kernel, T, d>` | `kernel.prepare(flux_direction<d>{}, input, n_cells, buffer)` est valide |

Un noyau dont `prepare` n'est appelable que dans certaines directions n'est pas un noyau de flux : `make_flux_based_scheme` ne l'accepte pas, et `FluxKernelScheme` le refuse par un `static_assert`.

Le {doc}`guide pratique <../howto/fv_scheme>` écrit un noyau pas à pas ; `docs/source/howto/snippet/fv_scheme/fv_flux_kernel.cpp` est un exemple complet avec un noyau spécialisé pour chaque direction.

(reference-flux-based-prepare)=

### `prepare()`

Un noyau peut aussi avoir `void prepare(direction, input, n_cells, buffer) const`, avec `direction` prise de la même façon, `input` et `buffer` de type `const T*` et `T*`, et `n_cells` de type `std::size_t`.
Cette fonction écrit, pour chaque cellule stockée, les valeurs que le noyau lit à la place de l'entrée, par exemple les variables primitives tirées des variables conservatives.
Sur les tables, les données circulent ainsi :

```text
input    [cell 0: n_comp values][cell 1]...[cell n_cells - 1]     n_cells = cells and ghosts of the input
            |
            |  kernel.prepare(direction, input, n_cells, buffer), once per direction and call
            v
buffer   [cell 0: n_comp values][cell 1]...[cell n_cells - 1]     allocated uninitialised, n_cells * n_comp values
            |
            |  values[s] = buffer + (stencil[s] + ii) * n_comp
            v
kernel(direction, values, h, flux)  ->  output + (receiving_cell[side] + step) * output_n_comp
```

- La cellule `i` se trouve en `input + i * n_comp` et en `buffer + i * n_comp`.
- `n_cells` compte les cellules fantômes : le stencil d'une interface les lit, comme les cellules 8, 15 et 20 de l'exemple fil rouge.
- `run_flux_rows` alloue le tampon avec `std::make_unique_for_overwrite` : `prepare` doit écrire chaque valeur de chaque cellule, cellules fantômes comprises.
- Le tampon vit pendant toute la boucle sur les lignes de la table, et il est libéré ensuite.
- Le résultat pour une cellule ne doit dépendre que de cette cellule, puisque le chemin historique prépare les cellules une par une.

Là où le noyau est appelé hors de la boucle de table (le parcours historique, les tables avec flux aux niveaux plus fins, un noyau effacé appelé par interface), `detail::call_flux_kernel` prépare chaque cellule du stencil isolément, `prepare(direction, raw[s], 1, prepared[s])`, juste avant l'appel ; avec des flux aux niveaux plus fins, il prépare les valeurs prédites.
Ainsi, les tables préparent chaque cellule stockée une fois par direction, tandis que le parcours historique prépare chaque cellule du stencil à chaque interface à laquelle elle appartient, soit `S` fois par cellule et par direction pour un stencil en ligne.
Pour un `prepare` coûteux, comme une conversion en variables primitives, cela représente une grande part du gain des tables.

### Passerelles entre fonctions de flux et noyaux

| Classe | De | Vers | Utilisée par |
| --- | --- | --- | --- |
| `FunctionFluxKernel<cfg>` | une `cons_flux_func` (détenue par pointeur) | un noyau de flux | les tables de flux d'un `FluxBasedScheme` `NonLinear` |
| `KernelFluxFunction<cfg, Kernel, d>` | un noyau de flux, pour la direction `d` | un appelable de même signature que `flux_func` | le parcours historique d'un `FluxKernelScheme` |
| `make_cons_flux_function<cfg>(kernel, d)` | un noyau de flux | une `cons_flux_func` | `FluxKernelScheme::to_flux_based_scheme()` |

`FunctionFluxKernel` copie les valeurs pointées dans un `StencilValues<cfg>`, appelle la `std::function` et recopie le `FluxValue<cfg>` en sortie.
Le `StencilData` qu'il transmet a `cell_length` renseigné et `cells` construit par défaut (voir l'avertissement de {ref}`reference-flux-based-fallback`).
Son `StencilCells<cfg>` est `thread_local`, construit une fois par thread et non une fois par appel, et son `operator()` est `SAMURAI_ALWAYS_INLINE` ; il n'a pas d'autre état, il peut donc être appelé depuis plusieurs threads.

`KernelFluxFunction<cfg, Kernel, d>` copie les valeurs du stencil dans des tableaux, appelle `call_flux_kernel` avec `flux_direction<d>` et écrit le résultat comme flux conservatif du côté 0 et son opposé du côté 1, comme le fait `flux_function_as_conservative()`.

(reference-flux-based-compile-time-direction)=

### Où la direction devient une constante de compilation

`detail::with_flux_direction<dim>(d, f)` transforme le `d` connu à l'exécution en `flux_direction<d>` par une chaîne de `if` sur `d`, une seule fois, et appelle `f(flux_direction<d>{})`.

| Chemin | Où | Fréquence |
| --- | --- | --- |
| tables, noyau typé | `detail::run_flux_rows` | une fois par table, avant `prepare` et la boucle |
| tables, noyau effacé | la fonction de table de `ErasedFluxKernel`, qui appelle `run_flux_rows` | une fois par table, après l'appel indirect |
| tables avec flux aux niveaux plus fins, tout noyau | `detail::run_finer_flux_rows` | une fois par table |
| parcours historique, `FluxKernelScheme` | `Explicit<FluxKernelScheme>::apply`, qui construit un `KernelFluxFunction<cfg, Kernel, d>` | une fois par direction et par appel |
| `to_flux_based_scheme()` | `make_cons_flux_function`, qui capture le `flux_direction` dans sa lambda | une fois, à la conversion du schéma |
| noyau effacé appelé par interface | le constructeur de `ErasedFluxKernel`, une `point_function` par direction | une fois, à l'effacement du noyau |

Les fonctions de flux d'une `FluxDefinition` ne prennent pas de direction, et `FunctionFluxKernel` ignore celle qu'il reçoit.

(reference-flux-based-level-jumps)=

## Sauts de niveau

```{diagram}
:svg: figures/flux_based_level_jump.svg

Un saut de niveau dans la direction 1, sur un maillage 2D avec deux cellules grossières (niveau 1) sous quatre cellules fines (niveau 2). Les quatre interfaces fines forment une ligne de 4 interfaces. Le stencil de chacune lit une cellule fantôme au niveau 2 et une cellule fine ; le côté 0 donne le flux à la cellule grossière en dessous, le côté 1 à la cellule fine au-dessus.
```

Le flux d'un saut de niveau est calculé au niveau le plus fin, une fois par interface fine.
Sur la figure, d'après la table enregistrée :

| Membre | Valeur |
| --- | --- |
| `interface_count` | 4 |
| `stencil` | `{49, 57}` : la cellule fantôme sous la première interface fine, la cellule fine au-dessus |
| `receiving_cell` | `{23, 57}` |
| `contribution_factor` | `{1, 4}` : `flux_h_factor(0.25, 0.5)` pour la cellule grossière, `flux_h_factor(0.25, 0.25)` pour la cellule fine |
| `cell_length` | 0.25 |
| `mode` | `{coarse_even, consecutive}` |

Les cellules du stencil (les cellules fantômes 49 à 52 et les cellules fines 57 à 60) et les cellules réceptrices diffèrent du côté grossier : les cellules fantômes ne fournissent que des valeurs, et le flux va aux cellules grossières 23 et 24.
Deux interfaces fines partagent une cellule grossière, donc la cellule réceptrice du côté grossier avance d'une unité toutes les deux interfaces :

| `ii` | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| `consecutive`: `ii` | 0 | 1 | 2 | 3 |
| `coarse_even`: `ii >> 1` | 0 | 0 | 1 | 1 |
| `coarse_odd`: `(ii + 1) >> 1` | 0 | 1 | 1 | 2 |

`coarse_even` est le cas de la ligne de la figure : la suite d'interfaces fines commence sur le premier enfant d'une cellule grossière.
`coarse_odd` correspond à une suite qui commence sur le second enfant, de sorte que sa première interface est seule sur sa cellule grossière : cela se produit lorsque l'intervalle commence à un indice impair, par exemple au bord d'un sous-domaine MPI.
L'enregistreur choisit le mode d'après la parité du début de l'intervalle lorsque l'intervalle a plus d'une interface ; une ligne d'une seule interface est `consecutive` des deux côtés, comme la ligne 3 de l'exemple fil rouge.

**Une ligne par interface.**
Les formules de pas supposent que les cellules d'une suite sont stockées à des indices consécutifs.
Lorsque ce n'est pas le cas, par exemple parce que les cellules du stencil de l'intervalle se répartissent sur deux intervalles du maillage de référence, l'enregistreur émet à la place une ligne par interface.
Chacune de ces lignes a `interface_count = 1`, donc `ii` vaut toujours 0 et chaque indice lu est l'indice exact de sa cellule, tel qu'il a été enregistré : le résultat est le même, au prix d'une table plus grande et d'une boucle interne plus courte.

## MPI et déterminisme

Chaque rang évalue son propre maillage, dont les cellules fantômes ont été remplies à partir des sous-domaines voisins par la mise à jour des cellules fantômes.
Le parcours historique et l'enregistrement visitent les mêmes interfaces, avec les mêmes itérateurs d'interfaces, y compris celles entre une cellule du sous-domaine et une cellule d'un sous-domaine voisin, sur les niveaux de `flux_levels`.
Une table de flux est enregistrée sur chaque rang à partir de son propre maillage ; la {doc}`référence des tables d'entrées <entry_tables>` décrit ce que deviennent les tables d'un maillage lorsqu'il est reconstruit ou que ses voisins sont reçus de nouveau.
Le rapport et l'avertissement sont propres à chaque rang, comme décrit dans {ref}`reference-flux-based-fallback`.

| Chemin | Threads | Résultat |
| --- | --- | --- |
| `LinearHomogeneous` | `Run::Parallel` : tâches OpenMP sur les intervalles d'interfaces ; avec plus d'un thread, chaque intervalle accumule dans des vecteurs locaux, puis les ajoute à la sortie avec `omp atomic` | l'ordre des additions sur une cellule dépend des threads |
| `LinearHeterogeneous` | séquentiel | déterministe |
| `NonLinear`, parcours historique | `Run::Parallel` : tâches OpenMP sur les intervalles ; contributions intérieures ajoutées avec `omp atomic`, contributions de bord sans | l'ordre des additions sur une cellule dépend des threads |
| `NonLinear` et `FluxKernelScheme`, tables de flux | la boucle sur les lignes s'exécute sur le thread appelant | déterministe, identique quel que soit le nombre de threads |

Les lignes arrivent dans l'ordre du parcours historique, et chaque flux atteint ses cellules avec les mêmes facteurs.
Ainsi, sans OpenMP, un `FluxBasedScheme` dont le flux ne lit que les valeurs du stencil et `data.cell_length` donne le même résultat bit à bit avec et sans les tables.
Ce n'est pas le cas d'un flux qui lit `data.cells` : voir l'avertissement de {ref}`reference-flux-based-fallback`.

(reference-flux-based-costs)=

## Coûts et compromis

- **Le premier appel enregistre.** La première évaluation d'une direction sur un maillage parcourt les expressions ensemblistes, comme le parcours historique, et cherche les cellules de chaque suite dans le maillage de référence pour construire les lignes.
- **Les appels suivants réutilisent.** Tant que les cellules ne changent pas, chaque évaluation de même clé (une autre étape d'un pas de temps, un autre schéma de même stencil) lit les indices et les facteurs et ne parcourt aucune expression ensembliste.
- **L'adaptation et l'équilibrage de charge abandonnent les tables.** Le maillage les abandonne lorsque ses cellules changent ; le premier appel qui suit enregistre de nouveau. Un maillage adapté à chaque pas de temps paie un enregistrement par pas et par clé.
- **`SAMURAI_ENTRY_TABLES=0`** conserve le chemin des tables, mais enregistre une table à chaque appel et l'abandonne ensuite : le résultat est le même, mais le coût d'un enregistrement est payé à chaque fois.
- **Stockage.** Une table contient une `FluxRow<S>` par ligne, soit 72 octets pour `S = 2` et 88 pour `S = 4` ; une ligne couvre `interface_count` interfaces, donc la taille suit le nombre de lignes, qui est à peu près le nombre d'intervalles d'interfaces, et non le nombre d'interfaces. Une table avec flux aux niveaux plus fins contient une `FinerFluxRow<S>` par ligne, 128 octets pour `S = 6`, et, dans sa réserve, la première cellule de chaque ligne de la boîte de chaque ligne dont les valeurs sont prédites, soit `box_rows()` indices ; chaque réglage de `finer_level_flux()` a sa propre table.
- **Flux aux niveaux plus fins.** Les tables économisent le parcours et la recherche des lignes de boîte, que le parcours historique fait une fois par intervalle ; la prédiction et les $2^{(\text{dim}-1)\,\delta_l}$ flux fins de chaque interface sont calculés à chaque appel sur les deux chemins, et dominent lorsque `delta_l` est grand.
- **Un seul thread.** La boucle de table s'exécute sur le thread appelant, tandis que le parcours historique exécute des tâches OpenMP : avec plusieurs threads, le parcours historique peut être plus rapide.
- **`prepare`.** C'est un noyau qui prépare ses valeurs qui gagne le plus, puisque les tables préparent chaque cellule stockée une fois par direction au lieu de le faire à chaque interface (voir {ref}`reference-flux-based-prepare`).

(reference-flux-based-design)=

## Annexe : en-têtes

| En-tête | Rôle | Entités principales |
| --- | --- | --- |
| `flux_definition.hpp` | ce que fournit l'utilisateur : la configuration, le stencil et la fonction de flux de chaque direction | `FluxConfig`, `NormalFluxDefinitionBase`, `NormalFluxDefinition`, `FluxDefinition`, `StencilData`, `FluxValue`, `FluxValuePair`, `FluxStencilCoeffs` |
| `flux_h_factor.hpp` | le facteur qui transforme un flux en contribution à une cellule | `detail::flux_h_factor` |
| `flux_levels.hpp` | les niveaux sur lesquels se trouvent les interfaces d'un sous-domaine | `detail::FluxLevels`, `detail::flux_levels` |
| `conservative_flux_settings.hpp` | les réglages communs aux classes de schémas, et le rapport des tables de flux | `BoundaryFluxSettings`, `NonLinearFluxSettings`, `FluxTablesFallback`, `FluxTablesReport`, `copy_flux_settings` |
| `flux_based_scheme.hpp` | le template principal du schéma, sa base commune et sa fabrique | `FluxBasedScheme`, `FluxBasedSchemeBase`, `make_flux_based_scheme(flux_definition)`, `is_FluxBasedScheme` |
| `flux_based_scheme__lin_hom.hpp`, `flux_based_scheme__lin_het.hpp` | les familles linéaires : coefficients par interface | `FluxBasedScheme` pour `LinearHomogeneous` et `LinearHeterogeneous` |
| `flux_based_scheme__nonlin.hpp` | la famille non linéaire : le parcours historique, les flux aux niveaux plus fins, la jacobienne | `FluxBasedScheme` pour `NonLinear`, `detail::get_dest_level` |
| `finer_level_prediction.hpp` | la prédiction des valeurs du stencil des flux aux niveaux plus fins, partagée par le parcours historique et les tables de flux | `detail::FinerLevelBox`, `detail::FinerLevelPrediction`, `detail::FineStencilValues`, `detail::evaluate_and_sum_fine_fluxes`, `detail::PredictionMatrix1D`, `detail::prediction_matrix_1d`, `detail::finer_level_delta` |
| `explicit_flux_based_scheme__lin_hom.hpp`, `explicit_flux_based_scheme__lin_het.hpp`, `explicit_flux_based_scheme__nonlin.hpp` | l'application explicite de chaque famille | `Explicit<FluxBasedScheme<cfg, bdry_cfg>>` |
| `flux_rows.hpp` | les formats des tables de flux, leurs clés et leur accès | `detail::FluxRow`, `detail::ReceivingCellMode`, `detail::FluxRowsKey`, `detail::make_flux_rows_key`, `detail::FinerFluxRow`, `detail::FinerFluxRowsKey`, `detail::make_finer_flux_rows_key`, `detail::with_flux_rows` |
| `flux_rows_recorder.hpp` | l'enregistrement des tables de flux, inclus à la fin de `flux_rows.hpp` | `detail::record_flux_rows`, `detail::FluxRowsKey::produce`, `detail::FinerFluxRowsKey::produce` |
| `flux_kernel.hpp` | le contrat d'un noyau de flux et la boucle sur les lignes d'une table | `flux_direction`, `flux_kernel`, `preparing_flux_kernel`, `detail::run_flux_rows`, `detail::apply_flux_rows`, `detail::dispatch_flux_rows`, `detail::call_flux_kernel`, `detail::run_finer_flux_rows`, `detail::apply_finer_flux_rows` |
| `flux_function_kernel.hpp` | les passerelles entre fonctions de flux et noyaux de flux, et les conditions d'utilisation des tables | `FunctionFluxKernel`, `KernelFluxFunction`, `detail::flux_tables_fallback`, `detail::make_flux_tables_report`, `detail::apply_flux_tables`, `detail::finer_level_predictions` |
| `flux_kernel_scheme.hpp` | le schéma d'un noyau de flux et sa fabrique | `FluxKernelScheme`, `make_flux_based_scheme(kernel, flux_definition)`, `make_cons_flux_function` |
| `explicit_flux_kernel_scheme.hpp` | l'application explicite d'un schéma à noyau | `Explicit<FluxKernelScheme<cfg, bdry_cfg, Kernel>>` |
| `flux_kernel_algebra.hpp` | l'algèbre des schémas à noyau | `ScaledFluxKernel`, `SumFluxKernel`, `ErasedFluxKernel`, `erase_flux_kernel`, `operator*`, `operator+`, `operator-` |
| `algebraic_operators.hpp` | l'algèbre de `FluxBasedScheme` | `operator*`, `operator+`, `operator-` |

Les utilisateurs incluent `samurai/schemes/fv.hpp`, qui inclut les trois en-têtes `explicit_flux_based_scheme__*.hpp`, `explicit_flux_kernel_scheme.hpp`, `flux_kernel_scheme.hpp` et `flux_kernel_algebra.hpp` ; `algebraic_operators.hpp` est inclus via `schemes/fv/scheme_operators.hpp`.
Les schémas fournis de `schemes/fv/operators/` n'incluent que l'en-tête de schéma de leur famille, et l'assemblage PETSc (`petsc/fv/flux_based_scheme_assembly.hpp`) inclut `flux_based_scheme.hpp`.

Ces en-têtes dépendent des en-têtes suivants, situés hors du répertoire :

| En-tête | Utilisé pour |
| --- | --- |
| `schemes/fv/FV_scheme.hpp` | `FVScheme`, la base de tout schéma : nom, conditions aux limites, mise à jour des cellules fantômes, `scheme(u)` |
| `schemes/fv/explicit_FV_scheme.hpp`, `schemes/explicit_scheme.hpp` | `ExplicitFVScheme`, la base de tout `Explicit<...>`, et `make_explicit` |
| `interface.hpp` | les itérateurs d'interfaces : `for_each_interior_interface__same_level`, `__level_jump_direction`, `__level_jump_opposite_direction`, `for_each_boundary_interface__direction`, `__opposite_direction` |
| `tables/entry_table.hpp` | le magasin du maillage qui conserve les tables de flux (voir {doc}`entry_tables`) |
| `schemes/fv/scaled_scheme_name.hpp` | `detail::scaled_scheme_name`, le nom de `scalar * scheme` |

### Vocabulaire

Interface
: La face entre deux cellules, dans une direction. Une interface intérieure a une cellule de chaque côté ; une interface de bord a une cellule d'un côté et l'extérieur du domaine de l'autre.

Côté
: Le côté 0 d'une interface est la cellule qui la précède dans la direction `d`, le côté 1 la cellule qui la suit (voir {ref}`reference-flux-based-equation`).

Stencil de calcul
: Les `stencil_size` cellules que lit le flux d'une interface, données par `NormalFluxDefinitionBase::stencil`. Ses cellules `stencil_size / 2 - 1` et `stencil_size / 2` sont les deux cellules de l'interface au niveau du calcul ; à un saut de niveau, l'une d'elles au moins est une cellule fantôme.

Famille
: Le type de schéma, `cfg::scheme_type` : `LinearHomogeneous`, `LinearHeterogeneous` ou `NonLinear`. Chaque famille a sa propre spécialisation de `FluxBasedScheme` et de son `Explicit`.

Parcours historique
: L'évaluation d'une direction qui parcourt les expressions ensemblistes des interfaces à chaque appel, au moyen des itérateurs d'interfaces de `interface.hpp`. Toutes les familles en ont un.

Table de flux, ligne de flux
: Les interfaces d'une direction d'un maillage, enregistrées une fois par clé sous forme de suites d'interfaces consécutives données par des indices de stockage (`detail::FluxRow`). Une table de flux est une table d'entrées du maillage. Seuls les schémas conservatifs non linéaires les lisent.

Noyau de flux
: Le flux d'une interface sous forme de foncteur dont le type est connu à la compilation, appelé sur des pointeurs vers les valeurs des cellules du stencil. C'est le flux d'un `FluxKernelScheme`.

Repli
: Le cas d'une direction qui demande les tables de flux et exécute à la place le parcours historique, pour l'une des raisons de `FluxTablesFallback`.

(reference-flux-based-definition)=

## Annexe : définition du flux

`FluxConfig<scheme_type, stencil_size, output_field_t, input_field_t, parameter_field_t>` porte la configuration statique d'un schéma ; la {doc}`référence des schémas de volumes finis <finite_volume_schemes>` en liste les membres.

`FluxDefinition<cfg>` contient une `NormalFluxDefinition<cfg>` par direction cartésienne positive, lue et écrite sous la forme `flux_definition[d]`.
Chacune hérite `direction` (un `DirectionVector<dim>`) et `stencil` (un `StencilAnalyzer<stencil_size, dim>`) de `NormalFluxDefinitionBase<cfg>`.
Le constructeur fixe, dans chaque direction `d`, le vecteur unitaire selon `d` et le stencil en ligne selon `d` dont le premier décalage est `-static_cast<int>(stencil_size) / 2 + 1` : `{0, 1}` pour 2 cellules, `{-1, 0, 1, 2}` pour 4, `{-2, ..., 3}` pour 6.
`FluxDefinition(flux)` fixe en outre la même `cons_flux_function` dans toutes les directions.

Les membres de `NormalFluxDefinition<cfg>` dépendent de la famille :

| Famille | Membres | Signature de la fonction de flux |
| --- | --- | --- |
| `LinearHomogeneous` | `cons_flux_function` | `void(FluxStencilCoeffs<cfg>&, double h)` |
| `LinearHeterogeneous` | `cons_flux_function` | `void(FluxStencilCoeffs<cfg>&, const StencilData<cfg>&)` |
| `NonLinear` | `cons_flux_function`, `flux_function`, `cons_jacobian_function`, `jacobian_function` | `void(FluxValue<cfg>&, const StencilData<cfg>&, const StencilValues<cfg>&)` pour `cons_flux_function` ; `FluxValuePair<cfg>&` à la place de `FluxValue<cfg>&` pour `flux_function` |

Ce sont toutes des `std::function`.
Une définition `NonLinear` dont `flux_function` est renseignée est non conservative : la fonction de flux donne elle-même la contribution au côté 0 et au côté 1, et la direction ne s'exécute jamais sur les tables.
`flux_function_as_conservative()` construit une `flux_func` qui appelle `cons_flux_function` et pose `fluxes[1] = -fluxes[0]`, et `jacobian_function_as_conservative()` fait de même pour la jacobienne.

`StencilData<cfg>` est ce que reçoit une fonction de flux en plus des valeurs : `cells`, une référence vers le `StencilCells<cfg>` du stencil de calcul (construit par défaut sur les tables), et `cell_length`, la longueur des cellules sur lesquelles le flux est calculé.

(reference-flux-based-schemes)=

## Annexe : classes de schémas et réglages

### `FluxBasedScheme`

`FluxBasedScheme<cfg, bdry_cfg, check>` est vide dans son template principal ; une spécialisation partielle par famille dérive de `FluxBasedSchemeBase<cfg, bdry_cfg>`.
`FluxBasedSchemeBase` dérive de `FVScheme<FluxBasedScheme<cfg, bdry_cfg>, cfg, bdry_cfg>`, qui fournit le nom, les conditions aux limites, le champ de paramètres et l'application `scheme(u)`, et de `BoundaryFluxSettings`.
Elle contient la `FluxDefinition<cfg>` (une copie, si bien que le schéma peut survivre à la définition à partir de laquelle il a été construit) et fournit :

- `flux_definition()`, const et non const ;
- `h_factor(h_face, h_cell)`, statique, qui délègue à `detail::flux_h_factor` ;
- `for_each_interior_interface_group<run_type, get_type, include_periodic>(d, mesh, [min_level, max_level,] on_group)`, qui appelle `on_group(h_face, left_factor, right_factor, for_each_interface)` pour les interfaces d'un même niveau, puis pour les sauts de niveau avec la cellule grossière du côté 0, puis du côté 1, niveau par niveau ; les familles linéaires et l'assemblage non linéaire visitent leurs interfaces par son intermédiaire ;
- `for_each_interior_interface_and_coeffs(field, apply_coeffs)`, qui appelle la surcharge de la classe dérivée pour chaque direction.

Ce qu'ajoute chaque spécialisation :

| Famille | Réglages | Application explicite | Assemblage implicite |
| --- | --- | --- | --- |
| `LinearHomogeneous` | `BoundaryFluxSettings` | coefficients calculés une fois par groupe d'interfaces | `for_each_interior_interface_and_coeffs`, `for_each_boundary_interface_and_coeffs` |
| `LinearHeterogeneous` | `BoundaryFluxSettings` | coefficients calculés par interface, cellule par cellule (`Get::Cells`) | de même |
| `NonLinear` | `BoundaryFluxSettings`, `NonLinearFluxSettings` | parcours historique (`for_each_interior_interface_with`, `for_each_boundary_interface_with`) ou tables de flux | de même, à partir de la fonction jacobienne |

La spécialisation `NonLinear` a aussi :

- `applied_flux_function(d)` : `flux_function` si elle est renseignée, sinon `flux_function_as_conservative()`, vide si aucune des deux ne l'est ;
- `for_each_interior_interface(d, field, apply_contrib)` et `for_each_boundary_interface(d, field, apply_contrib)`, qui appellent les versions `_with` ci-dessous avec `applied_flux_function(d)` et ne font rien lorsqu'elle est vide ;
- `for_each_interior_interface_with<run_type, enable_finer_level_flux>(d, field, flux_function, apply_contrib)` et `for_each_boundary_interface_with<...>(...)`, le parcours historique avec, comme fonction de flux, tout appelable de même signature que `flux_func`, ce qui permet à un schéma à noyau d'appeler son noyau sans `std::function` ;
- `flux_value_cmpnent(flux_value, i)`, la composante `i` d'une valeur de flux, ou la valeur elle-même pour un champ de sortie scalaire.

`is_FluxBasedScheme_v<Scheme>` est vrai pour `FluxBasedScheme` et les classes qui en dérivent ; il sélectionne l'`Assembly` PETSc des schémas à flux.

### `FluxKernelScheme`

`FluxKernelScheme<cfg, bdry_cfg, Kernel>` est un schéma conservatif non linéaire dont le flux est un noyau de flux de type `Kernel` (voir {ref}`reference-flux-based-kernels`).
C'est une classe à part entière, et non une spécialisation de `FluxBasedScheme` : elle dérive de `FVScheme<FluxKernelScheme<...>, cfg, bdry_cfg>`, de `BoundaryFluxSettings` et de `NonLinearFluxSettings`, et contient le noyau ainsi qu'une `FluxDefinition<cfg>` dont elle lit `direction` et `stencil` et dont elle ignore les fonctions de flux.

Ses `static_assert` exigent `cfg::scheme_type == SchemeType::NonLinear`, un type `Kernel` qui satisfait `flux_kernel`, des champs stockés dans des conteneurs xtensor d'un même type de valeur (`detail::flux_tables_supported<cfg>()`), et l'absence de champ de paramètres.

| Membre | Effet |
| --- | --- |
| `kernel()` | le noyau |
| `flux_definition()` | la direction et le stencil de chaque direction |
| `to_flux_based_scheme()` | un `FluxBasedScheme` de même géométrie et de mêmes réglages, dont la `cons_flux_function` appelle le noyau via une `std::function` (`make_cons_flux_function`) ; le schéma lui-même ne l'utilise jamais |
| `copy_settings_from(other)` | `copy_flux_settings(*this, other)` depuis un schéma ayant un autre noyau |

Il n'a ni jacobienne ni `Assembly` : il ne s'applique qu'explicitement ; pour l'assembler, convertissez-le avec `to_flux_based_scheme()` et fournissez une fonction jacobienne.

### Réglages

`BoundaryFluxSettings` contient un seul indicateur, `include_boundary_fluxes()`, `true` par défaut : il indique si les interfaces de bord du domaine contribuent.

`NonLinearFluxSettings<dim, stencil_size>` contient les réglages des schémas conservatifs non linéaires, `FluxBasedScheme` et `FluxKernelScheme` :

| Membre | Effet |
| --- | --- |
| `use_flux_tables(bool use = true)`, `flux_tables_requested()` | demande les tables de flux ; `false` par défaut pour un `FluxBasedScheme`, `true` pour un `FluxKernelScheme`. **Pour un `FluxBasedScheme`, la fonction de flux reçoit alors un `data.cells` construit par défaut, et rien ne détecte une fonction qui le lit** (voir l'avertissement de {ref}`reference-flux-based-fallback`) |
| `finer_level_flux()`, const et non const | le niveau auquel les flux sont calculés : `0` au niveau de l'interface, `k > 0` à `k` niveaux plus fin (au plus le niveau maximal du maillage), `-1` au niveau maximal ; part de `args::finer_level_flux`, l'option `--finer-level-flux` ; une valeur différente de `0` lit les tables de {ref}`reference-flux-based-finer-level-tables`, ou envoie la direction vers le parcours historique (raisons `finer_level_flux` et `prediction_beyond_ghosts`) |
| `enable_finer_level_flux()` | `finer_level_flux() != 0` |
| `enable_max_level_flux(bool)`, `enable_max_level_flux()` | fixe `finer_level_flux()` à `-1` ou à `0`, et teste s'il vaut `-1` ; le mutateur affiche l'avertissement des grands stencils (voir {ref}`reference-flux-based-errors`) |
| `flux_tables_report(d)` | le `FluxTablesReport` du dernier appel de la direction `d`, sur ce rang |
| `warn_on_flux_tables_fallback(bool warn = true)`, `warns_on_flux_tables_fallback()` | affiche la raison d'un repli sur la sortie d'erreur standard |
| `record_flux_tables_report(d, report, name)` | appelé par l'application explicite de chaque direction : stocke le rapport, et affiche l'avertissement la première fois qu'une direction se replie, puis de nouveau lorsque sa raison change |
| `copy_nonlinear_settings_from(other)` | reprend `finer_level_flux`, la demande des tables et l'indicateur d'avertissement d'un autre schéma |

`copy_flux_settings(destination, source)` copie le nom, `is_symmetric`, `is_spd`, `include_boundary_fluxes` et les réglages ci-dessus entre deux schémas de l'une ou l'autre classe, dans un sens comme dans l'autre ; elle ne copie ni les conditions aux limites ni la définition du flux.

### Fabriques

| Fonction | En-tête | Renvoie |
| --- | --- | --- |
| `make_flux_based_scheme(const FluxDefinition<cfg>&)` | `flux_based_scheme.hpp` | `FluxBasedScheme<cfg, BoundaryConfigFV<cfg::stencil_size / 2>>` |
| `make_flux_based_scheme<cfg>(const Kernel&, const FluxDefinition<cfg>& = FluxDefinition<cfg>())` | `flux_kernel_scheme.hpp` | `FluxKernelScheme<cfg, BoundaryConfigFV<cfg::stencil_size / 2>, Kernel>` ; ne participe à la résolution de surcharge que pour un `cfg` `NonLinear` et un `Kernel` qui satisfait `flux_kernel` |
| `erase_flux_kernel(scheme)` | `flux_kernel_algebra.hpp` | le même schéma avec un `ErasedFluxKernel` |

`make_divergence(flux_definition)`, dans `schemes/fv/operators/flux_divergence.hpp`, appelle la première.

(reference-flux-based-algebra)=

## Annexe : algèbre

### Schémas à noyau

`flux_kernel_algebra.hpp` construit un nouveau `FluxKernelScheme` autour d'un nouveau noyau, avec la définition du flux et les réglages de l'opérande (`copy_settings_from`) :

| Expression | Noyau | Nom | Symétrie |
| --- | --- | --- | --- |
| `scalar * scheme` | `ScaledFluxKernel<Kernel, output_n_comp>` : le noyau, puis chaque composante multipliée par `scalar` ; transmet `prepare` dans les directions où le noyau l'a | `detail::scaled_scheme_name(scalar, name)` : `"2 * name"` pour un entier, `"2.5e+00 * name"` sinon | `is_spd` conservé sauf si `scalar` vaut 0 |
| `-scheme` | `(-1) * scheme` | `"-1 * name"` | de même |
| `scheme1 + scheme2` | `SumFluxKernel<Kernel1, Kernel2, output_n_comp>` : les deux noyaux sur les mêmes valeurs, sommés | `"name1 + name2"` | `is_symmetric` et `is_spd` si les deux le sont |
| `erase_flux_kernel(scheme)` | `ErasedFluxKernel<dim, S, n_comp, output_n_comp, T>` | inchangé | inchangée |

Les noyaux multipliés et sommés transmettent leur direction telle qu'ils la reçoivent, de sorte qu'un noyau spécialisé pour chaque direction le reste.

Restrictions de `scheme1 + scheme2` :

- les deux schémas ont les mêmes `cfg` et `bdry_cfg` ;
- aucun des deux noyaux ne prépare ses valeurs (`static_assert`), car il leur faudrait chacun un tampon ;
- les deux schémas ont la même direction et le même stencil dans chaque direction (`detail::check_same_flux_geometry`, qui compare les décalages des stencils via `make_flux_rows_key`), ainsi que les mêmes `include_boundary_fluxes()` et `finer_level_flux()` (`detail::check_same_flux_settings`) ; sinon, l'opérateur lève `std::invalid_argument`, puisque la somme lit les cellules d'un seul stencil et n'a qu'une valeur pour chaque réglage.

`ErasedFluxKernel` masque le type d'un noyau derrière deux sortes de `std::function` :

- une fonction de table, qui exécute `run_flux_rows` avec le noyau typé : `dispatch_flux_rows` l'appelle via `run`, si bien qu'une table coûte un appel indirect et que la boucle garde le noyau inliné ;
- une fonction ponctuelle par direction, construite avec son `flux_direction`, que `operator()` appelle pour une interface, en préparant lui-même les valeurs avec `call_flux_kernel`.

`ErasedFluxKernel` n'a pas de `prepare` : le noyau typé qu'il contient prépare ses valeurs sur les deux chemins.
`ScaledFluxKernel` et `SumFluxKernel` n'ont pas de `run`, donc la boucle de table de `scalar * erase_flux_kernel(s)`, ou d'une somme comportant un noyau effacé, appelle le noyau effacé par interface via sa fonction ponctuelle et prépare les valeurs cellule par cellule : effacez le noyau après l'avoir composé.

### Schémas construits à partir d'une définition de flux

`algebraic_operators.hpp` combine les fonctions de flux de deux `FluxBasedScheme` de mêmes `cfg` et `bdry_cfg`, direction par direction :

| Expression | Effet |
| --- | --- |
| `scalar * scheme` | une copie du schéma dont les fonctions de flux (et, pour `NonLinear`, les fonctions jacobiennes) multiplient leur résultat par `scalar` ; avec `scalar == 1`, les fonctions sont conservées telles quelles ; le nom vient de `detail::scaled_scheme_name` |
| `-scheme` | `(-1) * scheme` |
| `scheme1 + scheme2` | familles linéaires : une copie de `scheme1` dont la fonction de flux appelle les deux et additionne les résultats, nommée `"name1 + name2"` ; `NonLinear` : ne compile pas, voir ci-dessous |

`scheme1 + scheme2` ne compile pas pour deux `FluxBasedScheme` `NonLinear` de même configuration : `operator+` affecte `cons_flux_function`, `flux_function`, `cons_jacobian_function` et `jacobian_function` sur le schéma au lieu de sa définition de flux.
Additionnez-les avec `make_operator_sum`, ou écrivez-les comme des schémas à noyau.

La copie conserve les réglages de l'opérande, y compris `use_flux_tables()` et `finer_level_flux()`.
Deux schémas de configurations différentes, ou un schéma à flux et un schéma par cellule, s'additionnent avec `make_operator_sum` de `schemes/fv/scheme_operators.hpp`, dont l'`Explicit` applique chaque schéma tour à tour ; un `FluxKernelScheme` peut être l'un de ses termes.

(reference-flux-based-assembly)=

## Annexe : assemblage implicite

L'`Assembly` PETSc d'un `FluxBasedScheme` (`petsc/fv/flux_based_scheme_assembly.hpp`) lit le schéma à travers deux membres de chaque famille, qui visitent les interfaces avec les itérateurs historiques et jamais avec les tables de flux :

| Membre | Familles linéaires | `NonLinear` |
| --- | --- | --- |
| `for_each_interior_interface_and_coeffs(field, apply_coeffs)` | `apply_coeffs(interface_cells, stencil_cells, left_coeffs, right_coeffs)` avec les coefficients de la fonction de flux multipliés par les facteurs | de même avec la jacobienne de `jacobian_function`, ou de `cons_jacobian_function` via `jacobian_function_as_conservative()` ; lève `std::runtime_error` lorsqu'il n'y a ni l'une ni l'autre |
| `for_each_boundary_interface_and_coeffs(field, apply_coeffs)` | `apply_coeffs(cell, stencil_cells, coeffs)` | de même |

La version `NonLinear` de `for_each_interior_interface_and_coeffs` visite les niveaux de `cells.min_level()` à `cells.max_level()` du maillage, les versions linéaires les niveaux de `FluxBasedSchemeBase::for_each_interior_interface_group`.
L'assemblage l'appelle avec `include_periodic = false`.
Un `FluxKernelScheme` n'a pas d'`Assembly`.

(reference-flux-based-errors)=

## Annexe : erreurs

| Situation | Comportement |
| --- | --- |
| `cfg::stencil_size` supérieur à `max_stencil_size()` du maillage, via `scheme(u)` ou `scheme.apply(output, u)` | `std::invalid_argument`, voir la {doc}`référence des schémas de volumes finis <finite_volume_schemes>` |
| flux aux niveaux plus fins sur un schéma `NonLinear` de taille de stencil impaire, sauf si le rayon du stencil de prédiction est nul et que le stencil a au plus 4 cellules | `std::runtime_error` qui nomme le schéma et sa taille de stencil |
| une table de flux qui a besoin d'une cellule absente du maillage de référence | `std::runtime_error("The flux table of a scheme needs a cell that is not in the mesh.")` |
| une table de flux avec flux aux niveaux plus fins dont une interface lit une ligne de sa boîte qui n'est pas stockée consécutivement | `std::runtime_error("The flux table of a scheme needs a row of cells that is not stored consecutively.")` |
| un noyau non appelable dans toutes les directions, ou qui n'a `prepare` que dans certaines directions | `make_flux_based_scheme(kernel)` n'est pas viable ; `FluxKernelScheme` échoue sur un `static_assert` |
| un `FluxKernelScheme` avec un champ de paramètres, ou avec des champs hors des conteneurs xtensor | `static_assert` |
| `scheme1 + scheme2` de deux schémas à noyau dont un noyau prépare ses valeurs | `static_assert` |
| `scheme1 + scheme2` de deux schémas à noyau qui diffèrent par une direction, un stencil, `include_boundary_fluxes()` ou `finer_level_flux()` | `std::invalid_argument` |
| `scheme1 + scheme2` de deux `FluxBasedScheme` `NonLinear` | erreur de compilation |
| la jacobienne d'un schéma `NonLinear` sans fonction jacobienne, à l'assemblage | `std::runtime_error`, voir la {doc}`référence des schémas de volumes finis <finite_volume_schemes>` |
| un stencil de plus de 4 cellules en 2D ou en 3D avec des flux aux niveaux plus fins et sans `--refine-boundary` | un avertissement, affiché par `make_flux_based_scheme(flux_definition)` et par `enable_max_level_flux(true)` |
| une direction qui demande les tables et se replie, avec `warn_on_flux_tables_fallback()` | un avertissement sur la sortie d'erreur standard, une fois par direction et par raison, sur chaque rang |
| un `FluxBasedScheme` sur les tables dont la fonction de flux lit `data.cells` | aucun : valeurs fausses, non détectées |

(reference-flux-based-tests)=

## Annexe : tests

| Fichier | Ce qu'il vérifie |
| --- | --- |
| `tests/test_flux_tables.cpp` | les tables de flux contre le parcours historique sur des maillages avec sauts de niveau dans les deux orientations et les deux directions, des bords, un domaine troué, un stencil de 4 cellules, la 3D, et des directions périodiques en 1D, 2D et 3D sur des maillages uniformes et sur des maillages avec sauts de niveau à travers le bord périodique ; `flux_row_step` ; la clé ; les conditions d'utilisation ; les tables conservées par le maillage ; la décision par direction et le rapport |
| `tests/test_flux_tables_bc.cpp` | les tables, avec une `std::function` et avec un noyau, contre le parcours historique, sur un champ vectoriel avec conditions de Dirichlet et de Neumann sur un maillage adapté, avec et sans les flux de bord |
| `tests/test_flux_kernel_scheme.cpp` | les schémas à noyau contre le même flux sous forme de `std::function` ; l'algèbre, `make_operator_sum` et l'effacement de type ; `prepare` ; la direction connue à la compilation ; les replis, le rapport et l'avertissement ; les réglages partagés avec `FluxBasedScheme` ; les flux au niveau maximal ; les restrictions d'une somme |
| `tests/test_flux_tables_finer_level.cpp`, `_3d.cpp`, `_weno5.cpp` | les tables avec flux aux niveaux plus fins contre le parcours historique, au niveau maximal et à un nombre fixe de niveaux plus fin, en 1D, 2D et 3D, sur des champs scalaires et vectoriels, avec des sauts de niveau, des directions périodiques avec sauts de niveau à travers le bord périodique, un domaine troué et WENO5 avec conditions de Dirichlet ; un noyau qui prépare ses valeurs ; des valeurs copiées, stencils impairs compris ; un maillage uniforme, où toutes les lignes ont un `delta_l` nul ; la clé, les lignes de boîte que chaque ligne contient dans la réserve, la géométrie des boîtes, les prédictions construites une fois par évaluation, le rapport et ses raisons, les tables conservées par le maillage |
| `tests/test_flux_based_nonlin.cpp` | des schémas `NonLinear` de taille de stencil impaire, et les flux au niveau maximal |
| `tests/test_flux_based_nonlin_prediction.cpp`, `_3d.cpp` | les valeurs du stencil que le parcours historique prédit pour les flux aux niveaux plus fins, contre `portion` (code partagé dans `tests/flux_based_nonlin_prediction.hpp`) |
| `tests/mpi/test_flux_tables_periodic.cpp` | les tables de flux contre le parcours historique dans des directions périodiques avec des voisins MPI, sur 2, 3 et 4 processus, en 2D et en 3D |
| `tests/flux_table_test_utils.hpp` | ce que partagent les tests : un flux non linéaire sous forme de fonction et de noyau, les maillages avec sauts de niveau, périodiques ou non, `expect_same_as_legacy` |
| `benchmark/benchmark_flux_tables_finer_level.cpp` | la taille et le temps d'enregistrement des tables avec flux aux niveaux plus fins d'un maillage 3D, pour un stencil de 6 cellules et des rayons de prédiction de 0 à 2 ; une évaluation avec un noyau ou une `std::function`, depuis les tables ou le parcours, pour `finer_level_flux()` égal à 0, 1 et -1 ; les lignes de `delta_l` nul contre les lignes simples sur un maillage uniforme |

La comparaison des tables avec le parcours historique se fait bit à bit sans OpenMP et à une tolérance d'arrondi près avec OpenMP (`expect_same_as_legacy`) ; la comparaison d'un noyau avec une `std::function` se fait à une tolérance relative près.

(reference-flux-based-limits)=

## Annexe : limites connues

Chaque limite est aussi signalée là où la fonctionnalité concernée est décrite.

- **Schémas conservatifs non linéaires seulement.** Les familles linéaires et les fonctions de flux non conservatives exécutent toujours le parcours historique, de même que les flux aux niveaux plus fins avec un stencil impair dont les valeurs sont prédites ou avec une boîte de prédiction qui dépasse les cellules fantômes ({ref}`reference-flux-based-fallback`).
- **Cellules vides avec une `std::function`.** Un `FluxBasedScheme` qui demande les tables appelle sa fonction de flux avec un `data.cells` construit par défaut ; rien ne détecte une fonction de flux qui le lit ({ref}`reference-flux-based-fallback`).
- **Un seul thread sur les tables.** La boucle de table n'utilise pas OpenMP ({ref}`reference-flux-based-costs`).
- **Algèbre autour d'un noyau effacé.** Un noyau effacé, une fois composé, est appelé par interface ; effacez après avoir composé ({ref}`reference-flux-based-algebra`).
- **Somme de deux `FluxBasedScheme` non linéaires de même configuration.** Elle ne compile pas ({ref}`reference-flux-based-algebra`).
- **Pas d'assemblage implicite pour un noyau.** Un `FluxKernelScheme` n'a pas de jacobienne ({ref}`reference-flux-based-schemes`).
- **L'adaptateur historique est reconstruit à chaque appel.** Il appartient à l'`Explicit` que `scheme(u)` construit à chaque appel ({ref}`reference-flux-based-evaluation`).
