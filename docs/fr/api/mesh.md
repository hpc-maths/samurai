# Maillages et tableaux de cellules

Cette page documente les maillages de {{ project }} et les collections de cellules qui les composent.
`samurai::UniformMesh` contient les cellules d'un seul niveau.
Le maillage multirésolution `samurai::MRMesh` et le maillage AMR `samurai::amr::Mesh` contiennent des cellules comprises entre un niveau minimal et un niveau maximal ; ils sont décrits par un `samurai::mesh_config` et construits par `samurai::mra::make_mesh` et `samurai::amr::make_mesh`.
Chaque maillage stocke un `samurai::CellArray` (un `samurai::LevelCellArray` par niveau) par identifiant de maillage (mesh id) ; `samurai::CellList` est la collection modifiable que vous remplissez avant de la figer en un tableau de cellules (cell array).
Pour savoir comment construire chaque type de maillage, consultez le {doc}`guide pratique sur les maillages <../howto/mesh>`.

## Configuration du maillage

`samurai::mesh_config` décrit un maillage multirésolution ou AMR : la dimension et le rayon du stencil de prédiction en arguments template, puis les niveaux, le rayon du stencil, la largeur de graduation et la périodicité au moyen de mutateurs chaînés.
`make_mesh` appelle `parse_args()` sur sa copie de la configuration : les options de la ligne de commande remplacent donc les valeurs fixées dans le code, sauf si `disable_args_parse()` a été appelé.

```{doxygenclass} samurai::mesh_config
:members:
:undoc-members:
```

## Maillage uniforme

`samurai::UniformMesh` recouvre une boîte avec les cellules d'un seul niveau.
Sa configuration est `samurai::UniformConfig`, dont le second argument template est la largeur de fantômes.
Ses identifiants de maillage sont `cells` et `cells_and_ghosts` ; `reference` vaut `cells_and_ghosts`.

```{doxygenstruct} samurai::UniformConfig
:members:
:undoc-members:
```

```{doxygenenum} samurai::UniformMeshId
```

```{doxygenclass} samurai::UniformMesh
:members: UniformMesh, nb_cells, operator[], get_interval, get_index, origin_point, set_origin_point, scaling_factor, set_scaling_factor, cell_length, cfg, to_stream
:undoc-members:
```

## Maillage multirésolution

`samurai::mra::make_mesh` construit un `samurai::MRMesh` à partir d'une boîte, d'un `samurai::DomainBuilder`, d'une liste de cellules (cell list) ou d'un tableau de cellules, et d'un `samurai::mesh_config`.
Elle fixe le niveau de départ au niveau maximal : la multirésolution a besoin de la solution sur le niveau le plus fin avant de pouvoir déraffiner le maillage.
`samurai::mra::make_empty_mesh` construit un maillage sans cellules qui conserve la configuration, à remplir ensuite par affectation ou par `samurai::load`.

```{doxygenfunction} samurai::mra::make_mesh(const samurai::Box<double, mesh_config_t::dim> &b, const mesh_config_t &cfg)
```

```{doxygenfunction} samurai::mra::make_mesh(const samurai::DomainBuilder<mesh_config_t::dim> &domain_builder, const mesh_config_t &cfg)
```

```{doxygenfunction} samurai::mra::make_empty_mesh
```

Les identifiants de maillage de `samurai::MRMesh` sont énumérés par `samurai::MRMeshId`.
L'identifiant `reference`, sur lequel les champs sont dimensionnés, contient toutes les cellules du maillage.

```{doxygenenum} samurai::MRMeshId
```

Les constructeurs qui prennent `min_level` et `max_level` au lieu d'un `samurai::mesh_config` sont dépréciés.

```{doxygenclass} samurai::MRMesh
:members: MRMesh
:undoc-members:
```

## Maillage AMR

`samurai::amr::make_mesh` construit un `samurai::amr::Mesh` à partir d'une boîte, d'une liste de cellules ou d'un tableau de cellules, et d'un `samurai::mesh_config`.
Les cellules sont initialement placées au niveau de départ de la configuration, qui est le niveau maximal lorsque `start_level` n'est pas fixé.
`samurai::amr::make_empty_mesh` construit un maillage sans cellules qui conserve la configuration.

```{doxygenfunction} samurai::amr::make_mesh(const samurai::Box<double, mesh_config_t::dim> &b, const mesh_config_t &cfg)
```

```{doxygenfunction} samurai::amr::make_empty_mesh
```

```{doxygenenum} samurai::amr::AMR_Id
```

```{doxygenclass} samurai::amr::Mesh
:members: Mesh
:undoc-members:
```

## Interface commune des maillages

`samurai::MRMesh` et `samurai::amr::Mesh` dérivent de `samurai::Mesh_base`, qui contient les tableaux de cellules de chaque identifiant de maillage ainsi que les niveaux, le domaine et la périodicité du maillage.
`mesh[id]` renvoie le tableau de cellules de l'identifiant de maillage `id` ; `nb_cells()` compte les cellules de l'identifiant `reference`.
`domain(level)` recouvre le domaine avec les cellules de `level`, qui en débordent là où un bord coupe une cellule : `incomplete_domain_cells(level)` renvoie ces cellules.

```{doxygenclass} samurai::Mesh_base
:members: nb_cells, operator[], min_level, max_level, graduation_width, ghost_width, max_stencil_radius, cfg, origin_point, scaling_factor, cell_length, min_cell_length, domain, domain_min_indices, domain_max_indices, incomplete_domain_cells, subdomain, get_union, is_periodic, periodicity, periodic_shift, get_interval, get_index, get_cell, to_stream
:undoc-members:
```

## Tableaux de cellules

`samurai::LevelCellArray` contient les cellules d'un niveau sous la forme d'un ensemble trié et non modifiable d'intervalles : un tableau d'intervalles par direction, avec les décalages qui relient un intervalle selon `y` à ses intervalles selon `x`.
C'est l'unité de base de l'algèbre d'ensembles.
`samurai::CellArray` contient un `LevelCellArray` par niveau.

```{doxygenclass} samurai::CellArray
:members: CellArray, operator[], get_interval, get_index, get_cell, nb_cells, empty, min_level, max_level, origin_point, scaling_factor, cell_length, update_index, to_stream
:undoc-members:
```

```{doxygenclass} samurai::LevelCellArray
:members: LevelCellArray, get_interval, get_index, get_cell, empty, nb_intervals, nb_cells, level, cell_length, min_indices, max_indices, minmax_indices, min_corner, max_corner, origin_point, scaling_factor, to_stream
:undoc-members:
```

## Listes de cellules

`samurai::CellList` est l'équivalent modifiable de `samurai::CellArray`, utilisé pendant la construction : un `samurai::LevelCellList` par niveau, dans lequel vous ajoutez des intervalles ou des cellules dans un ordre quelconque.
Construisez-en un `CellArray` ou un `LevelCellArray` pour obtenir les intervalles triés.

```{doxygenclass} samurai::CellList
:members: CellList, operator[], origin_point, scaling_factor, clear
:undoc-members:
```

```{doxygenclass} samurai::LevelCellList
:members: LevelCellList, operator[], add_cell, level, empty, clear
:undoc-members:
```
