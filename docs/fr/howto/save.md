# Guide pratique : enregistrer votre maillage et vos champs samurai

Ce guide vous montre comment écrire sur disque un maillage samurai et ses champs afin de les post-traiter et de les visualiser.
La fonction `save` écrit un fichier HDF5 et un fichier XDMF que ParaView ouvre directement.

Pour écrire un point de reprise que votre programme pourra relire, utilisez plutôt `dump` et `load`, comme l'explique le [guide pratique sur la reprise](restart.md).

## Avant de commencer

- Vous disposez d'un maillage et de champs. Sinon, consultez le [guide pratique sur le maillage](mesh.md) et le [guide pratique sur les champs](field.md).
- Incluez `samurai/io/hdf5.hpp`.
- Appelez `samurai::initialize(argc, argv)` au début de `main` et `samurai::finalize()` à la fin si votre compilation utilise MPI ou si vous voulez l'option `--save-debug-fields`.
  `initialize` démarre MPI et lit les options de ligne de commande de samurai.
  Les exemples de ce guide appellent les deux.
- Pour une compilation MPI, HDF5 doit être compilé avec le support parallèle (MPI-IO).

## Enregistrer un maillage

Appelez `save` avec un répertoire de sortie, un nom de fichier sans extension et le maillage :

```{literalinclude} snippet/save/save_mesh.cpp
    :language: c++
```

Le premier appel écrit `output_path/mesh_filename.h5` et `output_path/mesh_filename.xdmf`.
Si `output_path` n'existe pas, `save` le crée.
`save` ne crée que le dernier répertoire du chemin : les répertoires parents doivent déjà exister.

Si vous omettez le répertoire, comme dans le second appel, `save` écrit les fichiers dans le répertoire de travail courant.

```{warning}
`save` écrase tout fichier existant portant le même nom.
Pour conserver un fichier par pas de temps, ajoutez le numéro du pas au nom du fichier, par exemple avec `fmt::format("{}_ite_{}", filename, nsave)`.
```

## Enregistrer des champs avec le maillage

Passez les champs après le maillage :

```{literalinclude} snippet/save/save_field.cpp
    :language: c++
```

Cet appel écrit `output_path/fields.h5` et `output_path/fields.xdmf` avec le champ scalaire `u` et le champ vectoriel `v`.

- Le maillage doit suivre immédiatement le nom du fichier (ou les options, voir {ref}`howto-save-submeshes`).
- Vous pouvez passer autant de champs que vous le souhaitez.
- Un champ vectoriel est écrit sous la forme d'un jeu de données par composante : `v_0`, `v_1` et `v_2` pour le champ `v` ci-dessus.
- `save` ne vérifie pas que les champs sont définis sur le maillage que vous passez : assurez-vous qu'ils le sont.

## Ajouter des champs de débogage

Lancez votre programme avec l'option `--save-debug-fields` pour ajouter trois champs à chaque fichier écrit par `save` :

| Champ | Contenu |
| --- | --- |
| `indices` | les indices entiers de la cellule sur son niveau, une composante par dimension |
| `coordinates` | le centre de la cellule |
| `levels` | le niveau de la cellule |

Ces champs vous permettent de colorer le maillage par niveau dans ParaView, ou de retrouver une cellule à partir de ses indices lorsque vous déboguez un schéma.

```bash
./your_program --save-debug-fields
```

L'option est lue par `samurai::initialize(argc, argv)`. Sans cet appel, l'option n'a aucun effet.
Le [guide pratique sur les options](options.md) liste toutes les options prédéfinies par samurai, avec leur valeur par défaut.

(howto-save-submeshes)=

## Enregistrer les sous-maillages

Un maillage samurai contient plusieurs sous-maillages.
Un `UniformMesh` contient les cellules, ainsi que les cellules avec leurs cellules fantômes.
Un `MRMesh` contient en outre les sous-maillages servant au calcul des détails.
Par défaut, `save` n'écrit que les cellules.

Pour écrire aussi les sous-maillages, passez un objet `samurai::Hdf5Options` après le nom du fichier :

```{literalinclude} snippet/save/save_all_submeshes.cpp
    :language: c++
    :end-before: // Without a directory
```

Les arguments de `Hdf5Options` dépendent du type de maillage :

| Type de maillage | Arguments | Effet |
| --- | --- | --- |
| `MRMesh`, `AMRMesh` | `{by_level, by_mesh_id}` | `by_level` écrit un maillage par niveau, nommé `Level <level>`, de `min_level - 2` (ou 0) à `max_level`. `by_mesh_id` écrit un maillage par sous-maillage, nommé d'après son identifiant de maillage (mesh id) (`cells`, `cells and ghosts`, ...). Avec les deux, chaque niveau contient un maillage par sous-maillage. |
| `CellArray` | `{by_level, by_mesh_id}` | `by_level` fonctionne comme pour `MRMesh`. `by_mesh_id` écrit le tableau de cellules (cell array) sous la forme d'un seul maillage nommé `cell_array`. |
| `UniformMesh` | `{by_mesh_id}` | `by_mesh_id` écrit les sous-maillages `cells` et `cells and ghosts` comme des maillages séparés. Un `UniformMesh` n'a qu'un niveau, il n'y a donc pas d'argument `by_level`. |
| `LevelCellArray` | `{by_level, by_mesh_id}` | Seul `by_mesh_id` a un effet : il écrit l'unique sous-maillage comme un maillage à part. |

Les deux arguments valent `false` par défaut.

Sans répertoire, les fichiers sont écrits dans le répertoire de travail courant :

```{literalinclude} snippet/save/save_all_submeshes.cpp
    :language: c++
    :start-after: // Without a directory
    :end-at: samurai::save("submesh", {true, true}
    :dedent:
```

## Si vous exécutez avec MPI

- `save` est collective sur `MPI_COMM_WORLD` : chaque rang doit l'appeler avec le même répertoire et le même nom de fichier.
- Tous les rangs écrivent dans un seul fichier HDF5. Le rang 0 écrit le fichier XDMF.
  Dans le fichier HDF5, les données de chaque rang sont stockées sous `/mesh/rank_<rank>/`.
- Pour utiliser un autre communicateur, passez-le après le nom du fichier : `samurai::save(path, filename, comm, mesh, fields...)`.
  Le communicateur est un `MPI_Comm` ou une classe convertible en ce type, comme `boost::mpi::communicator`.
- Pour écrire un fichier par rang, utilisez `samurai::local_save(path, filename, mesh, fields...)`.
  Chaque rang écrit `<filename>_rank<rank>.h5` et `<filename>_rank<rank>.xdmf`, y compris sur un seul processus.
  Une compilation sans MPI n'a pas de rangs : `local_save` y écrit `<filename>.h5` et `<filename>.xdmf`, comme `save`.

## Vérifier le résultat

1. Listez le répertoire de sortie. Il contient `fields.h5` et `fields.xdmf`.
2. Listez le contenu du fichier HDF5 :

   ```bash
   h5ls -r output_path/fields.h5
   ```

   Pour une exécution de `save_field` sur un processus, la commande affiche :

   ```text
   /                        Group
   /mesh                    Group
   /mesh/connectivity       Dataset {1024, 4}
   /mesh/fields             Group
   /mesh/fields/u           Dataset {1024}
   /mesh/fields/v_0         Dataset {1024}
   /mesh/fields/v_1         Dataset {1024}
   /mesh/fields/v_2         Dataset {1024}
   /mesh/points             Dataset {1089, 3}
   ```

   Le maillage compte 1024 cellules au niveau 5, et $33 \times 33 = 1089$ coins de cellules.

3. Ouvrez `fields.xdmf` (et non le fichier `.h5`) dans ParaView avec **File > Open**. Les champs `u`, `v_0`, `v_1` et `v_2` apparaissent dans la liste des tableaux de cellules (cell arrays).

## Voir aussi

- [Guide pratique : tracer les champs et maillages samurai](plot.md), pour visualiser les fichiers écrits par `save`.
- [Guide pratique : définir les options dans samurai](options.md), pour les autres options de ligne de commande de samurai.
- [Guide pratique : reprendre une simulation depuis un point de reprise](restart.md), pour écrire des fichiers que votre programme relit avec `load`.
