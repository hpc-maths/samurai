# Entrées et sorties

Cette page documente les entrées et sorties HDF5 de {{ project }}.
`samurai::save` écrit un maillage et ses champs dans un fichier HDF5 et un fichier XDMF destinés à la visualisation ; `samurai::Hdf5Options` choisit les sous-maillages écrits.
`samurai::dump` écrit un point de reprise, constitué d'un seul fichier HDF5, que `samurai::load` relit dans un maillage et des champs.
`samurai::MetadataWriter` et `samurai::MetadataReader` donnent aux callbacks de ces fonctions accès à des métadonnées utilisateur, comme le temps de la simulation.
Incluez `samurai/io/hdf5.hpp` pour `save` et `samurai/io/restart.hpp` pour `dump` et `load`.
Pour des exemples, consultez le {doc}`guide pratique de sauvegarde <../howto/save>` et le {doc}`guide pratique de reprise <../howto/restart>`.

## Sauvegarde pour la visualisation

`save` prend un répertoire facultatif, un nom de fichier sans extension, des `Hdf5Options` facultatives, le maillage et un nombre quelconque de champs.
Elle écrit `<filename>.h5` et `<filename>.xdmf`, et crée le répertoire s'il n'existe pas.
Sans répertoire, elle écrit dans le répertoire de travail courant.

```{doxygenfunction} samurai::save(const fs::path &path, const std::string &filename, const Hdf5Options<mesh_t> &options, const mesh_t &mesh, const T&... fields)
```

```{doxygenfunction} samurai::save(const fs::path &path, const Filename &filename, const mesh_t &mesh, const T&... fields)
```

```{doxygenfunction} samurai::save(const std::string &filename, const Hdf5Options<mesh_t> &options, const mesh_t &mesh, const T&... fields)
```

```{doxygenfunction} samurai::save(const std::string &filename, const mesh_t &mesh, const T&... fields)
```

Avec MPI, ces quatre surcharges sont collectives sur `MPI_COMM_WORLD`.
Une compilation MPI de {{ project }} ajoute quatre surcharges qui prennent un communicateur après le nom de fichier et sont collectives sur celui-ci.
Le communicateur est un `MPI_Comm` ou une classe convertible en ce type, comme `boost::mpi::communicator`.

```{doxygenfunction} samurai::save(const fs::path &path, const std::string &filename, const Comm &comm, const Hdf5Options<mesh_t> &options, const mesh_t &mesh, const T&... fields)
```

```{doxygenfunction} samurai::save(const fs::path &path, const std::string &filename, const Comm &comm, const mesh_t &mesh, const T&... fields)
```

```{doxygenfunction} samurai::save(const std::string &filename, const Comm &comm, const Hdf5Options<mesh_t> &options, const mesh_t &mesh, const T&... fields)
```

```{doxygenfunction} samurai::save(const std::string &filename, const Comm &comm, const mesh_t &mesh, const T&... fields)
```

`samurai::local_save` prend les mêmes arguments que les surcharges de `save` sans communicateur, et écrit une paire de fichiers par rang, nommée `<filename>_rank<rank>`, quel que soit le nombre de processus.
Sans MPI, elle écrit les mêmes fichiers que `save`.

```{doxygenfunction} samurai::local_save(const fs::path &path, const std::string &filename, const Hdf5Options<mesh_t> &options, const mesh_t &mesh, const T&... fields)
```

```{doxygenfunction} samurai::local_save(const fs::path &path, const Filename &filename, const mesh_t &mesh, const T&... fields)
```

```{doxygenfunction} samurai::local_save(const std::string &filename, const Hdf5Options<mesh_t> &options, const mesh_t &mesh, const T&... fields)
```

```{doxygenfunction} samurai::local_save(const std::string &filename, const mesh_t &mesh, const T&... fields)
```

## Options de sortie

`Hdf5Options<Mesh>` prend `by_level` et `by_mesh_id`, tous deux à `false` par défaut : `by_level` écrit une grille par niveau et `by_mesh_id` une grille par identifiant de maillage (mesh id).
La spécialisation `Hdf5Options<UniformMesh<Config>>`, destinée à un maillage à un seul niveau, n'a pas de `by_level` : son constructeur ne prend que `by_mesh_id`.
Le membre `metadata` est un callback que `save` appelle avec un `samurai::MetadataWriter`.

```{doxygenstruct} samurai::Hdf5Options
:members:
:undoc-members:
```

## Point de reprise et redémarrage

`dump` écrit le maillage et les champs dans `<filename>.h5`, en écrasant tout fichier existant ; elle ne crée pas le répertoire.
`load` lit un tel fichier dans un maillage et des champs : elle reconstruit le maillage à partir des cellules du fichier et retrouve les champs par leur nom.
Pour un maillage multirésolution ou AMR, le nouveau maillage prend ses niveaux minimal et maximal dans le fichier, et le reste de sa configuration dans le maillage passé à `load`.
Le fichier peut être lu par un nombre quelconque de processus MPI ; pour un maillage multirésolution ou AMR, `load` répartit les cellules entre les processus lorsque leur nombre diffère de celui qui a écrit le fichier.
Les surcharges qui prennent un callback `metadata` l'appellent avec un `samurai::MetadataWriter` après l'écriture du fichier par `dump`, et avec un `samurai::MetadataReader` après sa lecture par `load`.

```{doxygenfunction} samurai::dump(const fs::path &path, const std::string &filename, const Mesh &mesh, const Fields&... fields)
```

```{doxygenfunction} samurai::dump(const fs::path &path, const std::string &filename, Callback &&metadata, const Mesh &mesh, const Fields&... fields)
```

```{doxygenfunction} samurai::dump(const std::string &filename, const Mesh &mesh, const Fields&... fields)
```

```{doxygenfunction} samurai::dump(const std::string &filename, Callback &&metadata, const Mesh &mesh, const Fields&... fields)
```

```{doxygenfunction} samurai::load(const fs::path &path, const std::string &filename, Mesh &mesh, Fields&... fields)
```

```{doxygenfunction} samurai::load(const fs::path &path, const std::string &filename, Callback &&metadata, Mesh &mesh, Fields&... fields)
```

```{doxygenfunction} samurai::load(const std::string &filename, Mesh &mesh, Fields&... fields)
```

```{doxygenfunction} samurai::load(const std::string &filename, Callback &&metadata, Mesh &mesh, Fields&... fields)
```

## Métadonnées

```{doxygenclass} samurai::MetadataWriter
:members:
```

```{doxygenclass} samurai::MetadataReader
:members:
:undoc-members:
```
