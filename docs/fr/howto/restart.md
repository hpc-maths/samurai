# Guide pratique : relancer une simulation depuis un point de reprise

Ce guide montre comment écrire un point de reprise d'une simulation en cours, puis lancer un nouveau programme à partir de celui-ci.
Vous écrivez le maillage, les champs et vos propres métadonnées (temps, numéro d'itération, ...) avec `samurai::dump`, puis vous les relisez dans un maillage vide avec `samurai::load`.

## Avant de commencer

- Vous disposez d'un maillage construit avec `samurai::mra::make_mesh` ou `samurai::amr::make_mesh`, et de champs définis sur ce maillage. Sinon, consultez le [guide pratique sur les maillages](mesh.md) et le [guide pratique sur les champs](field.md).
- Incluez `samurai/io/restart.hpp`.
- Chaque champ que vous voulez restaurer a un nom : `load` retrouve les champs dans le fichier par leur nom.
- Pour une compilation MPI, HDF5 doit être compilé avec le support parallèle (MPI-IO).

L'exemple ci-dessous joue les deux rôles dans un seul programme, afin de pouvoir comparer les données chargées aux données d'origine.
La première partie calcule une solution sur un maillage 2D adapté et écrit un point de reprise.
La seconde partie fait ce que fait un programme relancé : elle crée un maillage vide et des champs vides, puis les remplit à partir du point de reprise.

```{literalinclude} snippet/restart/restart_mesh_fields.cpp
  :language: c++
```

## Partager la configuration du maillage

Le programme relancé doit construire son maillage à partir de la même configuration que le programme qui a écrit le point de reprise.
`load` conserve la configuration du maillage que vous lui passez (rayon du stencil, largeur de graduation, périodicité, ...) et ne lit dans le fichier que les niveaux minimal et maximal.
L'exemple place la configuration dans une fonction utilisée par les deux parties :

```{literalinclude} snippet/restart/restart_mesh_fields.cpp
  :language: c++
  :start-at: auto make_config()
  :end-at: "}"
```

## Écrire un point de reprise

Appelez `dump` avec un répertoire, un nom de fichier sans extension, une fonction de rappel qui écrit les métadonnées, le maillage et les champs :

```{literalinclude} snippet/restart/restart_mesh_fields.cpp
  :language: c++
  :start-after: // Write the checkpoint
  :end-before: // End of the checkpoint
  :dedent:
```

Cet appel écrit `checkpoints/checkpoint.h5`, et aucun fichier XDMF : pour le post-traitement, utilisez `samurai::save` comme l'explique le [guide pratique sur la sauvegarde](save.md).
`dump` ne crée pas le répertoire : créez-le d'abord, comme le fait l'exemple avec `std::filesystem::create_directories`.
`dump` écrase tout fichier existant de même nom ; pour conserver plusieurs points de reprise, ajoutez le numéro d'itération au nom du fichier.

Le point de reprise contient :

- le nombre de processus MPI qui l'ont écrit ;
- les cellules réelles du maillage, niveau par niveau, avec son point d'origine, son facteur d'échelle, sa plage de niveaux et l'indication que son domaine est ou non une boîte ;
- les valeurs de chaque champ sur les cellules réelles, avec son nom et son nombre de composantes ;
- les métadonnées écrites par votre fonction de rappel.

La fonction de rappel reçoit un `samurai::MetadataWriter`.
Enregistrez le temps de la simulation avec `time(t)`, et toute autre valeur avec `attribute(name, value)` : un scalaire, une `std::string` ou un `std::vector`.
Les deux appels renvoient l'objet d'écriture, ce qui permet de les enchaîner.
Les valeurs sont stockées comme attributs du groupe racine du fichier HDF5.

La fonction de rappel est facultative : `samurai::dump(path, "checkpoint", mesh, u, v)` écrit le même fichier sans métadonnées.
Sans le répertoire, `samurai::dump("checkpoint", mesh, u, v)` écrit dans le répertoire de travail courant.

## Reprendre depuis le point de reprise

### Créer un maillage vide et ses champs

Créez le maillage avec `samurai::mra::make_empty_mesh` (ou `samurai::amr::make_empty_mesh` pour un maillage AMR), à partir de la configuration de la première exécution.
Créez sur ce maillage les champs à restaurer, avec les mêmes noms, les mêmes types de valeurs et les mêmes nombres de composantes que les champs écrits :

```{literalinclude} snippet/restart/restart_mesh_fields.cpp
  :language: c++
  :start-at: auto new_mesh
  :end-at: auto new_v
  :dedent:
```

Le maillage vide ne contient aucune cellule, mais il porte la configuration.

### Charger le point de reprise

Appelez `load` avec le même répertoire et le même nom de fichier, une fonction de rappel qui lit les métadonnées, le maillage vide et les champs :

```{literalinclude} snippet/restart/restart_mesh_fields.cpp
  :language: c++
  :start-at: double new_t
  :end-before: // The checkpoint holds no
  :dedent:
```

`load` remplace les cellules du maillage par celles du fichier, puis redimensionne chaque champ et le remplit avec les valeurs stockées sous son nom.
La fonction de rappel s'exécute une fois le maillage et les champs chargés.
Elle reçoit un `samurai::MetadataReader` : lisez le temps avec `time()` et les autres valeurs avec `attribute<T>(name)`, où `T` est le type que vous avez écrit.
Pour tester si une valeur existe, utilisez `has(name)`.

Sans métadonnées, appelez `samurai::load(path, "checkpoint", mesh, u, v)`, ou `samurai::load("checkpoint", mesh, u, v)` pour un fichier situé dans le répertoire de travail courant.

`load` lève une exception `std::runtime_error` lorsque :

- un champ n'a pas de nom, ou aucun champ de ce nom ne figure dans le fichier ;
- le nombre de composantes d'un champ diffère de celui du champ écrit.

### Restaurer ce que le point de reprise ne contient pas

Le point de reprise ne contient que les valeurs sur les cellules réelles. Après `load` :

- Rattachez les conditions aux limites de chaque champ avec `samurai::make_bc`.
- Créez les autres champs de la simulation (par exemple le champ du pas de temps suivant) après `load`, afin qu'ils aient la taille du maillage chargé. Un champ créé avant `load` et non passé à cette fonction garde son ancienne taille : appelez `resize()` sur ce champ.
- Les cellules fantômes ne sont pas stockées. Avant une boucle de votre cru qui lit les voisins d'une cellule, appelez `samurai::update_ghost_mr` comme l'explique le [guide pratique sur l'adaptation](adapt.md).

La démo `demos/FiniteVolume/advection_2d.cpp` suit ce schéma avec une option `--restart-file` : elle crée un maillage vide, charge le fichier si l'option est fournie, et construit sinon le maillage à partir d'une boîte.

## Relancer sur un autre nombre de processus MPI

Le programme relancé peut s'exécuter sur un nombre quelconque de processus MPI, quel que soit le nombre de processus qui ont écrit le point de reprise.
Chaque processus écrit sa propre partie de chaque jeu de données, dans l'ordre des rangs.
À la reprise, `load` attribue à chaque processus un bloc contigu de ces parties :

- avec autant de processus qu'à l'écriture, chaque processus relit la partie écrite par le processus de même rang et retrouve son propre sous-domaine ;
- avec moins de processus, un processus lit plusieurs parties consécutives et les fusionne ;
- avec plus de processus, certains processus ne lisent d'abord aucune partie.

Lorsque le nombre de processus diffère de celui de l'écriture, `load` répartit ensuite les cellules sur tous les processus avec la stratégie SFC Hilbert, celle qu'utilise `samurai::make_MRAdapt` avec `--load-balancing-at`.
Les champs passés à `load` suivent leurs cellules.
Les champs créés après `load` prennent le maillage équilibré.
Une compilation sans MPI lit un point de reprise écrit par un nombre quelconque de processus : vous pouvez donc examiner un point de reprise parallèle sur un seul processus.

`dump` et `load` sont collectives : tous les processus doivent les appeler avec le même répertoire et le même nom de fichier.
Les fonctions de rappel des métadonnées s'exécutent elles aussi sur tous les processus : écrivez et lisez donc les mêmes valeurs partout.

## Vérifier le résultat

Comptez les cellules de chaque niveau dans le maillage écrit et dans le maillage chargé, comparez les valeurs des champs cellule par cellule, et affichez les métadonnées.
C'est ce que fait la fin de l'exemple. Exécutez-le :

```bash
./restart_mesh_fields
```

```{literalinclude} snippet/restart/restart_mesh_fields_output.txt
  :language: text
```

Le maillage chargé a les mêmes cellules que le maillage écrit à chaque niveau, les valeurs des champs sont identiques, et le temps et le numéro d'itération sont restitués par les métadonnées.

Pour examiner un point de reprise sans écrire de programme, listez son contenu :

```bash
h5ls -r checkpoints/checkpoint.h5
```

Le fichier contient le jeu de données `/n_process`, le groupe `/mesh` avec un groupe par niveau contenant des cellules, et un groupe par champ sous `/fields` (ici `/fields/u` et `/fields/v`).

## Voir aussi

- [Guide pratique : sauvegarder votre maillage et vos champs samurai](save.md), pour écrire des fichiers destinés au post-traitement.
- [Guide pratique : tracer les champs et les maillages samurai](plot.md), qui explique comment ouvrir un point de reprise dans ParaView ou yt.
- [Guide pratique : adapter un maillage par multirésolution](adapt.md), pour l'adaptation qui suit une reprise dans la boucle en temps.
