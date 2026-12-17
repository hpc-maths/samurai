# Guide pratique : tracer les champs et les maillages samurai

Ce guide explique comment visualiser les maillages et les champs qu'un programme samurai écrit sur disque.
samurai écrit deux sortes de fichiers HDF5, et chacune a ses propres outils de visualisation :

| Fichier écrit par | Dimension | Outil de visualisation |
| --- | --- | --- |
| `samurai::save` (`.h5` + `.xdmf`) | 2D, 3D | ParaView, via le fichier `.xdmf` |
| `samurai::save` (`.h5`) | 1D | `python/read_mesh.py` (Matplotlib) |
| `samurai::dump` (`.h5`) | 1D, 2D, 3D | ParaView avec `tools/paraview/SamuraiReader.py`, ou yt avec `tools/yt/samurai_yt.py` |

## Avant de commencer

- Votre programme enregistre ses résultats avec `samurai::save` ou `samurai::dump`.
  Si ce n'est pas le cas, suivez d'abord le [guide pratique sur l'enregistrement](save.md).
- Vous disposez d'une copie du dépôt samurai.
  Les scripts ci-dessous se trouvent dans ses sources ; ils ne sont pas installés avec la bibliothèque.
- Pour tracer une série temporelle, votre programme écrit un fichier par pas de sortie, avec le numéro du pas à la fin du nom.
  Les démos le font avec l'option `--nfiles` : `FV_advection_1d_ite_0.h5`, `FV_advection_1d_ite_1.h5`, ...

Les commandes utilisent les paramètres suivants :

- `<samurai-dir>` : la racine du dépôt samurai.
- `<file>` : un nom de fichier sans l'extension `.h5`, par exemple `FV_advection_1d`.
- `<prefix>` : la partie commune des noms d'une série, jusqu'au numéro du pas, par exemple `FV_advection_1d_ite_`.
- `<field>` : le nom d'un champ stocké dans le fichier, par exemple `u`.

## Tracer des résultats 2D et 3D dans ParaView

`samurai::save` écrit un fichier `.xdmf` à côté du fichier `.h5`.
ParaView l'ouvre avec son lecteur XDMF intégré.

1. Dans ParaView, choisissez *File > Open* et sélectionnez `<file>.xdmf`.
2. Cliquez sur *Apply*.
3. Choisissez dans la barre d'outils le champ qui détermine les couleurs.

Un champ vectoriel `v` à `n` composantes apparaît sous la forme de `n` champs scalaires `v_0`, ..., `v_<n-1>`.
Pour voir le niveau de chaque cellule, lancez votre programme avec `--save-debug-fields` : le fichier contient alors aussi le champ `levels` et les champs vectoriels `coordinates` et `indices`.

## Ouvrir des fichiers de reprise dans ParaView ou yt

`samurai::dump` ne stocke que la représentation compressée du maillage en intervalles, sans points ni connectivité.
Deux lecteurs du dépôt reconstruisent les cellules à partir de cette représentation.
Tous deux importent du code commun depuis `tools/common` : utilisez-les donc depuis une copie du dépôt samurai plutôt que de copier un fichier isolé ailleurs.

### Lecteur ParaView

Le lecteur ParaView nécessite ParaView 5.10 ou une version ultérieure, avec `h5py` installé dans le Python de ParaView.

1. Choisissez *Tools > Manage Plugins... > Load New...* et sélectionnez `<samurai-dir>/tools/paraview/SamuraiReader.py`.
   Cochez *Auto Load* pour le charger à chaque session.
2. Choisissez *File > Open*, sélectionnez un fichier `.h5` écrit par `samurai::dump`, puis choisissez *Samurai reader* si ParaView demande quel lecteur utiliser.
3. Cliquez sur *Apply* et colorez selon le champ de votre choix.

Pour animer une série, ouvrez n'importe lequel de ses fichiers, par exemple `<prefix>0.h5`.
Le lecteur trouve les autres fichiers de la série sur le disque et expose un pas de temps par fichier.
Un fichier écrit par une exécution MPI s'ouvre avec un sous-domaine par rang.

Le lecteur refuse les fichiers écrits par `samurai::save` ; ouvrez-les via leur fichier `.xdmf`.
Consultez le [README du lecteur ParaView](https://github.com/hpc-maths/samurai/tree/main/tools/paraview) pour les options du lecteur et la résolution des problèmes.

### Chargeur yt

Le chargeur yt nécessite yt 4 et `h5py` dans le même environnement Python.
Il charge un fichier `samurai::dump` comme un jeu de données yt à raffinement adaptatif de maillage (AMR), si bien que les coupes, les projections le long d'un axe et les profils de yt fonctionnent sur les données samurai :

```python
import sys
sys.path.insert(0, "<samurai-dir>/tools/yt")

import yt
import samurai_yt

ds = samurai_yt.load_samurai("<file>.h5")
yt.SlicePlot(ds, "z", ("stream", "<field>")).save()
```

Les champs apparaissent sous le type de champ `"stream"`.
`samurai_yt.load_samurai_series("<prefix>0.h5")` charge une série entière sous la forme d'une liste de jeux de données.
Consultez le [README du chargeur yt](https://github.com/hpc-maths/samurai/tree/main/tools/yt) pour la superposition du maillage, les valeurs de temps et les fichiers MPI.

## Tracer des résultats 1D avec read_mesh.py

`<samurai-dir>/python/read_mesh.py` lit un fichier 1D écrit par `samurai::save` et le trace avec Matplotlib.
Il dessine chaque champ comme la courbe de ses valeurs aux centres des cellules.
Lancez-le depuis le répertoire qui contient les fichiers : il ne lit et n'écrit que des fichiers du répertoire courant, et s'arrête sur tout autre chemin.

### Installer les dépendances

Le script nécessite les paquets Python suivants :

- `h5py`
- `matplotlib`

Pour enregistrer une série temporelle sous forme de vidéo, il vous faut aussi [FFmpeg](https://ffmpeg.org) dans votre `PATH` : Matplotlib appelle le programme `ffmpeg` pour écrire le fichier MP4.

### Tracer le maillage

Passez le nom du fichier sans l'extension `.h5` :

```bash
python <samurai-dir>/python/read_mesh.py <file>
```

Une fenêtre Matplotlib s'ouvre, avec les bords des cellules marqués le long de l'axe x.

### Tracer des champs

Indiquez les noms des champs après `--field`.
Chaque champ a son propre sous-graphique, côte à côte :

```bash
python <samurai-dir>/python/read_mesh.py <file> --field u level
```

Donnez tous les noms après un seul `--field` : si vous répétez l'option, seule la dernière occurrence est prise en compte.

Si un nom ne figure pas dans le fichier, le script s'arrête et liste les champs disponibles :

```text
ValueError: file:<file>> field:v not in available fields values: level u
```

### Tracer une série temporelle

Pour animer une série, passez `<prefix>` comme nom de fichier et indiquez l'intervalle de pas avec `--start` et `--end` :

```bash
python <samurai-dir>/python/read_mesh.py FV_advection_1d_ite_ --field u --start 0 --end 10 --wait 100
```

Le script lit `<prefix><n>.h5` pour chaque `n` de `--start` à `--end - 1` : ici, de `FV_advection_1d_ite_0.h5` à `FV_advection_1d_ite_9.h5`.
`--start` vaut 0 par défaut.
Le titre de la figure affiche le numéro du pas.

`--wait` fixe le temps entre deux images, en millisecondes (200 par défaut).
L'animation tourne en boucle jusqu'à ce que vous fermiez la fenêtre.

### Tracer les résultats d'une exécution MPI

Appelé dans une exécution MPI, `samurai::save` écrit un seul fichier qui contient une partie par rang.
`read_mesh.py <file>` trace toutes les parties d'un tel fichier ensemble, sans option supplémentaire.

`--mpi-size <number-of-ranks>` ne change que la façon dont le script lit une série temporelle : il lit alors un fichier par rang et par pas, nommé `<prefix><n>_rank_<r>.h5`.

```{remark}
`samurai::save` n'écrit pas de fichiers portant ces noms par rang, et une série temporelle de fichiers écrits par une exécution MPI échoue, avec ou sans `--mpi-size`.
Pour animer les résultats d'une exécution MPI, écrivez-les avec `samurai::dump` et ouvrez-les avec le lecteur ParaView ou avec yt.
```

### Enregistrer le tracé dans un fichier

Ajoutez `--save` suivi d'un nom de sortie, sans extension, pour écrire le tracé dans un fichier au lieu d'ouvrir une fenêtre :

```bash
python <samurai-dir>/python/read_mesh.py <file> --field u --save u_plot
```

Le script écrit `u_plot.png`, à 300 points par pouce.
Pour une série temporelle, il écrit plutôt une vidéo MP4 :

```bash
python <samurai-dir>/python/read_mesh.py FV_advection_1d_ite_ --field u --start 0 --end 10 --save u_movie
```

Cette commande écrit `u_movie.mp4`, avec une image par pas et une cadence de 1000 / `--wait` images par seconde.
Sans FFmpeg, elle échoue avec `ValueError: unknown file extension: .mp4`.

### Toutes les options

`--help` liste les options du script :

```bash
python <samurai-dir>/python/read_mesh.py --help
```

| Option | Défaut | Effet |
| --- | --- | --- |
| `<file>` ou `<prefix>` | obligatoire | Nom de fichier, ou préfixe de série avec `--end`, sans `.h5` |
| `--field <field> [<field> ...]` | aucun : trace le maillage | Champs à tracer, un sous-graphique chacun |
| `--start <n>` | 0 | Premier pas d'une série temporelle |
| `--end <n>` | aucun : trace un seul fichier | Pas qui suit le dernier pas d'une série temporelle |
| `--wait <ms>` | 200 | Temps entre deux images, en millisecondes |
| `--mpi-size <number-of-ranks>` | 1 | Nombre de fichiers par rang à lire pour chaque pas d'une série temporelle |
| `--save <output>` | aucun : ouvre une fenêtre | Écrit `<output>.png`, ou `<output>.mp4` pour une série temporelle |

## Voir aussi

- [Guide pratique sur l'enregistrement](save.md) : écrire les fichiers que ce guide trace.
- [Guide pratique sur les options](options.md) : les options de ligne de commande des programmes samurai.
