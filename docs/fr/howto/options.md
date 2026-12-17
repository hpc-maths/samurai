# Guide pratique : définir les options dans samurai

samurai lit les options de la ligne de commande avec la bibliothèque [CLI11](https://github.com/CLIUtils/CLI11). `samurai::initialize` enregistre un ensemble d'options prédéfinies (niveaux du maillage, seuil de multirésolution, chronomètres, ...). Ce guide montre comment les analyser, comment ajouter vos propres options et comment lire les valeurs des options depuis un fichier TOML.

Avant de commencer, il vous faut un programme qui compile avec samurai. Si vous n'en avez pas encore, suivez le [guide d'installation](installation.md) et le [guide CMake](cmake.md).

## Analyser la ligne de commande

1. Appelez `samurai::initialize(description, argc, argv)` au début de `main`. Cette fonction enregistre les options prédéfinies et lit leurs valeurs sur la ligne de commande. La description est la première ligne affichée par `--help`.
2. Si vous avez des options personnalisées, ajoutez-les à ce moment (voir {ref}`howto-options-custom`).
3. Appelez `SAMURAI_PARSE(argc, argv)`. Cette macro analyse de nouveau la ligne de commande avec toutes les options, y compris les options personnalisées, et traite `--help`.
4. Appelez `samurai::finalize()` avant que `main` ne se termine.

Le programme ci-dessous suit ces étapes et construit un maillage multirésolution de niveaux 2 à 5 :

```{literalinclude} snippet/options/predefined_options.cpp
  :language: c++
```

`samurai::initialize` désactive `--help` pendant la lecture des options prédéfinies, si bien que `--help` ne fonctionne qu'une fois `SAMURAI_PARSE` exécutée. Si vous omettez `SAMURAI_PARSE`, `--help` n'affiche rien et le programme s'exécute comme si l'option n'avait pas été donnée.

`SAMURAI_PARSE` est une macro qui contient une instruction `return` : avec `--help` ou en cas d'erreur d'analyse, elle affiche un message et quitte la fonction qui l'appelle. Appelez-la dans `main`.

## Vérifier le résultat

Lancez le programme avec `--help` (ou `-h`) :

```bash
./predefined_options --help
```

La sortie affiche la description, la ligne d'utilisation, puis les options par groupe. Pour une compilation sans MPI, elle commence ainsi :

```{literalinclude} snippet/options/predefined_options_help_output.txt
  :language: text
```

Le programme s'arrête après avoir affiché l'aide. Lancez-le ensuite avec une option de maillage :

```bash
./predefined_options --max-level 7
```

La valeur donnée sur la ligne de commande remplace le niveau maximal fixé dans le code :

```{literalinclude} snippet/options/predefined_options_output.txt
  :language: text
```

## Options prédéfinies

`samurai::initialize` enregistre les options ci-dessous. La sortie de `--help` les présente par groupe.

### Options

| Option | Valeur | Effet |
| --- | --- | --- |
| `--config` | chemin de fichier | Lit les valeurs des options depuis un fichier TOML (voir {ref}`howto-options-config`). |
| `-h`, `--help` | drapeau | Affiche le message d'aide et quitte le programme. Nécessite `SAMURAI_PARSE`. |

### SAMURAI

| Option | Valeur | Effet |
| --- | --- | --- |
| `--min-level` | entier | Niveau minimal du maillage. Remplace `mesh_config::min_level`. |
| `--max-level` | entier | Niveau maximal du maillage. Remplace `mesh_config::max_level`. |
| `--start-level` | entier | Niveau des cellules du maillage initial. Remplace `mesh_config::start_level`, qui vaut par défaut le niveau maximal. Un maillage multirésolution démarré en dessous de son niveau maximal est adapté avec `adapt_to_initial_condition` (voir le [guide pratique sur l'adaptation](adapt.md)). |
| `--graduation-width` | entier | Largeur de graduation du maillage. Remplace `mesh_config::graduation_width`. |
| `--max-stencil-radius` | entier | Plus grand rayon du stencil du schéma numérique. Remplace `mesh_config::max_stencil_radius`. |
| `--load-balancing-at` | entier, 0 par défaut | Avec MPI, rééquilibre le maillage toutes les N adaptations multirésolution. 0 désactive l'équilibrage de charge. |
| `--sleep-at-startup` | secondes, 0 par défaut | Attend cette durée dans `samurai::initialize`, pour vous laisser le temps d'attacher un débogueur à un processus lancé avec `mpirun` ou `mpiexec`. |
| `--finer-level-flux` | entier, 0 par défaut | Niveau auquel les flux sont calculés : 0 au niveau courant, -1 au niveau maximal, N > 0 au niveau courant + N. |
| `--refine-boundary` | drapeau | Maintient les cellules situées le long du bord au niveau maximal. |
| `--print-petsc-numbering` | drapeau | Avec PETSc, affiche les numérotations locale et globale utilisées par PETSc. |
| `--save-debug-fields` | drapeau | Ajoute des champs de débogage (coordonnées, indices, niveaux, ...) aux fichiers de sortie HDF5. |

### IO (compilations MPI uniquement)

| Option | Valeur | Effet |
| --- | --- | --- |
| `--dont-redirect-output` | drapeau | Conserve la sortie standard de chaque rang MPI. Par défaut, seul le rang 0 affiche. |

### Tools

| Option | Valeur | Effet |
| --- | --- | --- |
| `--timers` | drapeau | Affiche les chronomètres lors de l'appel à `samurai::finalize` (voir le [guide des chronomètres](timers.md)). |
| `--info` | drapeau | Affiche la version de samurai, ses dépendances et la configuration de compilation, puis quitte le programme. |

### Multiresolution

| Option | Valeur | Effet |
| --- | --- | --- |
| `--mr-eps` | réel | Seuil sur les détails utilisé pour adapter le maillage. Remplace `mra_config::epsilon` (`1e-4` par défaut). |
| `--mr-reg` | réel | Régularité utilisée pour adapter le maillage. Remplace `mra_config::regularity` (`1` par défaut). |
| `--mr-rel-detail` | drapeau | Utilise des détails relatifs au lieu de détails absolus. |

### Les options de maillage remplacent la configuration du maillage

Les options de maillage (`--min-level`, `--max-level`, `--start-level`, `--graduation-width` et `--max-stencil-radius`) remplacent les valeurs du `mesh_config` lorsque `samurai::mra::make_mesh` ou `samurai::amr::make_mesh` construit le maillage. Une valeur fixée dans le code est donc une valeur par défaut que l'utilisateur peut modifier à l'exécution. Si `--max-level` se retrouve inférieur à `--min-level`, ou si le niveau de départ sort de cet intervalle, la construction du maillage lève `std::invalid_argument`. Les maillages uniformes ne lisent pas ces options.

Pour conserver les valeurs d'un `mesh_config` quelle que soit la ligne de commande, appelez `disable_args_parse()` sur celui-ci :

```{literalinclude} snippet/options/disable_args_parse.cpp
  :language: c++
  :start-at: auto config
  :end-at: disable_args_parse();
  :dedent:
```

Avec cette configuration, `./disable_args_parse --max-level 7` affiche :

```{literalinclude} snippet/options/disable_args_parse_output.txt
  :language: text
```

Les options de multirésolution fonctionnent de la même manière : `--mr-eps`, `--mr-reg` et `--mr-rel-detail` remplacent le `mra_config` que vous passez à l'adaptation, à chaque adaptation du maillage.

(howto-options-custom)=

## Définir des options personnalisées

`samurai::initialize` renvoie l'objet `samurai::App` qui contient les options, un `CLI::App`. Ajoutez-y vos options entre `samurai::initialize` et `SAMURAI_PARSE`, afin que `SAMURAI_PARSE` les lise et que `--help` les affiche :

```{literalinclude} snippet/options/custom_options.cpp
  :language: c++
```

`group("Custom")` place les deux options sous un titre `Custom` dans la sortie de `--help`. `capture_default_str()` affiche la valeur par défaut à côté de l'option. Lancez le programme avec vos options :

```bash
./custom_options --my-option 3 --my-flag
```

```{literalinclude} snippet/options/custom_options_output.txt
  :language: text
```

Pour les autres manières de déclarer des options (vecteurs, validateurs, options obligatoires, ...), consultez le [livre CLI11](https://cliutils.github.io/CLI11/book/).

Une option liée à un point, c'est-à-dire un `xt::xtensor_fixed<double, xt::xshape<dim>>` comme les coins d'une `samurai::Box`, prend une valeur par coordonnée : `--max-corner 4 4`. Donner moins ou plus de valeurs est une erreur. Seul `samurai::App` lit les points de cette façon : avec un `CLI::App` ordinaire, ou une référence `CLI::App&` vers l'objet renvoyé par `samurai::initialize`, CLI11 ne garde que la première valeur.

`add_option` conserve une référence vers votre variable, et chaque appel à `SAMURAI_PARSE` y écrit la valeur analysée : la variable doit donc survivre à toutes les analyses. Déclarez-la dans `main`, ou dans un objet qui vit jusqu'à la fin de `main`, et appelez `SAMURAI_PARSE` une seule fois. Si plusieurs fonctions, ou plusieurs instanciations d'un modèle de fonction, ont besoin des valeurs, lisez-les dans `main` et passez-les en arguments, comme le fait `demos/FiniteVolume/advection_2d.cpp`. Une option liée à une variable locale d'une fonction déjà terminée pointe vers un cadre de pile qui n'existe plus, et l'analyse suivante écrit dedans.

```{warning}
samurai accepte les options inconnues sans erreur : une option mal orthographiée comme `--max-levl 7` est donc ignorée. Si une valeur semble sans effet, comparez son orthographe avec la sortie de `--help`.
```

(howto-options-config)=

## Lire les options depuis un fichier TOML

Toute option, prédéfinie ou personnalisée, peut aussi être lue depuis un fichier TOML. Une clé est le nom long de l'option sans le `--` initial, et un drapeau prend la valeur `true` ou `false` :

```{literalinclude} snippet/options/config.toml
  :language: toml
```

Passez le fichier avec `--config` :

```bash
./custom_options --config config.toml
```

```{literalinclude} snippet/options/custom_options_config_output.txt
  :language: text
```

Une option donnée sur la ligne de commande l'emporte sur la même clé du fichier. Les clés qui ne correspondent à aucune option sont ignorées.

## Voir aussi

- [Guide pratique : créer un maillage samurai](mesh.md) pour les valeurs du `mesh_config` que ces options remplacent.
- [Guide pratique : les chronomètres dans samurai](timers.md) pour la sortie de `--timers`.
- Le [livre CLI11](https://cliutils.github.io/CLI11/book/) pour l'API complète des options.
