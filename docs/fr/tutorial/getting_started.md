# Premiers pas : une première simulation adaptative

Dans ce tutoriel, nous écrivons, compilons et exécutons un programme {{ project }} qui transporte un disque à travers un domaine 2D sur un maillage adaptatif.
À chaque pas de temps, {{ project }} raffine le maillage autour du bord du disque et le déraffine partout ailleurs.
Pour finir, nous ouvrons la solution dans ParaView et examinons la valeur de la solution et le niveau de chaque cellule.

{{ project }} est une bibliothèque header-only C++ pour les maillages cartésiens adaptatifs.
Elle stocke le maillage sous forme d'intervalles de cellules, l'adapte par multirésolution ou par raffinement adaptatif de maillage (AMR), et fournit des schémas de volumes finis qui fonctionnent sur le maillage adapté.

## Avant de commencer

Il vous faut :

- {{ project }} installé. Le plus court est de passer par conda : suivez {ref}`install-with-conda` dans le [guide d'installation](../howto/installation.md).
- Un compilateur C++20, CMake 3.16 ou plus récent et un outil de construction comme Make. Le guide d'installation les installe avec conda.
- [ParaView](https://www.paraview.org) pour visualiser les résultats.

Le programme est un projet CMake semblable à celui du [guide pratique sur les projets CMake](../howto/cmake.md).
Nous donnons ici tous les fichiers et toutes les commandes : vous n'avez donc pas besoin de lire ce guide pratique au préalable.
Consultez-le si l'étape de configuration échoue.

Nous supposons que vous connaissez le C++ (templates, `auto` et lambdas) et le principe d'un schéma de volumes finis.

## Le problème

Nous résolvons l'équation d'advection

$$
\partial_t u + \mathbf{a} \cdot \nabla u = 0, \qquad \mathbf{a} = (1, 1),
$$ (tutorial-getting-started-advection)

sur le carré unité $[0, 1]^2$, jusqu'au temps final $T = 0.3$.
À $t = 0$, $u = 1$ dans le disque de centre $(0.3, 0.3)$ et de rayon $0.2$, et $u = 0$ à l'extérieur.
Sur le bord, $u = 0$.
La solution exacte est ce même disque, translaté de $\mathbf{a} t$ : à $t = 0.3$, son centre se trouve en $(0.6, 0.6)$.
La {ref}`plate-transport` montre le disque et le maillage adapté aux deux instants.

Nous discrétisons {eq}`tutorial-getting-started-advection` avec un schéma d'Euler explicite en temps et un schéma décentré amont en espace.

```{plate} Le disque transporté par la vitesse (1, 1)
:figure: transported_disc
:label: plate-transport

**Fig. 1.** L'état initial, $t = 0$ : $u = 1$ dans le disque de centre $(0.3, 0.3)$ et de rayon $0.2$, rayé de traits fins, et $u = 0$ à l'extérieur.
*a*, les cellules les plus fines, hachurées en [rouge]{.sm-red}, suivent le bord du disque, là où les détails sont grands.
*b*, à l'intérieur du disque, $u$ est constant, les détails sont nuls et les cellules sont grossières.
*c*, de même loin du disque.

**Fig. 2.** L'état final, $t = 0.3$.
Le disque s'est déplacé de $\mathbf{a} t = (0.3, 0.3)$, et les cellules fines ont suivi son bord.
*d*, le cercle pointillé marque la position de départ du disque.
Le programme adapte le maillage à chacun de ses 154 pas de temps.

*La planche est dessinée avec les niveaux 3 à 6, pour que chaque cellule reste visible, et avec le disque exact.
Le programme utilise les niveaux 4 à 8, soit un côté de cellule allant de 1/16 à 1/256, et son schéma lisse le bord du disque.*
```

## Créer le projet

1. Créez un répertoire vide pour le projet et placez-vous dedans :

   ```bash
   mkdir getting_started
   cd getting_started
   ```

2. Créez un fichier nommé `CMakeLists.txt` avec le contenu suivant :

   ```cmake
   cmake_minimum_required(VERSION 3.16)
   project(getting_started)

   find_package(samurai REQUIRED)

   add_executable(getting_started getting_started.cpp)
   target_link_libraries(getting_started PRIVATE samurai::samurai)
   ```

3. Créez un fichier nommé `getting_started.cpp` et copiez-y le programme.
   Il s'agit du fichier `demos/tutorial/getting_started.cpp` du dépôt {{ project }} :

   ```{literalinclude} ../../../demos/tutorial/getting_started.cpp
   :language: c++
   ```

La section suivante parcourt ce programme étape par étape.
Si vous voulez d'abord le voir tourner, allez à [Compiler et exécuter](#build-and-run), puis revenez ici.

## Lire le programme

### Initialiser samurai

```{literalinclude} ../../../demos/tutorial/getting_started.cpp
:language: c++
:start-at: samurai::initialize
:end-at: SAMURAI_PARSE
:dedent:
```

`samurai::initialize` déclare les options de ligne de commande de {{ project }}, comme `--max-level` ou `--mr-eps`, et `SAMURAI_PARSE` analyse la ligne de commande.
`samurai::finalize`, à la fin de `main`, ferme ce que `samurai::initialize` a ouvert.

### Créer le maillage

```{literalinclude} ../../../demos/tutorial/getting_started.cpp
:language: c++
:start-after: // Create the mesh
:end-before: // Create the field
:dedent:
```

La boîte est le carré unité.
La configuration du maillage fixe les niveaux minimal et maximal.

```{definition} niveau
:label: def-level

Une cellule de niveau $\ell$ a un côté de $2^{-\ell}$.
```

Avec les niveaux 4 à 8, le côté des cellules va de $1/16$ (niveau 4) à $1/256$ (niveau 8).
`samurai::mra::make_mesh` construit un maillage destiné à l'adaptation par multirésolution, uniforme au niveau le plus fin au départ.

```{diagram}
:figure: level_rows

Les niveaux de ce programme sur le premier quart de l'axe des $x$.
Chaque niveau divise par deux le côté des cellules du niveau précédent ; les indices des cellules d'un niveau parcourent un intervalle semi-ouvert, ici $[0, 4)$ au niveau 4 et $[0, 64)$ au niveau 8.
```

### Créer le champ

```{literalinclude} ../../../demos/tutorial/getting_started.cpp
:language: c++
:start-after: // Create the field
:end-before: // Adapt the mesh
:dedent:
```

`samurai::make_scalar_field` crée un champ comportant une valeur par cellule du maillage.
`samurai::for_each_cell` appelle la lambda sur chaque cellule, et `u[cell]` est la valeur du champ dans cette cellule : 1 si le centre de la cellule est dans le disque, 0 sinon.

`samurai::make_bc` associe une condition aux limites au champ : ici une condition de Dirichlet $u = 0$ sur tout le bord.
{{ project }} s'en sert pour remplir les cellules fantômes situées hors du domaine, que le schéma lit au bord.

### Adapter le maillage

```{literalinclude} ../../../demos/tutorial/getting_started.cpp
:language: c++
:start-after: // Adapt the mesh
:end-before: // Solve the advection equation
:dedent:
```

`samurai::make_MRAdapt` crée l'adaptation par multirésolution pour le champ `u`.
Chaque appel à `MRadaptation(mra_config)` calcule, dans chaque cellule, l'écart entre la valeur de `u` et la valeur prédite à partir du niveau plus grossier ; cet écart s'appelle le détail.
Pour prédire les valeurs des enfants d'une cellule, nous utilisons la cellule et ses voisines de même niveau.

```{diagram}
:figure: child_details

Les détails des deux enfants d'une cellule, en dimension un.
Le parent porte la moyenne de ses enfants ; la prédiction (en tirets) conserve cette moyenne, tout comme les valeurs réelles (en rouge), d'où $d_1 = -d_2$.
```

Chaque niveau a son propre seuil, fixé par `epsilon`.
Les cellules dont le détail est petit devant ce seuil sont fusionnées en cellules plus grossières ; les cellules dont le détail est grand sont conservées ou raffinées.
Là où `u` est constant, les détails sont nuls et le maillage descend jusqu'au niveau 4 ; le long du bord du disque, il reste au niveau 8.
Les valeurs du champ suivent le maillage : une cellule fusionnée reçoit la moyenne de ses enfants (projection de champ), une cellule raffinée les valeurs prédites.

La fonction `save`, en tête du fichier, écrit `u` ainsi qu'un champ `level` qui contient le niveau de chaque cellule.
Nous l'appelons une première fois ici, pour conserver l'état initial.

### Résoudre l'équation d'advection

```{literalinclude} ../../../demos/tutorial/getting_started.cpp
:language: c++
:start-after: // Solve the advection equation
:end-before: samurai::finalize
:dedent:
```

Le pas de temps est déterminé par les cellules les plus fines : `mesh.min_cell_length()` est le côté d'une cellule de niveau 8.
Le dernier pas de temps est raccourci pour que la boucle s'arrête à $t = 0.3$.

Avant la boucle, `samurai::make_convection_upwind<decltype(u)>(velocity)` construit le schéma décentré amont du terme de convection.
Le schéma est défini par ses flux numériques aux faces des cellules, ce qui permet à {{ project }} de traiter correctement les faces séparant deux cellules de niveaux différents.
La {ref}`plate-time-step` suit une itération de la boucle ; sa Fig. 3 montre une telle face.

```{plate} Un pas de temps du solveur
:figure: time_step
:label: plate-time-step

**Fig. 1.** *adapt* : l'adaptation par multirésolution reconstruit le maillage autour de la solution courante ; les cellules qu'elle conserve sont rayées, celles qu'elle crée sont hachurées en [rouge]{.sm-red}.

**Fig. 2.** *resize* : `unp1` n'est pas transmis à l'adaptation, si bien que son stockage est redimensionné à la main au nouveau maillage.
L'ancien stockage contient les quatre quadrants de la Fig. 1 tels qu'ils étaient avant l'adaptation ; le nouveau contient les trois quadrants conservés et les quatre nouvelles cellules.

**Fig. 3.** *scheme* : le schéma décentré amont s'écrit sous forme de flux numériques aux faces des cellules.
*a*, une face entre une cellule grossière et deux cellules fines, en [rouge]{.sm-red} : les flux qui la traversent sont calculés au niveau des cellules fines, un par cellule fine, à partir d'une cellule fantôme de ce niveau située dans la cellule grossière (en tirets).
`conv(u)` remplit d'abord les cellules fantômes qu'il lit.

**Fig. 4.** *swap* : `samurai::swap` échange les deux champs, de sorte que `u` contienne la nouvelle solution et sache si ses cellules fantômes sont à jour.
La boucle reprend ensuite, jusqu'à $t = 0.3$.
```

Chaque itération :

1. adapte le maillage à la solution courante ;
2. redimensionne `unp1` au nouveau maillage et calcule $u^{n+1} = u^n - \Delta t \, \mathrm{div}_h(\mathbf{a} u^n)$ avec `conv(u)`, qui remplit d'abord les cellules fantômes qu'il lit, à partir de la condition aux limites et des niveaux voisins ;
3. échange `u` et `unp1` avec `samurai::swap`, de sorte que `u` contienne la nouvelle solution et sache si ses cellules fantômes sont à jour.

Après la boucle, `save` écrit l'état final.

## Compiler et exécuter

1. Configurez le projet depuis le répertoire `getting_started`.
   Avec une installation conda, activez d'abord l'environnement dans lequel vous avez installé {{ project }}, puis lancez :

   ```bash
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$CONDA_PREFIX
   ```

   Si vous avez installé {{ project }} autrement, remplacez `$CONDA_PREFIX` par son préfixe d'installation.
   Si CMake s'arrête sur `Could not find a package configuration file provided by "samurai"`, c'est que le préfixe ne pointe pas vers l'installation de {{ project }}.

2. Compilez le programme :

   ```bash
   cmake --build build
   ```

   La première compilation prend un certain temps : le compilateur instancie les templates de {{ project }} pour ce programme.

3. Exécutez-le :

   ```bash
   ./build/getting_started
   ```

   Le programme affiche une ligne par pas de temps, soit 154 lignes en tout :

   ```text
   iteration 0: t = 0.001953, dt = 0.001953
   iteration 1: t = 0.003906, dt = 0.001953
   iteration 2: t = 0.005859, dt = 0.001953
   ...
   iteration 151: t = 0.296875, dt = 0.001953
   iteration 152: t = 0.298828, dt = 0.001953
   iteration 153: t = 0.300000, dt = 0.001172
   ```

   À la fin de l'exécution, le répertoire contient `getting_started_init.xdmf` et `getting_started.xdmf`, chacun accompagné de son fichier de données `.h5`.

:::{remark}
Si vous avez compilé {{ project }} depuis les sources, vous pouvez aussi compiler ce programme dans le répertoire de compilation du dépôt, sans créer votre propre projet :

```bash
cmake --build build --target tutorial-getting-started
./build/demos/tutorial/tutorial-getting-started
```

:::

## Visualiser le résultat

1. Dans ParaView, choisissez *File > Open* et sélectionnez `getting_started_init.xdmf` et `getting_started.xdmf`.
2. Cliquez sur *Apply*.
3. Choisissez `u` dans le menu de coloration de la barre d'outils.
   Le disque s'est déplacé de $(0.3, 0.3)$ à $(0.6, 0.6)$.
   Son bord est plus lisse qu'à $t = 0$ : le schéma décentré amont est d'ordre un et diffuse la solution.
4. Choisissez `level` dans le menu de coloration.
   Les cellules les plus fines, de niveau 8, suivent le bord du disque, et les cellules qui en sont éloignées sont plus grossières, jusqu'au niveau 4.
   Pour voir les cellules elles-mêmes, choisissez *Surface With Edges* dans le menu de représentation.

La figure ci-dessous montre les deux champs à $t = 0.3$, obtenus en exécutant le programme avec ses options par défaut.
Le maillage final compte 13 333 cellules, contre 65 536 pour un maillage uniforme de niveau 8.

```{figure} ./figures/getting_started_final.png
:alt: Deux tracés carrés du carré unité à t = 0.3. À gauche, le champ u : un disque sombre centré près de (0.6, 0.6) sur fond blanc, au bord légèrement flou. À droite, les niveaux des cellules : une bande de cellules de niveau 8 le long du bord du disque, des cellules de niveau 6 à l'intérieur du disque, et des cellules de niveaux 4 et 5 vers le bord du domaine.
:width: 100%

Le champ `u` (à gauche) et le niveau de chaque cellule (à droite) à $t = 0.3$.
```

## Modifier les paramètres

Le programme lit les options de {{ project }} sur la ligne de commande.
Relancez-le avec un seuil plus petit :

```bash
./build/getting_started --mr-eps 1e-5
```

La bande de cellules fines autour du disque s'élargit, car davantage de détails dépassent le seuil.
Avec `--max-level 9`, les cellules les plus fines sont deux fois plus petites, et le pas de temps aussi : le programme affiche 308 lignes.
`./build/getting_started --help` liste toutes les options.

## Ce que nous avons construit

Nous avons écrit un solveur de volumes finis pour l'équation d'advection sur un maillage que {{ project }} adapte à chaque pas de temps, nous l'avons compilé avec CMake contre la bibliothèque installée, et nous avons examiné la solution et les niveaux du maillage dans ParaView.
Le maillage adapté compte moins de cellules qu'un maillage uniforme de niveau 8, et il est aussi fin que ce dernier là où la solution varie.

## Pour aller plus loin

- Découvrez comment {{ project }} stocke les maillages et les champs dans les tutoriels {doc}`sur les intervalles <interval>` et {doc}`sur les champs <field>`, puis suivez les autres tutoriels de cette section.
- Suivez le {doc}`cours pratique samurai <hands_on>`, un parcours guidé qui mène d'un solveur de Burgers naïf aux équations d'Euler.
- Parcourez la {doc}`galerie samurai <../gallery>` pour trouver des simulations complètes dont partir, et les {doc}`démos <../demos>` pour les programmes fournis avec {{ project }}.
- Pour une tâche précise, consultez les guides pratiques : [créer un maillage](../howto/mesh.md), [définir les options de ligne de commande](../howto/options.md), [sauvegarder les résultats](../howto/save.md) et [les visualiser](../howto/plot.md).
- Lisez `demos/FiniteVolume/advection_2d.cpp` dans le dépôt : c'est le même problème, avec des options pour les paramètres, plusieurs fichiers de sortie et des fichiers de reprise.
