# Guide pratique : construire un domaine avec des obstacles

Ce guide explique comment construire un maillage {{ project }} autour d'obstacles : des trous découpés dans une boîte, un obstacle décrit par une fonction ou un objet 3D lu dans un fichier de surface.
Il se termine par une démo volumes finis qui transporte une solution autour d'un obstacle.

## Avant de commencer

- Vous savez définir un domaine à partir de boîtes avec `samurai::DomainBuilder` : voir le [guide pratique sur les boîtes](box.md).
- Vous connaissez les types de maillage et leurs niveaux : voir le [guide pratique sur les maillages](mesh.md).
- Votre programme compile avec {{ project }} : voir le [guide pratique sur CMake](cmake.md).

Choisissez la méthode selon la forme de vos obstacles :

| Obstacles | Méthode | Dimension | Dépendance supplémentaire |
| --- | --- | --- | --- |
| Boîtes alignées sur les axes | `samurai::DomainBuilder::remove` | 2D ou 3D | Aucune |
| Forme quelconque donnée par une fonction des coordonnées | Liste de cellules filtrée par la fonction | 2D ou 3D | Aucune |
| Surface dans un fichier (OBJ ou STL) | `samurai::read_surface` et `samurai::from_geometry` | 2D ou 3D | Aucune |

## Découper des obstacles en forme de boîte

Appelez `remove` sur un `samurai::DomainBuilder` une fois par obstacle, puis passez le builder à `samurai::mra::make_mesh`.
Ce programme découpe deux obstacles carrés de côté 0,25 dans un canal $2 \times 1$ et affiche l'aire couverte par ses cellules :

```{literalinclude} snippet/geometry/two_holes.cpp
  :language: c++
```

Avec `-DBUILD_SNIPPETS=ON`, CMake le compile sous la cible `two_holes`.
Il affiche :

```{literalinclude} snippet/geometry/two_holes_output.txt
  :language: text
```

L'aire couverte est celle du canal moins celle des deux obstacles, $2 - 2 \times 0.25^2 = 1.875$.
{{ project }} déduit la longueur des cellules des boîtes : ici, la longueur au niveau 0 vaut 0,25, donc une cellule au niveau maximal 5 a pour côté $0.25 / 2^5 = 0.0078125$.

Un maillage construit avec `DomainBuilder` ne peut pas être périodique.
Avec MPI, les solveurs PETSc refusent un domaine troué : les schémas explicites y tournent sur un nombre quelconque de processus.
Le [guide pratique sur les boîtes](box.md) détaille cette limite et la taille minimale d'un trou.

## Creuser un obstacle à partir d'une fonction level-set

Lorsque l'obstacle n'est pas une boîte, décrivez-le par une fonction des coordonnées, maillez sa boîte englobante et conservez les cellules dont le centre est hors de l'obstacle.
L'exemple ci-dessous utilise la fonction level-set $\phi$ d'un disque de rayon 0,2 centré en $(0.5, 0.5)$ : $\phi < 0$ dans l'obstacle et $\phi > 0$ dans le fluide.
Une fonction qui renvoie `true` hors de l'obstacle s'utilise de la même façon.

1. Définissez la fonction :

   ```{literalinclude} snippet/geometry/disc_obstacle.cpp
     :language: c++
     :start-at: auto phi
     :end-at: };
     :dedent:
   ```

2. Maillez la boîte englobante avec `samurai::mra::make_mesh`.
   Toutes les cellules de ce premier maillage sont au niveau maximal.

   ```{literalinclude} snippet/geometry/disc_obstacle.cpp
     :language: c++
     :start-at: samurai::Box<double, dim> box
     :end-at: auto mesh
     :dedent:
   ```

3. Copiez dans une liste de cellules les cellules dont le centre est dans le fluide.
   Donnez à la liste de cellules l'origine et le facteur d'échelle du premier maillage, afin que les coordonnées entières des cellules gardent leur sens.

   ```{literalinclude} snippet/geometry/disc_obstacle.cpp
     :language: c++
     :start-at: using mesh_t
     :end-before: // 3.
     :dedent:
   ```

4. Construisez le maillage à partir de la liste de cellules, avec la même configuration :

   ```{literalinclude} snippet/geometry/disc_obstacle.cpp
     :language: c++
     :start-at: mesh = samurai::mra::make_mesh(cl, config);
     :end-at: mesh = samurai::mra::make_mesh(cl, config);
     :dedent:
   ```

Le domaine du nouveau maillage est l'ensemble des cellules conservées : les conditions aux limites d'un champ s'appliquent donc sur le bord de l'obstacle comme sur le bord de la boîte.
Le bord de l'obstacle est un escalier de cellules au niveau maximal : augmentez `max_level` pour suivre la forme de plus près.

Contrairement à `DomainBuilder`, `make_mesh` ne vérifie pas la taille d'un obstacle creusé de cette façon (voir la section de dépannage du [guide pratique sur les boîtes](box.md)).

### Vérifier l'aire couverte

Le programme complet se trouve dans `docs/source/howto/snippet/geometry/disc_obstacle.cpp` (cible `disc_obstacle`).
Après avoir construit le maillage, il compare l'aire des cellules à l'aire exacte $2 - \pi \times 0.2^2$ :

```{literalinclude} snippet/geometry/disc_obstacle.cpp
  :language: c++
  :start-at: using mesh_id_t
  :end-before: // 4.
  :dedent:
```

```{literalinclude} snippet/geometry/disc_obstacle_output.txt
  :language: text
  :end-before: level 2:
```

Les cellules couvrent le canal privé du disque à 0,12 % près, avec des cellules de côté $1/64$ au niveau 6.

### Adapter le maillage autour de l'obstacle

Le programme donne ensuite à un champ `u` la valeur $e^{-50 \phi}$, qui varie rapidement près du disque, lui associe une condition aux limites de Neumann et adapte le maillage par multirésolution (voir le [guide pratique sur l'adaptation](adapt.md)) :

```{literalinclude} snippet/geometry/disc_obstacle.cpp
  :language: c++
  :start-at: auto u_init
  :end-at: adapt(samurai::mra_config
  :dedent:
```

Il affiche le nombre de cellules à chaque niveau :

```{literalinclude} snippet/geometry/disc_obstacle_output.txt
  :language: text
  :start-at: level 2:
```

Les 1368 cellules du maillage adapté couvrent toujours une aire de 1,87207 : aucune cellule grossière ne déborde dans l'obstacle.
Le programme enregistre `u` et le niveau de chaque cellule dans `disc_obstacle.h5` ; voici le maillage de ce fichier :

```{diagram}
:figure: disc_obstacle_mesh

Le programme conserve une cellule de niveau 6 lorsque son centre est hors du disque : le bord du trou est donc un escalier de cellules de niveau 6, et le cercle exact, en rouge, traverse les cellules conservées de l'escalier et le trou, jamais une cellule plus grossière.
Les cellules de niveau 6 sont hachurées en rouge ; loin du disque, l'adaptation fusionne les cellules jusqu'au niveau 2.
Quatre marques d'angle sur le canal encadrent le carré [0.25, 0.75) × [0.25, 0.75) autour du disque, que la vue placée sous le canal agrandit.
```

## Lancer un schéma autour d'un obstacle

La démo `demos/FiniteVolume/linear_convection_obstacle.cpp` transporte un carré où $u = 1$ à la vitesse $(1, -1)$ sur le carré $[-1, 1]^2$ percé du trou $[0, 0.4]^2$.
Elle utilise un schéma de convection WENO d'ordre cinq, un schéma en temps SSP-RK3 et une adaptation par multirésolution entre les niveaux 1 et 3.
Le champ de vitesse a une condition de Dirichlet nulle : le bord de la boîte et le bord du trou sont donc des parois.

1. Compilez la démo :

   ```bash
   cmake -S . -B build -DBUILD_DEMOS=ON
   cmake --build build \
       --target finite-volume-linear-convection-obstacle
   ```

2. Lancez-la jusqu'à $t = 3$, le temps final par défaut, en enregistrant 12 instantanés :

   ```bash
   ./build/demos/FiniteVolume/finite-volume-linear-convection-obstacle \
       --nfiles 12
   ```

   Elle affiche une ligne par pas de temps et se termine par un résumé de l'ensemble du maillage, qui ne dépend pas du nombre de processus MPI :

   ```text
   iteration 504: t = 3.00, dt = 0.0059375
   iteration 505: t = 3.00, dt = 0.0015625000000208545
   mass = 2.499999999999922e-01, L2 norm = 2.000000001906928e+01, min = -2.876778834407366e-05, max = 1.600000001525541e+03
   cells per level: 1: 1520 2: 48 3: 64
   ```

3. Ouvrez `linear_convection_obstacle_ite_<n>.xdmf`, de `_ite_0` (état initial) à `_ite_12` (état final), dans ParaView.
   Chaque fichier contient `u` et le niveau de chaque cellule.

Pour vérifier le calcul, sommez $u$ multiplié par l'aire de la cellule sur les cellules de chaque instantané : le résultat reste égal à 0,25, l'aire du carré initial, dans les 13 fichiers, et les cellules couvrent une aire de 3,84, celle de la boîte moins le trou.
Aucune masse ne sort par les parois : le carré s'accumule contre le bord du trou sur son passage, puis contre les parois de la boîte ; dans le dernier instantané, toute la masse se trouve dans la cellule du coin inférieur droit, de côté 0,0125, où $u = 0.25 / 0.0125^2 = 1600$.

## Décrire une forme et nommer ses parties

`samurai::Geometry`, dans `samurai/geometry/geometry.hpp`, contient la forme d'un corps et répond à deux questions : un point est-il à l'intérieur, et où un segment traverse-t-il le bord ?
Aucun schéma ne l'utilise encore : elle prépare les conditions aux limites sur les obstacles.

Construisez-la à partir d'une surface ou d'une fonction négative à l'intérieur du corps, puis combinez les formes avec `|` (union), `&` (intersection) et `-` (différence), et déplacez-les avec `translated`, `rotated` et `scaled`.
`named` donne un nom à tout le bord, et `label` à la partie où une condition est vraie :

```{literalinclude} snippet/geometry/shape.cpp
  :language: c++
  :start-at: // A closed contour
  :end-before: return 0;
  :dedent:
```

Il affiche :

```{literalinclude} snippet/geometry/shape_output.txt
  :language: text
```

Le segment entre par l'entrée (`inlet`) et sort du corps là où commence l'alésage (`bore`).

Une géométrie construite à partir d'une surface donne toutes les traversées d'un segment.
Une géométrie construite à partir d'une fonction en donne une quand les extrémités du segment sont de côtés différents, et aucune sinon : elle manque donc une partie plus mince que le segment :

```c++
const samurai::Geometry<2> disc(
    [](const auto& x) { return std::hypot(x[0], x[1]) - 0.25; },
    {{-0.25, -0.25}, {0.25, 0.25}},
    [](const auto& x) { return samurai::Geometry<2>::point_t{x[0], x[1]}; }); // gradient, of any length

disc.crossings({-1., 0.}, {0., 0.}).size(); // 1
disc.crossings({-1., 0.}, {1., 0.}).size(); // 0, although the segment goes in and out
```

Les normales viennent du gradient de la fonction.
Sans le troisième argument, `crossings` le calcule par différences, sur $10^{-5}$ de la longueur du segment ou de la boîte, et au moins $10^{-10}$ de la plus grande coordonnée.
Elle lève `std::runtime_error` là où elles sont nulles.

Aucun bord n'est vu entre deux corps qui partagent une face, même quand chacun la découpe en ses propres triangles.
Seul un interstice de la taille des erreurs d'arrondi est ignoré pour cela, environ $10^{-14}$ fois la plus grande coordonnée ou $4 \times 10^{-12}$ fois la longueur du segment.

`samurai::read_surface<dim>(path)`, dans `samurai/geometry/surface_io.hpp`, lit la surface d'un corps dans un fichier :

| Fichier | Dimension | Contenu utilisé | Noms |
| --- | --- | --- | --- |
| `.obj` | 3D | Polygones (`f`), découpés en triangles | Groupes (`g`) et matériaux (`usemtl`) |
| `.obj` | 2D | Lignes (`l`), avec les deux premières coordonnées des sommets | Groupes (`g`) et matériaux (`usemtl`) |
| `.stl`, texte ou binaire | 3D | Triangles | Nom de chaque `solid` d'un fichier texte |

Les facettes doivent être orientées vers l'extérieur, la convention habituelle de ces fichiers : `read_surface` lève `std::invalid_argument` quand deux facettes voisines ont des orientations opposées.
Quand la surface a des trous, {{ project }} les bouche sans message, et `nb_open_edges()` de la surface n'est alors pas nul.
Un trou est bouché par un cône qui joint son contour à la moyenne de ses sommets : vérifiez le résultat quand le trou est grand.

## Construire un maillage autour d'une surface

`samurai::from_geometry<dim>`, dans `samurai/io/from_geometry.hpp`, construit un tableau de cellules (cell array) autour d'une surface, donnée par un fichier ou par une `samurai::Surface`.
Elle couvre la boîte de la surface, avec une marge de deux cellules, au niveau `start_level`.
Niveau par niveau jusqu'à `max_level`, elle raffine les cellules que la surface traverse.
Par défaut, elle ne conserve que ces cellules, au niveau `max_level`.
Une cellule de niveau $l$ a pour longueur $L / 2^l$, où $L$ est la plus grande longueur de cette boîte.
La fonction renvoie un `samurai::CellArray<dim>`, et non un maillage :

```c++
auto cells = samurai::from_geometry<3>("body.obj", {.max_level = 6, .keep_inside = true});
```

| Option | Signification |
| --- | --- |
| `start_level` | Niveau du premier maillage uniforme de la boîte. Vaut 1 par défaut. |
| `max_level` | Niveau des cellules que la surface traverse. À toujours donner. |
| `keep_outside` | Conserve aussi les cellules dont le centre est hors de la surface. Vaut `false` par défaut. |
| `keep_inside` | Conserve aussi les cellules dont le centre est à l'intérieur de la surface. Vaut `false` par défaut. |

La démo `mesh-from-obj` l'appelle en 3D, applique `make_graduation` au résultat et enregistre les cellules avec leur niveau.

1. Configurez en activant les démos, puis compilez la cible :

   ```bash
   cmake -S . -B build -DBUILD_DEMOS=ON
   cmake --build build --target mesh-from-obj
   ```

2. Lancez-la sur l'une des deux surfaces fournies avec la démo, `apple.obj` ou `human.obj` :

   ```bash
   ./build/demos/from_obj/mesh-from-obj \
       --input demos/from_obj/apple.obj --max-level 6
   ```

   `apple.obj` a un trou, que {{ project }} bouche : la démo affiche un avertissement.

   | Option | Défaut | Effet |
   | --- | --- | --- |
   | `--input` | (obligatoire) | Fichier de surface, OBJ ou STL. |
   | `--init-level` | `1` | `start_level` de `from_geometry`. |
   | `--max-level` | `8` | `max_level` de `from_geometry`. |
   | `--keep-inside` | désactivée | Conserve les cellules à l'intérieur de l'objet. |
   | `--keep-outside` | désactivée | Conserve les cellules à l'extérieur de l'objet. |
   | `--path` | répertoire courant | Répertoire de sortie. |

3. Ouvrez `mesh_apple.xdmf` (le nom du fichier d'entrée sans extension, préfixé par `mesh_`) dans ParaView et colorez-le selon `level`.

## Voir aussi

- [Guide pratique sur les boîtes](box.md) : domaines formés de boîtes, limites de `DomainBuilder` et taille minimale d'un trou.
- [Guide pratique sur les maillages](mesh.md) : types de maillage, niveaux et configuration.
- [Guide pratique sur l'adaptation](adapt.md) : adaptation par multirésolution.
- [Guide pratique sur la visualisation](plot.md) : ouvrir les fichiers HDF5 et XDMF dans ParaView ou Matplotlib.
