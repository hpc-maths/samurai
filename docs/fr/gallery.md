# Galerie samurai

La [galerie samurai](https://hpc-maths.github.io/samurai-gallery/) présente des simulations complètes réalisées avec {{ project }}.
Chaque cas dispose d'une page qui donne les équations, la méthode numérique, le code source et une vidéo de la solution avec son maillage adapté.
Choisissez le cas le plus proche de votre problème, compilez-le, puis modifiez-le à partir de là.

La galerie a son propre dépôt, [hpc-maths/samurai-gallery](https://github.com/hpc-maths/samurai-gallery).
Pour des programmes plus courts fournis avec les sources de {{ project }}, consultez les {doc}`démos <demos>`.

## Cas

Les cas sont regroupés par catégorie, comme dans les dossiers `cases/<category>/<name>/` du dépôt.
Ce sont tous des simulations volumes finis 2D ou 1D sur un maillage adapté par multirésolution.

### Prise en main

| Cas | Ce qu'il montre |
| --- | --- |
| [Advection linéaire d'un disque](https://hpc-maths.github.io/samurai-gallery/cases/getting-started/advection-2d/) | Un disque est transporté en diagonale tandis que le maillage multirésolution suit ses bords. Le {doc}`tutoriel de prise en main <tutorial/getting_started>` explique le même problème ligne par ligne. |

### Hyperbolique

| Cas | Ce qu'il montre |
| --- | --- |
| [Équation de Burgers (1D)](https://hpc-maths.github.io/samurai-gallery/cases/hyperbolic/burgers-1d/) | Un chapeau régulier se raidit en choc, et le maillage suit le front. |
| [Équation de Burgers (2D)](https://hpc-maths.github.io/samurai-gallery/cases/hyperbolic/burgers-2d/) | Un chapeau radial se raidit en fronts non linéaires. |
| [Double réflexion de Mach](https://hpc-maths.github.io/samurai-gallery/cases/hyperbolic/double-mach-reflection/) | Un choc à Mach 10 heurte une rampe et produit la configuration de double réflexion de Mach. |
| [Tourbillon isentropique](https://hpc-maths.github.io/samurai-gallery/cases/hyperbolic/isentropic-vortex/) | Un tourbillon régulier est advecté à travers le domaine ; la solution exacte est connue. |
| [Instabilité de Kelvin-Helmholtz](https://hpc-maths.github.io/samurai-gallery/cases/hyperbolic/kelvin-helmholtz/) | Deux couches de cisaillement s'enroulent en tourbillons, que le maillage suit pendant leur croissance. |
| [Problème de Riemann 2D (configuration 3)](https://hpc-maths.github.io/samurai-gallery/cases/hyperbolic/riemann-2d/) | Quatre états constants se rencontrent en un point et interagissent par des chocs, des discontinuités de contact et un jet. |
| [Problème de Riemann 2D (configuration 4)](https://hpc-maths.github.io/samurai-gallery/cases/hyperbolic/riemann-2d-config4/) | Quatre états constants interagissent par des chocs et des discontinuités de contact. |
| [Problème de Riemann 2D (configuration 12)](https://hpc-maths.github.io/samurai-gallery/cases/hyperbolic/riemann-2d-config12/) | Quatre états constants interagissent par des chocs et des discontinuités de contact. |
| [Onde de souffle de Sedov](https://hpc-maths.github.io/samurai-gallery/cases/hyperbolic/sedov-blast/) | Un dépôt ponctuel d'énergie engendre une onde de souffle circulaire, et le maillage se raffine sur le choc. |
| [Tube à choc de Sod](https://hpc-maths.github.io/samurai-gallery/cases/hyperbolic/sod-shock-tube/) | Le tube à choc de Sod, tourné en 2D : une détente, une discontinuité de contact et un choc. |

### Interfaces

| Cas | Ce qu'il montre |
| --- | --- |
| [Level-set dans un écoulement tourbillonnaire](https://hpc-maths.github.io/samurai-gallery/cases/interfaces/level-set-2d/) | Un écoulement tourbillonnaire étire une interface circulaire en un filament. Le {doc}`tutoriel level-set <tutorial/level_set>` présente la méthode. |
| [Atomisation isotherme à deux échelles](https://hpc-maths.github.io/samurai-gallery/cases/interfaces/two-scale-capillarity/) | Un jet d'air cisaille une colonne de liquide qui se fragmente, avec un transfert de masse de l'interface résolue vers une phase dispersée. |

### Transport

| Cas | Ce qu'il montre |
| --- | --- |
| [Convection linéaire autour d'un obstacle](https://hpc-maths.github.io/samurai-gallery/cases/transport/linear-convection-obstacle/) | Un profil carré est transporté en diagonale le long d'un obstacle solide. |

## Contenu d'un cas

Chaque cas est un dossier autonome, `cases/<category>/<name>/`.
Son fichier `case.yaml` contient les métadonnées (titre, équation, dimension, adaptation), les options de ligne de commande de chaque exécution et la version du code avec laquelle le cas est testé :

- un cas qui a ses propres `main.cpp` et `CMakeLists.txt` fixe la version de {{ project }} avec `samurai.ref` (un tag, un commit ou une branche). La galerie compile exactement cette version de {{ project }} et y lie le cas.
- un cas qui exécute un solveur externe fondé sur {{ project }}, comme les cas Euler compressible de [samurai-euler](https://github.com/hpc-maths/samurai-euler), a à la place un bloc `engine` : `engine.repo` et `engine.ref` indiquent le solveur et sa version, et l'environnement propre au solveur fournit {{ project }}. Ces cas indiquent aussi `mpi` sous `requires`.

Sur le site, la page de chaque cas indique la version avec laquelle il a été testé.
Lisez le `case.yaml` d'un cas avant de le compiler avec une autre version de {{ project }} : un cas n'est vérifié qu'avec la version qu'il fixe.

## Compiler et exécuter un cas

Le dépôt de la galerie compile, exécute et produit les médias d'un cas avec un seul script.

1. Clonez le dépôt et créez son environnement micromamba, qui fournit les compilateurs, les dépendances de {{ project }} et les paquets Python qui produisent les médias :

   ```bash
   git clone https://github.com/hpc-maths/samurai-gallery.git
   cd samurai-gallery
   micromamba create -f environment.yml
   micromamba activate samurai-gallery
   ```

2. Exécutez le cas avec le profil `ci`, l'exécution courte à basse résolution :

   ```bash
   bash infra/build_case.sh cases/getting-started/advection-2d ci
   ```

   Le script compile la version de {{ project }} fixée dans `case.yaml` dans un cache sous `~/.cache/samurai-gallery`, puis compile le cas, l'exécute et produit les médias.
   Vous n'avez pas besoin d'installer {{ project }} vous-même.
   Remplacez `ci` par `hero` pour l'exécution à haute résolution.

À la fin du script, le dossier du cas contient `thumbnail-light.png`, `thumbnail-dark.png`, `preview-light.mp4` et `preview-dark.mp4`, et les sorties HDF5 de l'exécution se trouvent dans son sous-dossier `.output/`.

Un cas qui a un `main.cpp` est aussi un projet CMake ordinaire qui appelle `find_package(samurai CONFIG REQUIRED)`.
Si {{ project }} est installé avec conda, comme dans le {ref}`guide d'installation <install-with-conda>`, dans la version indiquée par `samurai.ref`, vous pouvez compiler le cas sans le script de la galerie :

```bash
cd cases/getting-started/advection-2d
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$CONDA_PREFIX
cmake --build build
./build/gallery-advection-2d --Tf 0.6 --min-level 4 --max-level 8
```

Le nom de la cible et les options de chaque exécution se trouvent dans le bloc `run` de `case.yaml`.

## Ajouter un cas

Le [guide de contribution de la galerie](https://github.com/hpc-maths/samurai-gallery/blob/main/CONTRIBUTING.md) explique comment créer le squelette d'un cas avec `scripts/new-case.py`, remplir ses fichiers, le tester avec `infra/build_case.sh` et ouvrir une pull request.
La CI de la galerie valide le cas, le compile, l'exécute et produit ses médias.
