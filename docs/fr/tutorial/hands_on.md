# Cours Hands-on samurai

[Hands-on samurai](https://hpc-maths.github.io/2025-hands-on-samurai/) est un cours guidé sur les méthodes de volumes finis avec raffinement adaptatif de maillage dans {{ project }}.
Il part d'un maillage et d'un champ pour aboutir à un solveur 2D des équations d'Euler sur un maillage adaptatif.
Après la mise en place, chaque partie vous fournit un squelette de code à compléter et une solution pour comparer.

Les tutoriels de ce site expliquent le fonctionnement interne de {{ project }} : intervalles, champs, algorithmes sur des sous-ensembles, graduation.
Le cours, lui, se sert de {{ project }} pour construire des simulations complètes, une partie après l'autre.

## Avant de commencer

Le cours suppose que vous connaissez :

- les bases du C++, en particulier les templates et les lambdas ;
- les principes des méthodes de volumes finis ;
- la compilation d'un projet avec CMake.

Pour le suivre sur votre machine, il vous faut :

- Git, pour cloner le dépôt du cours ;
- conda, Miniconda ou Micromamba, pour créer l'environnement du cours ;
- ParaView, pour visualiser les résultats 2D ;
- Python avec matplotlib, pour tracer les résultats 1D (l'environnement du cours installe matplotlib).

## L'environnement du cours

Le dépôt du cours, [hpc-maths/2025-hands-on-samurai](https://github.com/hpc-maths/2025-hands-on-samurai), contient un fichier d'environnement conda, `conda/environment.yml`.
Il crée un environnement nommé `samurai-practical-session` avec les paquets conda-forge suivants :

- {{ project }} ;
- un compilateur C++ (`cxx-compiler`) et CMake ;
- MPI, Boost.MPI (`libboost-mpi`) et HDF5 compilé avec MPI ;
- `h5py` et matplotlib, pour le script de tracé.

La [page de mise en place](https://hpc-maths.github.io/2025-hands-on-samurai/setup) du cours explique comment créer et activer cet environnement.
Elle liste aussi les dépendances à installer vous-même si vous n'utilisez pas conda.

## Parcours d'apprentissage

Le cours comporte six parties, suivies d'une [conclusion](https://hpc-maths.github.io/2025-hands-on-samurai/conclusion) qui résume ce que vous avez appris.
Chaque partie réutilise ce que les précédentes ont construit.

| Partie | Ce que vous construisez |
| --- | --- |
| [Mise en place de l'environnement](https://hpc-maths.github.io/2025-hands-on-samurai/setup) | Un programme de test compilé avec CMake, un exemple 2D ouvert dans ParaView et un exemple 1D tracé avec le script Python `read_mesh.py`. |
| [Maillage et champs](https://hpc-maths.github.io/2025-hands-on-samurai/first-step) | Des maillages multirésolution 1D et 2D et un champ scalaire initialisé par une gaussienne, puis sauvegardé et tracé. Vous bouclez sur les cellules du maillage et sur ses intervalles. |
| [Burgers naïf](https://hpc-maths.github.io/2025-hands-on-samurai/naive-burgers) | Un premier schéma volumes finis pour l'équation de Burgers non visqueuse 1D, avec des pas de temps d'Euler explicite, puis l'adaptation multirésolution du maillage. Vous voyez pourquoi ce schéma perd la conservation aux interfaces entre niveaux. |
| [Mécanisme de flux](https://hpc-maths.github.io/2025-hands-on-samurai/flux-burgers) | L'équation de Burgers réécrite avec le mécanisme de flux de {{ project }}, en 1D et en 2D : un flux conservatif, un flux non conservatif pour l'équation de Burgers vectorielle 2D et un opérateur de diffusion pour le cas visqueux, testé sur un tourbillon de Taylor-Green. |
| [Euler, partie 1](https://hpc-maths.github.io/2025-hands-on-samurai/euler-1) | Un solveur 2D des équations d'Euler compressibles avec les schémas de Rusanov, HLL et HLLC. Les fichiers de départ fournissent les conversions entre variables primitives et conservatives, l'équation d'état et le pas de temps CFL. Le solveur traite un problème de Riemann 2D, d'abord sur un maillage uniforme, puis avec adaptation. |
| [Euler, partie 2](https://hpc-maths.github.io/2025-hands-on-samurai/euler-2) | Le cas test de la double réflexion de Mach, avec des conditions aux limites personnalisées qui dépendent de la position et du temps, et un opérateur de prédiction personnalisé qui garde la densité et la pression positives lors du raffinement du maillage. |

## Où trouver les solutions

Chaque partie après la mise en place est accompagnée de sa solution, dans le dépôt du cours, sous [`practical_session/material`](https://github.com/hpc-maths/2025-hands-on-samurai/tree/main/practical_session/material) :

- les fichiers de départ d'une partie se trouvent dans `practical_session/material/<part>/` (un `CMakeLists.txt`, un fichier source principal et, pour les parties Euler, un dossier `euler`) ;
- sa solution se trouve dans `practical_session/material/<part>/solution/`.

Par exemple, la solution de la partie maillage et champs se trouve dans `practical_session/material/01-first-step/solution/`.
Les deux parties Euler partagent le dossier `04-euler` : leurs solutions se trouvent donc dans `practical_session/material/04-euler/solution/`.
La partie mise en place n'a pas de dossier de solution : son programme est prêt à compiler.

## Pour aller plus loin

- Pour utiliser {{ project }} dans votre propre projet plutôt que dans l'environnement du cours, consultez le {doc}`guide d'installation <../howto/installation>`.
- Pour tracer vos résultats, consultez le {doc}`guide de tracé <../howto/plot>`.
- Pour écrire vos propres fonctions de flux ou utiliser les opérateurs volumes finis fournis, consultez la {doc}`référence des schémas volumes finis <../reference/finite_volume_schemes>`.
