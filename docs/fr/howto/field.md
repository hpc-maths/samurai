# Guide pratique : créer un champ samurai

Un champ samurai stocke des données sur les cellules d'un maillage samurai.
Ce guide montre comment créer un champ, lui donner des valeurs initiales et vérifier son contenu.
La démarche est la même sur les maillages uniformes, multirésolution et adaptatifs.

Deux sortes de champs sont disponibles :

- les **champs scalaires** stockent une valeur par cellule ;
- les **champs vectoriels** stockent un nombre fixe de valeurs (les composantes) par cellule.

## Avant de commencer

Il vous faut un maillage samurai.
Si vous n'en avez pas encore, suivez d'abord le [guide pratique sur les maillages](mesh.md).

Incluez `<samurai/field.hpp>` pour accéder aux fonctions sur les champs.

## Créer un champ scalaire

Appelez `samurai::make_scalar_field` avec le type des valeurs, un nom et le maillage.
L'exemple ci-dessous crée un champ nommé `u`, de type `double`, sur un maillage multirésolution 2D de niveaux 2 à 5 :

```{literalinclude} snippet/field/scalar_field.cpp
  :language: c++
```

Remplacez `double` par le type de valeurs dont vous avez besoin (`float`, `int`, `std::size_t`, ...).
Si vous omettez l'argument template, le type des valeurs est `double`.

## Créer un champ vectoriel

Appelez `samurai::make_vector_field` avec le type des valeurs, le nombre de composantes, un nom et le maillage.
L'exemple ci-dessous crée un champ nommé `v` à 3 composantes de type `double` :

```{literalinclude} snippet/field/vector_field.cpp
  :language: c++
```

`samurai::make_vector_field<3>("v", mesh)` est une forme abrégée pour un champ vectoriel de `double`.

## Donner des valeurs initiales au champ

```{important}
Les formes à deux arguments `make_scalar_field<double>("u", mesh)` et `make_vector_field<double, 3>("v", mesh)` allouent les valeurs sans les initialiser : le champ contient des valeurs arbitraires tant que vous n'y avez rien écrit.
Choisissez l'une des formes ci-dessous, ou remplissez vous-même le champ avant de le lire.
```

Les deux fonctions acceptent des arguments supplémentaires qui fixent les valeurs initiales.
Ces formes sont les mêmes pour les champs scalaires et vectoriels.
Les exemples de cette section construisent un maillage de niveaux 0 et 1, qui compte 4 cellules après sa création, et affichent le champ pour que vous puissiez voir ses valeurs.

### Affecter une constante

Passez la constante après le maillage.
Toutes les valeurs du champ, cellules fantômes comprises, reçoivent cette constante :

```{literalinclude} snippet/field/init_constant.cpp
  :language: c++
```

Le programme affiche :

```{literalinclude} snippet/field/init_constant_output.txt
  :language: text
  :tab-width: 4
```

Chaque ligne correspond à une cellule : son niveau, les coordonnées de son centre, son indice dans le stockage du champ et sa valeur.
Pour un champ vectoriel, la valeur donne la liste des composantes.
Le programme indente chaque ligne par une tabulation, représentée ici par quatre espaces.

### Évaluer une fonction aux centres des cellules

Passez une fonction après le maillage.
Elle reçoit les coordonnées du centre de la cellule et renvoie la valeur de la cellule.
Les cellules fantômes sont mises à 0.
Utilisez cette forme pour une valeur ponctuelle d'une condition initiale analytique :

```{literalinclude} snippet/field/init_function.cpp
  :language: c++
  :start-at: // 1 on the left half
  :end-at: std::cout << u
  :dedent:
```

Les cellules de la moitié gauche reçoivent 1, les autres 0 :

```{literalinclude} snippet/field/init_function_output.txt
  :language: text
  :tab-width: 4
```

Le programme complet se trouve dans `docs/source/howto/snippet/field/init_function.cpp` ; le maillage est le même que dans l'exemple précédent.

### Moyenner une fonction sur chaque cellule

Passez un objet `samurai::GaussLegendre<degree>` après la fonction pour stocker la moyenne de la fonction sur la cellule au lieu de sa valeur au centre.
La quadrature est exacte pour les polynômes de degré au plus `degree`, et les cellules fantômes sont mises à 0.
Utilisez cette forme lorsque votre schéma travaille sur des moyennes par cellule, comme les schémas volumes finis :

```{literalinclude} snippet/field/init_gauss_legendre.cpp
  :language: c++
  :start-at: auto f =
  :end-at: std::cout << u
  :dedent:
```

Pour $f(x, y) = x^2$, la moyenne sur une cellule de centre $x_c$ et de côté $h$ vaut $x_c^2 + h^2 / 12$.
Avec $h = 0.5$, les cellules centrées en $x_c = 0.25$ reçoivent $0.0625 + 0.0208 = 0.0833$ au lieu de la valeur au centre $0.0625$ :

```{literalinclude} snippet/field/init_gauss_legendre_output.txt
  :language: text
  :tab-width: 4
```

Le programme complet se trouve dans `docs/source/howto/snippet/field/init_gauss_legendre.cpp`.

### Remplir un champ existant

Pour fixer ou réinitialiser les valeurs d'un champ existant, appelez `fill` :

```{literalinclude} snippet/field/fill_field.cpp
  :language: c++
  :start-at: u.fill
  :end-at: u.fill
  :dedent:
```

Toutes les valeurs du champ, cellules fantômes comprises, reçoivent la valeur passée.
Pour fixer les valeurs cellule par cellule, consultez le [guide pratique sur les boucles](loop.md).

## Vérifier le résultat

Affichez le champ avec `std::cout << u`, comme dans les exemples ci-dessus, pour voir la valeur de chaque cellule.
La sortie commence par `Field u`, suivi d'une ligne par cellule.
Elle liste les cellules du maillage, sans les cellules fantômes.
Sur un maillage multirésolution de niveaux 2 à 5, comme dans les premiers exemples de ce guide, toutes les cellules sont au niveau 5 après la création, ce qui donne 1024 lignes.

Si vous compilez avec l'option `SAMURAI_CHECK_NAN`, les formes à deux arguments remplissent les champs à virgule flottante de NaN au lieu de les laisser non initialisés, de sorte qu'une valeur que vous avez oublié de fixer apparaît comme `nan`.
Avec cette option, l'affichage d'un champ liste aussi les cellules fantômes.
Consultez le [guide pratique sur CMake](cmake.md) pour activer cette option.

## Étapes suivantes

- [Parcourir les cellules d'un maillage](loop.md) pour calculer et mettre à jour les valeurs des champs.
- [Sauvegarder un maillage et ses champs](save.md) pour les post-traiter dans ParaView.
- {doc}`Stockage d'un champ et accès à ses valeurs <../tutorial/field>`, le tutoriel qui explique comment un champ stocke ses valeurs et y accède.
