# Classe Box

`samurai::Box` est un hyperrectangle en coordonnées réelles, défini par ses coins minimal et maximal.
Elle décrit la géométrie avant la discrétisation : un maillage se construit sur une boîte, ou sur un domaine formé de plusieurs boîtes et de trous.
La classe fournit la longueur de la boîte dans chaque direction, ainsi que l'intersection et la différence de deux boîtes.
Pour construire un domaine à partir de boîtes, consultez le {doc}`guide pratique sur les boîtes <../howto/box>`.

```{doxygenclass} samurai::Box
:members:
```
