# Chronomètres

Cette page documente les chronomètres de {{ project }}.
`samurai::Timers` est un registre de chronomètres nommés : un chronomètre démarré pendant qu'un autre tourne devient son enfant, et `print()` affiche la hiérarchie avec, pour chaque chronomètre, le temps, le nombre d'appels et le nombre de cellules traitées.
`samurai::times::timers` est le registre qu'utilisent {{ project }} et `samurai::ScopedTimer` ; `samurai::ScopedTimer` démarre un chronomètre à sa construction et l'arrête à la sortie de sa portée.
`samurai::initialize` active le registre lorsque le programme est lancé avec `--timers`, et `samurai::finalize` affiche le rapport.
Incluez `samurai/timers.hpp` pour disposer de l'ensemble.
Pour chronométrer votre propre code, consultez le {doc}`guide pratique sur les chronomètres <../howto/timers>`.

## Chronomètre de portée

```{doxygenclass} samurai::ScopedTimer
:members: ScopedTimer, set_cells, ~ScopedTimer
:undoc-members:
```

## Registre de chronomètres

```{doxygenvariable} samurai::times::timers
```

```{doxygenclass} samurai::Timers
:members:
:undoc-members:
```
