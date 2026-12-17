# Boltzmann sur réseau

{{ project }} exécute des méthodes de Boltzmann sur réseau sur des maillages adaptés par multirésolution.
L'en-tête `samurai/schemes/lbm.hpp` fournit les schémas, et `demos/LBM` contient des programmes pour des problèmes d'advection, d'eaux peu profondes, d'Euler et de Navier-Stokes.
{doc}`schemes` détaille l'un de ces programmes pour montrer comment écrire un schéma, l'exécuter et lui donner des conditions aux limites.

```{toctree}
:maxdepth: 1

schemes
test_cases
```
