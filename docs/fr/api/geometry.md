# Géométrie d'un corps

`samurai::Geometry` est la forme d'un corps solide, construite à partir d'une surface, d'une fonction ou d'autres géométries.
Elle indique si un point est à l'intérieur, et où un segment traverse le bord, avec la normale et les noms de la partie traversée.
Pour en construire une, consultez le {doc}`guide pratique sur la géométrie <../howto/geometry>`.

```{doxygenclass} samurai::Geometry
:members:
```

```{doxygenstruct} samurai::Crossing
:members:
```

## Surfaces

`samurai::Surface` contient les facettes d'un corps : des segments en 2D, des triangles en 3D.

```{doxygenclass} samurai::Surface
:members:
```

```{doxygenfunction} samurai::read_surface
```

## Cellules autour d'une surface

`samurai::from_geometry` construit un tableau de cellules (cell array) autour d'une surface.

```{doxygenfunction} samurai::from_geometry(const Surface<dim> &surface, std::size_t start_level, std::size_t max_level, bool keep_outside, bool keep_inside)
```

```{doxygenfunction} samurai::from_geometry(const std::filesystem::path &input_file, std::size_t start_level, std::size_t max_level, bool keep_outside, bool keep_inside)
```
