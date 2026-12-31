# Geometry of a body

`samurai::Geometry` is the shape of a solid body, built from a surface, from a function, or from other geometries.
It tells whether a point is inside, and where a segment crosses the boundary, with the normal and the names of the part that is crossed.
For how to build one, see the {doc}`geometry how-to <../howto/geometry>`.

```{doxygenclass} samurai::Geometry
:members:
```

```{doxygenstruct} samurai::Crossing
:members:
```

## Surfaces

`samurai::Surface` holds the facets of a body: segments in 2D, triangles in 3D.

```{doxygenclass} samurai::Surface
:members:
```

```{doxygenfunction} samurai::read_surface
```

## Cells around a surface

`samurai::from_geometry` builds a cell array around a surface.

```{doxygenfunction} samurai::from_geometry(const Surface<dim> &surface, std::size_t start_level, std::size_t max_level, bool keep_outside, bool keep_inside)
```

```{doxygenfunction} samurai::from_geometry(const std::filesystem::path &input_file, std::size_t start_level, std::size_t max_level, bool keep_outside, bool keep_inside)
```
