// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <cmath>
#include <iostream>

#include <samurai/geometry/geometry.hpp>

int main()
{
    using Geometry = samurai::Geometry<2>;

    // A closed contour, counterclockwise
    const samurai::Surface<2> contour(
        {
            {0., 0.},
            {2., 0.},
            {2., 1.},
            {0., 1.}
    },
        {{0, 1}, {1, 2}, {2, 3}, {3, 0}});

    // A disc, from its signed distance and a box that holds it
    const Geometry disc(
        [](const auto& x)
        {
            return std::hypot(x[0], x[1]) - 0.25;
    },
        {{-0.25, -0.25}, {0.25, 0.25}});

    // A body with a bore, moved and named
    auto body = Geometry(contour).named("wall")
              - disc.translated({1., 0.5}).named("bore");
    body = body.translated({3., 0.});

    // One more name where a condition on the point and on the outward normal is
    // true
    body = body.label("inlet",
                      [](const auto&, const auto& normal)
                      {
                          return normal[0] < -0.99;
                      });

    std::cout << "(3.5, 0.5) is inside: " << std::boolalpha
              << body.contains({3.5, 0.5}) << '\n';
    std::cout << "(4, 0.5) is inside: " << body.contains({4., 0.5}) << '\n';

    // Where does the segment from (2, 0.5) to (4, 0.5) cross the boundary?
    for (const auto& crossing : body.crossings({2., 0.5}, {4., 0.5}))
    {
        std::cout << (crossing.enters ? "enters" : "leaves")
                  << " at x = " << 2. + 2. * crossing.t << ", names:";
        for (const auto& name : body.label_names(crossing.label))
        {
            std::cout << ' ' << name;
        }
        std::cout << '\n';
    }
    return 0;
}
