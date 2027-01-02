// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// Adaptive discontinuous Galerkin schemes in two dimensions, on the periodic square [0, 1]^2:
//   --test sine      advection of sin(2 pi (x + y)) along the diagonal: order of accuracy
//   --test rotation  solid body rotation of a slotted disk, a cone and a smooth hump (LeVeque, 1996)
//   --test burgers   Burgers equation from 1/4 + 1/2 sin(2 pi (x + y)): a shock oblique to the grid
//                    forms at t = 1 / (2 pi)

#include "run.hpp"

using point_t = std::array<double, 2>;

struct Advection
{
    std::array<double, 2> flux(const point_t&, double u) const
    {
        return {u, u};
    }

    std::array<double, 2> speed(const point_t&, double) const
    {
        return {1., 1.};
    }
};

/// One turn per unit of time around (1/2, 1/2).
struct Rotation
{
    static constexpr double omega = 2. * std::numbers::pi;

    std::array<double, 2> flux(const point_t& x, double u) const
    {
        return {omega * (0.5 - x[1]) * u, omega * (x[0] - 0.5) * u};
    }

    std::array<double, 2> speed(const point_t& x, double) const
    {
        return {omega * std::abs(0.5 - x[1]), omega * std::abs(x[0] - 0.5)};
    }
};

struct Burgers
{
    std::array<double, 2> flux(const point_t&, double u) const
    {
        return {0.5 * u * u, 0.5 * u * u};
    }

    std::array<double, 2> speed(const point_t&, double u) const
    {
        return {std::abs(u), std::abs(u)};
    }
};

double slotted_disk_cone_hump(const point_t& x)
{
    constexpr double radius = 0.15;
    const auto distance     = [&](double cx, double cy)
    {
        return std::hypot(x[0] - cx, x[1] - cy) / radius;
    };
    if (distance(0.5, 0.75) <= 1.)
    {
        return std::abs(x[0] - 0.5) >= 0.025 || x[1] >= 0.85 ? 1. : 0.;
    }
    if (distance(0.5, 0.25) <= 1.)
    {
        return 1. - distance(0.5, 0.25);
    }
    if (distance(0.25, 0.5) <= 1.)
    {
        return 0.25 * (1. + std::cos(std::numbers::pi * distance(0.25, 0.5)));
    }
    return 0.;
}

int main(int argc, char* argv[])
{
    auto& app = samurai::initialize("Adaptive discontinuous Galerkin schemes in 2d", argc, argv);

    std::string test = "rotation";
    Options options;
    options.max_level = 8;
    options.filename  = "dg_2d";
    app.add_option("--test", test, "Test case")
        ->capture_default_str()
        ->check(CLI::IsMember({"sine", "rotation", "burgers"}))
        ->group("Simulation parameters");
    options.add_to(app);
    SAMURAI_PARSE(argc, argv);

    constexpr double infinity = std::numeric_limits<double>::infinity();
    constexpr double pi       = std::numbers::pi;

    if (test == "sine")
    {
        const auto exact = [](const point_t& x, double t)
        {
            return std::sin(2. * pi * (x[0] + x[1] - 2. * t));
        };
        const auto initial = [exact](const point_t& x)
        {
            return exact(x, 0.);
        };
        run_test(options, TestCase<2, Advection>{{}, initial, exact, infinity, false});
    }
    else if (test == "rotation")
    {
        const auto exact = [](const point_t& x, double t)
        {
            const double c = std::cos(Rotation::omega * t);
            const double s = std::sin(Rotation::omega * t);
            const double a = x[0] - 0.5;
            const double b = x[1] - 0.5;
            return slotted_disk_cone_hump({0.5 + c * a + s * b, 0.5 - s * a + c * b});
        };
        run_test(options, TestCase<2, Rotation>{{}, slotted_disk_cone_hump, exact, infinity, true});
    }
    else
    {
        // along xi = x + y, v(xi, t) solves dv/dt + d(v^2)/dxi = 0
        const auto exact = [](const point_t& x, double t)
        {
            return burgers_sine(x[0] + x[1], 2., t);
        };
        const auto initial = [exact](const point_t& x)
        {
            return exact(x, 0.);
        };
        run_test(options, TestCase<2, Burgers>{{}, initial, exact, 0.99 / (2. * pi), false});
    }

    samurai::finalize();
    return 0;
}
