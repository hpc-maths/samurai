// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// Adaptive discontinuous Galerkin schemes in one dimension, on the periodic interval [0, 1]:
//   --test sine      advection of sin(2 pi x): order of accuracy
//   --test pulse     advection of a Gaussian and a square pulse
//   --test burgers   Burgers equation from 1/4 + 1/2 sin(2 pi x): a shock forms at t = 1 / pi

#include "run.hpp"

struct Advection
{
    std::array<double, 1> flux(const std::array<double, 1>&, double u) const
    {
        return {u};
    }

    std::array<double, 1> speed(const std::array<double, 1>&, double) const
    {
        return {1.};
    }
};

struct Burgers
{
    std::array<double, 1> flux(const std::array<double, 1>&, double u) const
    {
        return {0.5 * u * u};
    }

    std::array<double, 1> speed(const std::array<double, 1>&, double u) const
    {
        return {std::abs(u)};
    }
};

int main(int argc, char* argv[])
{
    auto& app = samurai::initialize("Adaptive discontinuous Galerkin schemes in 1d", argc, argv);

    std::string test = "pulse";
    Options options;
    options.filename = "dg_1d";
    app.add_option("--test", test, "Test case")
        ->capture_default_str()
        ->check(CLI::IsMember({"sine", "pulse", "burgers"}))
        ->group("Simulation parameters");
    options.add_to(app);
    SAMURAI_PARSE(argc, argv);

    using point_t                = std::array<double, 1>;
    constexpr double infinity    = std::numeric_limits<double>::infinity();
    constexpr double pi          = std::numbers::pi;
    const auto advected_periodic = [](auto f)
    {
        return [f](const point_t& x, double t)
        {
            return f({x[0] - t - std::floor(x[0] - t)});
        };
    };

    if (test == "sine")
    {
        const auto initial = [](const point_t& x)
        {
            return std::sin(2. * pi * x[0]);
        };
        run_test(options, TestCase<1, Advection>{{}, initial, advected_periodic(initial), infinity, false});
    }
    else if (test == "pulse")
    {
        const auto initial = [](const point_t& x)
        {
            const double square = x[0] > 0.6 && x[0] < 0.8 ? 1. : 0.;
            return std::exp(-300. * (x[0] - 0.3) * (x[0] - 0.3)) + square;
        };
        run_test(options, TestCase<1, Advection>{{}, initial, advected_periodic(initial), infinity, true});
    }
    else
    {
        const auto exact = [](const point_t& x, double t)
        {
            return burgers_sine(x[0], 1., t);
        };
        const auto initial = [exact](const point_t& x)
        {
            return exact(x, 0.);
        };
        run_test(options, TestCase<1, Burgers>{{}, initial, exact, 0.99 / pi, false});
    }

    samurai::finalize();
    return 0;
}
