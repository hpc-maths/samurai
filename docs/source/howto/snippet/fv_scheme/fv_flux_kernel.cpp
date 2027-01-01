// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <algorithm>
#include <array>
#include <cmath>

#include <samurai/mr/mesh.hpp>
#include <samurai/samurai.hpp>
#include <samurai/schemes/fv.hpp>

using samurai::SchemeType;

static constexpr std::size_t dim = 2;

// Speed of the transport of u in each direction
static constexpr std::array<double, dim> speed{1., 0.5};

// Rusanov flux of the flux speed[d] * u^2 / 2 between two cells, in the
// direction d
SAMURAI_ALWAYS_INLINE double rusanov(std::size_t d, double left, double right)
{
    return 0.5 * speed[d] * 0.5 * (left * left + right * right)
         - 0.5 * speed[d] * std::max(std::abs(left), std::abs(right))
               * (right - left);
}

// A flux kernel whose formula is specialised for each direction d: the
// scheme calls it with the direction known at compile time
struct Rusanov
{
    template <std::size_t d>
    void operator()(samurai::flux_direction<d>,
                    const std::array<const double*, 2>& u,
                    double /* h */,
                    double* flux) const
    {
        flux[0] = rusanov(d, u[0][0], u[1][0]);
    }
};

int main(int argc, char** argv)
{
    samurai::initialize("Flux kernel specialised per direction", argc, argv);
    SAMURAI_PARSE(argc, argv);

    samurai::Box<double, dim> box({0., 0.}, {1., 1.});
    auto config = samurai::mesh_config<dim>();
    config.min_level(5).max_level(5);
    auto mesh = samurai::mra::make_mesh(box, config);

    auto u = samurai::make_scalar_field<double>(
        "u",
        mesh,
        [](const auto& x)
        {
            double r2 = std::pow(x[0] - 0.5, 2) + std::pow(x[1] - 0.5, 2);
            return std::exp(-50 * r2);
        });
    samurai::make_bc<samurai::Dirichlet<1>>(u, 0.);

    using field_t = decltype(u);
    using cfg = samurai::FluxConfig<SchemeType::NonLinear, 2, field_t, field_t>;

    // The scheme with a kernel: the loop over the faces of the direction d
    // calls Rusanov with flux_direction<d>, without an indirection
    auto typed = samurai::make_flux_based_scheme<cfg>(Rusanov{});

    // The same flux as a std::function of a FluxDefinition, for comparison
    samurai::FluxDefinition<cfg> definition;
    samurai::static_for<0, dim>::apply(
        [&](auto _d)
        {
            static constexpr std::size_t d = _d();
            definition[d].cons_flux_function =
                [](samurai::FluxValue<cfg>& flux,
                   const samurai::StencilData<cfg>&,
                   const samurai::StencilValues<cfg>& values)
            {
                flux = rusanov(d, values[0], values[1]);
            };
        });
    auto legacy = samurai::make_flux_based_scheme(definition);

    auto v            = typed(u);
    auto w            = legacy(u);
    double difference = 0;
    samurai::for_each_cell(
        mesh,
        [&](const auto& cell)
        {
            difference = std::max(difference, std::abs(v[cell] - w[cell]));
        });
    fmt::print("same result as the std::function flux, up to round-off: {}\n",
               difference < 1e-10);

    samurai::finalize();
    return 0;
}
