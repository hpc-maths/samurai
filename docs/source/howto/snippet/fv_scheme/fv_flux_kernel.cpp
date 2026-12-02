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

// Rusanov flux of the flux speed[D] * u^2 / 2, in the direction D known at
// compile time
template <std::size_t D>
struct BoundRusanov
{
    // The first argument, the direction, is ignored: it is D
    void operator()(std::size_t,
                    const std::array<const double*, 2>& u,
                    double /* h */,
                    double* flux) const
    {
        const double left  = u[0][0];
        const double right = u[1][0];
        flux[0] = 0.5 * speed[D] * 0.5 * (left * left + right * right)
                - 0.5 * speed[D] * std::max(std::abs(left), std::abs(right))
                      * (right - left);
    }
};

// The same flux for any direction: it reads the direction at each face
struct Rusanov
{
    void operator()(std::size_t d,
                    const std::array<const double*, 2>& u,
                    double h,
                    double* flux) const
    {
        const double left  = u[0][0];
        const double right = u[1][0];
        flux[0] = 0.5 * speed[d] * 0.5 * (left * left + right * right)
                - 0.5 * speed[d] * std::max(std::abs(left), std::abs(right))
                      * (right - left);
        (void)h;
    }

    // Called once per direction and per mesh, before the loop over the faces.
    // It must return void and call loop(bound) with a kernel specialised for d.
    // static_for turns the direction known at run time into a template
    // parameter.
    template <class Loop>
    void bind_direction(std::size_t d, Loop&& loop) const
    {
        samurai::static_for<0, dim>::apply(
            [&](auto _d)
            {
                static constexpr std::size_t D = _d();
                if (d == D)
                {
                    loop(BoundRusanov<D>{});
                }
            });
    }
};

int main(int argc, char** argv)
{
    samurai::initialize("Flux kernel with a bound direction", argc, argv);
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

    // The scheme with a kernel: the loop over the faces calls BoundRusanov<d>
    // directly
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
                const double left  = values[0];
                const double right = values[1];
                flux = 0.5 * speed[d] * 0.5 * (left * left + right * right)
                     - 0.5 * speed[d] * std::max(std::abs(left), std::abs(right))
                           * (right - left);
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
