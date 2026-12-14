#include <algorithm>
#include <cmath>
#include <iostream>

#include <samurai/field.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/samurai.hpp>

// Print the number of cells of each level of the mesh
template <class Mesh>
void print_cells_per_level(const Mesh& mesh)
{
    using mesh_id_t = typename Mesh::mesh_id_t;
    for (auto l = mesh.min_level(); l <= mesh.max_level(); ++l)
    {
        const auto n = mesh.nb_cells(l, mesh_id_t::cells);
        std::cout << "  level " << l << ": " << n << " cells\n";
    }
    const auto n = mesh.nb_cells(mesh_id_t::cells);
    std::cout << "  total: " << n << " cells" << std::endl;
}

int main(int argc, char** argv)
{
    samurai::initialize("Multiresolution adaptation to an initial condition",
                        argc,
                        argv);
    SAMURAI_PARSE(argc, argv);

    static constexpr std::size_t dim = 2;

    // Create a mesh uniform at the min level
    samurai::Box<double, dim> box({0.0, 0.0}, {1.0, 1.0});
    auto config = samurai::mesh_config<dim>();
    config.min_level(3).max_level(10).start_level(3);
    auto mesh       = samurai::mra::make_mesh(box, config);
    using mesh_id_t = typename decltype(mesh)::mesh_id_t;

    auto u = samurai::make_scalar_field<double>("u", mesh);

    // Set the initial condition on one cell
    std::size_t largest_mesh = 0;
    auto initial_condition   = [&](const auto& cell)
    {
        largest_mesh = std::max(largest_mesh, mesh.nb_cells(mesh_id_t::cells));
        const auto x = cell.center();
        const double dx = x[0] - 0.5;
        const double dy = x[1] - 0.5;
        u[cell]         = std::exp(-200. * (dx * dx + dy * dy));
    };

    // Adapt the mesh to the initial condition
    auto MRadaptation = samurai::make_MRAdapt(u);
    auto mra_config   = samurai::mra_config().epsilon(1e-5);
    MRadaptation.adapt_to_initial_condition(mra_config, initial_condition);

    std::cout << "After adaptation:\n";
    print_cells_per_level(mesh);
    std::cout << "Largest mesh during the adaptation: " << largest_mesh
              << " cells" << std::endl;

    samurai::finalize();
    return 0;
}
