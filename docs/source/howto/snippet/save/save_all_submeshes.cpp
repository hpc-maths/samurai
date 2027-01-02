// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <filesystem>
namespace fs = std::filesystem;

#include <samurai/box.hpp>
#include <samurai/field.hpp>
#include <samurai/io/hdf5.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/samurai.hpp>

int main(int argc, char* argv[])
{
    samurai::initialize(argc, argv);

    static constexpr std::size_t dim = 2;

    samurai::Box<double, dim> box({0.0, 0.0}, {1.0, 1.0});
    auto config = samurai::mesh_config<dim>();
    config.min_level(2).max_level(5);
    auto mesh = samurai::mra::make_mesh(box, config);

    auto u = samurai::make_scalar_field<double>("u", mesh);
    auto v = samurai::make_vector_field<double, 3>("v", mesh);

    samurai::save("output_path", "submesh", {true, true}, mesh, u, v);
    // or
    const fs::path cwd = fs::current_path();
    samurai::save(cwd, "submesh", {true, true}, mesh, u, v);

    // Without a directory
    samurai::save("submesh", {true, true}, mesh, u, v);

    // The options can also be a named object
    samurai::Hdf5Options<decltype(mesh)> options(true, true);
    samurai::save("submesh", options, mesh, u, v);

    samurai::finalize();
    return 0;
}
