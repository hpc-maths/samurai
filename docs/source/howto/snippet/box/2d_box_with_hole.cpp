// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <samurai/domain_builder.hpp>
#include <samurai/samurai.hpp>

int main(int argc, char* argv[])
{
    samurai::initialize(argc, argv);

    static constexpr std::size_t dim = 2;

    samurai::DomainBuilder<dim> domain({-1.0, -1.0}, {1.0, 1.0});
    domain.remove({0.0, 0.0}, {0.4, 0.4});

    samurai::finalize();
    return 0;
}
