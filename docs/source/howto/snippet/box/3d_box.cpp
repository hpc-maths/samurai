// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <samurai/box.hpp>
#include <samurai/samurai.hpp>

int main(int argc, char* argv[])
{
    samurai::initialize(argc, argv);

    static constexpr std::size_t dim = 3;

    samurai::Box<double, dim> box({0.0, 0.0, 0.0}, {1.0, 1.0, 1.0});

    samurai::finalize();
    return 0;
}
