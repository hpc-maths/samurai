// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <samurai/samurai.hpp>

int main(int argc, char* argv[])
{
    samurai::initialize("MySamuraiProject", argc, argv);
    samurai::finalize();
    return 0;
}
