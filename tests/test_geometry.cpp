// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <samurai/algorithm/graduation.hpp>
#include <samurai/geometry/geometry.hpp>
#include <samurai/geometry/surface.hpp>
#include <samurai/geometry/surface_io.hpp>
#include <samurai/io/from_geometry.hpp>

namespace samurai
{
    namespace
    {
        using point2 = Surface<2>::point_t;
        using point3 = Surface<3>::point_t;

        const std::filesystem::path surfaces_dir = SAMURAI_TEST_SURFACES_DIR;

        /// The box [low, high], its faces cut along a diagonal.
        Surface<3> make_cube(double low, double high, bool with_top = true)
        {
            std::vector<point3> v;
            for (std::size_t i = 0; i < 8; ++i)
            {
                v.push_back({i & 1 ? high : low, i & 2 ? high : low, i & 4 ? high : low});
            }
            std::vector<std::array<std::size_t, 3>> f{
                {0, 2, 3},
                {0, 3, 1},
                {0, 1, 5},
                {0, 5, 4},
                {0, 4, 6},
                {0, 6, 2},
                {7, 3, 2},
                {7, 2, 6},
                {7, 5, 1},
                {7, 1, 3}
            };
            if (with_top)
            {
                f.push_back({7, 6, 4});
                f.push_back({7, 4, 5});
            }
            return {v, f};
        }

        Surface<2> make_polygon(const std::vector<point2>& v)
        {
            std::vector<std::array<std::size_t, 2>> f;
            for (std::size_t i = 0; i < v.size(); ++i)
            {
                f.push_back({i, (i + 1) % v.size()});
            }
            return {v, f};
        }

        Surface<2> make_square(double low, double high)
        {
            return make_polygon({
                {low,  low },
                {high, low },
                {high, high},
                {low,  high}
            });
        }

        template <std::size_t dim>
        std::array<double, dim> plus(std::array<double, dim> p, const std::array<double, dim>& v)
        {
            for (std::size_t d = 0; d < dim; ++d)
            {
                p[d] += v[d];
            }
            return p;
        }

        /// A file removed at the end of the test.
        class TemporaryFile
        {
          public:

            TemporaryFile(const std::string& name, const std::string& content)
                : m_path(std::filesystem::temp_directory_path()
                         / ("samurai_test_geometry_" + std::to_string(std::random_device{}()) + "_" + name))
            {
                std::ofstream(m_path, std::ios::binary) << content;
            }

            ~TemporaryFile()
            {
                std::error_code ignored;
                std::filesystem::remove(m_path, ignored);
            }

            TemporaryFile(const TemporaryFile&)            = delete;
            TemporaryFile& operator=(const TemporaryFile&) = delete;

            const std::filesystem::path& path() const
            {
                return m_path;
            }

          private:

            std::filesystem::path m_path;
        };

        template <class Func>
        std::string error_of(Func&& f)
        {
            try
            {
                f();
            }
            catch (const std::exception& e)
            {
                return e.what();
            }
            return "";
        }
    }

    TEST(geometry, exact_signs)
    {
        using namespace detail::exact;
        // The rounded products are equal, the exact ones are not: (1 + e)^2 against 1 + 2 e.
        const double e = std::numeric_limits<double>::epsilon();
        EXPECT_EQ(sign_of_minor(1 + e, 0, 1 + e, 0, 1 + 2 * e, 0, 1, 0), 1);
        EXPECT_EQ(sign_of_minor(1 + 2 * e, 0, 1, 0, 1 + e, 0, 1 + e, 0), -1);
        EXPECT_EQ(sign_of_minor(0.1, 0, 0.3, 0, 0.3, 0, 0.1, 0), 0);

        // A point moved by one unit in the last place around the plane x + y + z = 1.
        const vec3 a{1, 0, 0}, b{0, 1, 0}, c{0, 0, 1};
        const vec3 on{0.25, 0.25, 0.5};
        EXPECT_EQ(sign_of_volume(a, b, c, on), 0);
        EXPECT_EQ(sign_of_volume(a, b, c, {std::nextafter(0.25, 1.), 0.25, 0.5}), 1);
        EXPECT_EQ(sign_of_volume(a, b, c, {std::nextafter(0.25, 0.), 0.25, 0.5}), -1);
    }

    // Every query goes through vertices, edges or faces: the answer is the one of points shifted towards the
    // positive directions.
    TEST(geometry, queries_aligned_with_the_surface)
    {
        const auto cube   = make_cube(0., 4.);
        const auto square = make_square(0., 4.);
        std::vector<Surface<3>::Hit> hits;
        std::vector<Surface<2>::Hit> hits_2d;
        auto in = [](double x)
        {
            return x >= 0. && x < 4.;
        };
        for (double x = -2; x <= 6; ++x)
        {
            for (double y = -2; y <= 6; ++y)
            {
                ASSERT_EQ(square.contains({x, y}), in(x) && in(y)) << x << " " << y;
                for (double dx = -5; dx <= 5; ++dx)
                {
                    for (double dy = -5; dy <= 5; ++dy)
                    {
                        square.hits({x, y}, {x + dx, y + dy}, hits_2d);
                        ASSERT_EQ(hits_2d.size() % 2 == 1, square.contains({x, y}) != square.contains({x + dx, y + dy}));
                        ASSERT_LE(hits_2d.size(), 2);
                    }
                }
                for (double z = -2; z <= 6; ++z)
                {
                    const point3 p{x, y, z};
                    ASSERT_EQ(cube.contains(p), in(x) && in(y) && in(z)) << x << " " << y << " " << z;
                    for (const point3& v : std::vector<point3>{
                             {1,  0,  0 },
                             {0,  4,  0 },
                             {0,  0,  5 },
                             {4,  4,  0 },
                             {4,  -4, 4 },
                             {-3, 3,  3 },
                             {5,  2,  -1}
                    })
                    {
                        const auto q = plus(p, v);
                        cube.hits(p, q, hits);
                        ASSERT_EQ(hits.size() % 2 == 1, cube.contains(p) != cube.contains(q));
                        ASSERT_LE(hits.size(), 2);
                    }
                }
            }
        }
    }

    TEST(geometry, volume_and_normals)
    {
        const auto cube = make_cube(1., 3.);
        EXPECT_DOUBLE_EQ(cube.volume(), 8.);
        EXPECT_DOUBLE_EQ(make_square(1., 3.).volume(), 4.);

        std::vector<Surface<3>::Hit> hits;
        cube.hits({0., 1.5, 1.7}, {4., 1.5, 1.7}, hits);
        ASSERT_EQ(hits.size(), 2);
        EXPECT_DOUBLE_EQ(hits[0].t, 0.25);
        EXPECT_FALSE(hits[0].outwards);
        EXPECT_EQ(cube.normal(hits[0].facet), (point3{-1., 0., 0.}));
        EXPECT_DOUBLE_EQ(hits[1].t, 0.75);
        EXPECT_TRUE(hits[1].outwards);
        EXPECT_EQ(cube.normal(hits[1].facet), (point3{1., 0., 0.}));
    }

    TEST(geometry, holes_are_filled)
    {
        const auto open = make_cube(0., 1., false);
        EXPECT_EQ(open.nb_open_edges(), 4);
        EXPECT_NEAR(open.volume(), 1., 1e-15);
        EXPECT_TRUE(open.contains({0.5, 0.4, 0.9}));
        EXPECT_FALSE(open.contains({0.5, 0.4, 1.1}));

        const Surface<2> arc(
            {
                point2{0., 0.},
                point2{1., 0.},
                point2{1., 1.}
        },
            {{0, 1}, {1, 2}});
        EXPECT_EQ(arc.nb_open_edges(), 2);
        EXPECT_NEAR(arc.volume(), 0.5, 1e-15);
        EXPECT_TRUE(arc.contains({0.7, 0.5}));
        EXPECT_FALSE(arc.contains({0.3, 0.5}));
    }

    TEST(geometry, invalid_surfaces)
    {
        const std::vector<point2> v{
            {0., 0.},
            {1., 0.},
            {1., 1.}
        };
        EXPECT_NE(error_of(
                      [&]
                      {
                          Surface<2>(v,
                                     {
                                         {0, 1},
                                         {2, 1},
                                         {2, 0}
                          });
                      })
                      .find("opposite orientations"),
                  std::string::npos);
        EXPECT_THROW(Surface<2>(v,
                                {
                                    {0, 3}
        }),
                     std::invalid_argument);
        EXPECT_THROW(Surface<2>(v,
                                {
                                    {0, 1}
        },
                                {1}),
                     std::invalid_argument);
        EXPECT_THROW(Surface<2>(
                         {
                             {0.,           0.},
                             {std::nan(""), 0.}
        },
                         {{0, 1}}),
                     std::invalid_argument);
        // Vertices at the same position are merged, and a facet without length is dropped.
        const Surface<2> merged(
            {
                v[0],
                v[1],
                v[1],
                v[2],
                v[2],
                v[0]
        },
            {{0, 1}, {1, 2}, {2, 3}, {4, 5}});
        EXPECT_EQ(merged.nb_facets(), 3);
        EXPECT_EQ(merged.nb_open_edges(), 0);
        EXPECT_FALSE(Surface<3>().contains({0., 0., 0.}));
    }

    // The solid angle of the facets seen from a point, summed by brute force, is an independent way to know
    // whether the point is inside.
    class surface_file : public testing::TestWithParam<std::tuple<std::string, std::size_t, std::size_t>>
    {
    };

    TEST_P(surface_file, agrees_with_the_solid_angle)
    {
        const auto& [name, nb_facets, nb_open_edges] = GetParam();
        const auto surface                           = read_surface<3>(surfaces_dir / name);
        EXPECT_EQ(surface.nb_facets(), nb_facets + nb_open_edges);
        EXPECT_EQ(surface.nb_open_edges(), nb_open_edges);
        EXPECT_GT(surface.volume(), 0.);

        const auto box = surface.box();
        std::mt19937 random(7);
        auto draw = [&]
        {
            point3 p;
            for (std::size_t d = 0; d < 3; ++d)
            {
                p[d] = std::uniform_real_distribution(box.min_corner()[d], box.max_corner()[d])(random);
            }
            return p;
        };

        // The facets of the file, read without the library.
        std::vector<point3> vertices;
        std::vector<std::array<std::size_t, 3>> facets;
        std::ifstream file(surfaces_dir / name);
        for (std::string line; std::getline(file, line);)
        {
            std::istringstream words(line);
            std::string word;
            words >> word;
            if (word == "v")
            {
                auto& x = vertices.emplace_back();
                words >> x[0] >> x[1] >> x[2];
            }
            else if (word == "f")
            {
                std::vector<std::size_t> f;
                while (words >> word)
                {
                    f.push_back(std::stoul(word) - 1);
                }
                for (std::size_t i = 2; i < f.size(); ++i)
                {
                    facets.push_back({f[0], f[i - 1], f[i]});
                }
            }
        }
        EXPECT_EQ(facets.size(), nb_facets);

        std::size_t nb_inside = 0;
        std::vector<Surface<3>::Hit> hits;
        for (std::size_t n = 0; n < 300; ++n)
        {
            const auto p = draw();
            double angle = 0.;
            for (const auto& f : facets)
            {
                std::array<point3, 3> r;
                std::array<double, 3> l;
                for (std::size_t k = 0; k < 3; ++k)
                {
                    r[k] = {vertices[f[k]][0] - p[0], vertices[f[k]][1] - p[1], vertices[f[k]][2] - p[2]};
                    l[k] = std::hypot(r[k][0], r[k][1], r[k][2]);
                }
                auto dot = [](const point3& u, const point3& v)
                {
                    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
                };
                const double det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1]) - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
                                 + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
                angle += 2. * std::atan2(det, l[0] * l[1] * l[2] + dot(r[0], r[1]) * l[2] + dot(r[1], r[2]) * l[0] + dot(r[2], r[0]) * l[1]);
            }
            const double winding = angle / (4. * std::numbers::pi);
            const bool inside    = surface.contains(p);
            nb_inside += inside;
            // Near a filled hole the angle takes any value: the points it cannot classify are left out.
            if (std::abs(winding - std::round(winding)) < 0.1)
            {
                ASSERT_EQ(inside, std::lround(winding) != 0) << p[0] << " " << p[1] << " " << p[2] << ": " << winding;
            }
            const auto q = draw();
            surface.hits(p, q, hits);
            int change = 0;
            for (const auto& hit : hits)
            {
                change += hit.outwards ? -1 : 1;
            }
            ASSERT_EQ(surface.winding_number(p) + change, surface.winding_number(q));
        }
        EXPECT_GT(nb_inside, 20);
        EXPECT_LT(nb_inside, 280);
    }

    INSTANTIATE_TEST_SUITE_P(geometry,
                             surface_file,
                             testing::Values(std::make_tuple("apple.obj", 928, 16), std::make_tuple("human.obj", 48918, 0)));

    TEST(geometry, read_obj)
    {
        const TemporaryFile file("tetrahedron.OBJ",
                                 "# a comment\r\nv 0 0 0\r\nv 1 0 0\nv 0 1 0\nv 0 0 1\nvn 0 0 1\n"
                                 "g wall solid\nf 1/1/1 3/2/1 2/3/1\nusemtl steel\nf 1//1 2//1 4//1\ng inlet\nf -4 -1 -2\nf 2 3 4\n");
        const auto surface = read_surface<3>(file.path());
        EXPECT_EQ(surface.nb_facets(), 4);
        EXPECT_EQ(surface.nb_open_edges(), 0);
        EXPECT_NEAR(surface.volume(), 1. / 6., 1e-15);

        const Geometry<3> geometry = surface;
        ASSERT_EQ(geometry.nb_labels(), 3);
        EXPECT_EQ(geometry.labels("wall"), (std::vector<std::size_t>{0, 1}));
        EXPECT_EQ(geometry.labels("steel"), (std::vector<std::size_t>{1, 2}));
        EXPECT_EQ(geometry.labels("inlet"), (std::vector<std::size_t>{2}));
        EXPECT_TRUE(geometry.labels("outlet").empty());
        const auto through_x0 = geometry.crossings({-1., 0.2, 0.3}, {0.1, 0.2, 0.3});
        ASSERT_EQ(through_x0.size(), 1);
        EXPECT_EQ(geometry.label_names(through_x0[0].label), (LabelNames{"inlet", "steel"}));

        const TemporaryFile contour("contour.obj", "v 0 0 5\nv 2 0 5\nv 2 1 5\ng side\nl 1 2 3 1\n");
        EXPECT_DOUBLE_EQ(read_surface<2>(contour.path()).volume(), 1.);
    }

    TEST(geometry, read_stl)
    {
        const std::array<std::array<int, 9>, 4> facets{
            {{0, 0, 0, 0, 1, 0, 1, 0, 0}, {0, 0, 0, 1, 0, 0, 0, 0, 1}, {0, 0, 0, 0, 0, 1, 0, 1, 0}, {1, 0, 0, 0, 1, 0, 0, 0, 1}}
        };
        std::string text = "solid my part \n";
        std::string binary("solid, but binary");
        binary.resize(80, ' ');
        auto append = [&](std::uint32_t n)
        {
            for (std::size_t i = 0; i < 4; ++i)
            {
                binary.push_back(static_cast<char>((n >> (8 * i)) & 0xff));
            }
        };
        append(4);
        for (const auto& f : facets)
        {
            text += "facet normal 0 0 0\nouter loop\n";
            append(0);
            append(0);
            append(0);
            for (std::size_t k = 0; k < 9; k += 3)
            {
                text += "vertex " + std::to_string(f[k]) + " " + std::to_string(f[k + 1]) + " " + std::to_string(f[k + 2]) + "\n";
                for (std::size_t d = 0; d < 3; ++d)
                {
                    append(std::bit_cast<std::uint32_t>(static_cast<float>(f[k + d])));
                }
            }
            text += "endloop\nendfacet\n";
            binary += std::string(2, '\0');
        }
        text += "endsolid my part\n";

        const TemporaryFile text_file("part.stl", text);
        const auto from_text = read_surface<3>(text_file.path());
        EXPECT_EQ(from_text.nb_open_edges(), 0);
        EXPECT_NEAR(from_text.volume(), 1. / 6., 1e-15);
        EXPECT_EQ(from_text.labels(), (std::vector<LabelNames>{{"my part"}}));

        const TemporaryFile binary_file("part.stl", binary);
        const auto from_binary = read_surface<3>(binary_file.path());
        EXPECT_EQ(from_binary.nb_facets(), 4);
        EXPECT_NEAR(from_binary.volume(), 1. / 6., 1e-15);

        const TemporaryFile truncated("part.stl", binary.substr(0, 200) + "x");
        EXPECT_THROW(read_surface<3>(truncated.path()), std::runtime_error);
    }

    TEST(geometry, unreadable_files)
    {
        const TemporaryFile bad_index("bad.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4\n");
        EXPECT_NE(error_of(
                      [&]
                      {
                          read_surface<3>(bad_index.path());
                      })
                      .find("bad.obj:4: the vertex '4' does not exist"),
                  std::string::npos);
        const std::string vertices = "v 0 0 0\nv 1 0 0\nv 0 1 0\n";
        for (const std::string word : {"1abc", "1.5", "abc", "1,", "99999999999999999999"})
        {
            const TemporaryFile malformed("malformed.obj", vertices + "f " + word + " 2 3\n");
            EXPECT_NE(error_of(
                          [&]
                          {
                              read_surface<3>(malformed.path());
                          })
                          .find("malformed.obj:4: '" + word + "' is not a vertex index"),
                      std::string::npos)
                << word;
        }
        const TemporaryFile empty("empty.obj", "v 0 0 0\n");
        EXPECT_THROW(read_surface<3>(empty.path()), std::runtime_error);
        EXPECT_THROW(read_surface<2>(bad_index.path()), std::runtime_error);
        const TemporaryFile unknown("mesh.ply", "ply\n");
        EXPECT_THROW(read_surface<3>(unknown.path()), std::runtime_error);
        EXPECT_THROW(read_surface<3>("does_not_exist.obj"), std::runtime_error);
    }

    TEST(geometry, combinations)
    {
        const Geometry<2> a = Geometry<2>(make_square(0., 2.)).named("a");
        const Geometry<2> b = Geometry<2>(make_square(2., 4.)).translated({0., -2.}).named("b");
        const Geometry<2> c = Geometry<2>(make_square(1., 3.)).translated({0., -1.}).named("c");

        // The squares a and b share the side x = 2: nothing separates them.
        const auto joined = a | b;
        const auto across = joined.crossings({-1., 1.}, {5., 1.});
        ASSERT_EQ(across.size(), 2);
        EXPECT_DOUBLE_EQ(across[0].t, 1. / 6.);
        EXPECT_TRUE(across[0].enters);
        EXPECT_DOUBLE_EQ(across[0].normal[0], -1.);
        EXPECT_EQ(joined.label_names(across[0].label), LabelNames{"a"});
        EXPECT_DOUBLE_EQ(across[1].t, 5. / 6.);
        EXPECT_DOUBLE_EQ(across[1].normal[0], 1.);
        EXPECT_EQ(joined.label_names(across[1].label), LabelNames{"b"});
        EXPECT_DOUBLE_EQ(joined.box().max_corner()[0], 4.);

        // The side that c cuts in a has the label of c, and its normal points into c.
        const auto cut  = a - c;
        const auto into = cut.crossings({-1., 0.5}, {5., 0.5});
        ASSERT_EQ(into.size(), 2);
        EXPECT_DOUBLE_EQ(into[1].t, 2. / 6.);
        EXPECT_FALSE(into[1].enters);
        EXPECT_DOUBLE_EQ(into[1].normal[0], 1.);
        EXPECT_EQ(cut.label_names(into[1].label), LabelNames{"c"});

        const auto common = a & c;
        const auto disc   = Geometry<2>(
            [](const auto& p)
            {
                return std::hypot(p[0] - 1., p[1] - 1.) - 0.7;
        },
            {{0.3, 0.3}, {1.7, 1.7}});
        const auto all = (joined - disc) | (common & disc);
        for (double x = -0.95; x < 5; x += 0.1)
        {
            for (double y = -0.95; y < 3; y += 0.1)
            {
                const bool in_a    = x > 0 && x < 2 && y > 0 && y < 2;
                const bool in_b    = x > 2 && x < 4 && y > 0 && y < 2;
                const bool in_c    = x > 1 && x < 3 && y > 0 && y < 2;
                const bool in_disc = std::hypot(x - 1., y - 1.) < 0.7;
                ASSERT_EQ(joined.contains({x, y}), in_a || in_b);
                ASSERT_EQ(cut.contains({x, y}), in_a && !in_c);
                ASSERT_EQ(common.contains({x, y}), in_a && in_c);
                ASSERT_EQ(all.contains({x, y}), ((in_a || in_b) && !in_disc) || (in_a && in_c && in_disc));
                for (const auto& [dx, dy] : std::vector<std::pair<double, double>>{
                         {0.1,  0.  },
                         {0.,   0.1 },
                         {0.1,  0.1 },
                         {-3.1, 1.3 },
                         {0.7,  -2.3}
                })
                {
                    const auto crossings = all.crossings({x, y}, {x + dx, y + dy});
                    ASSERT_EQ(crossings.size() % 2 == 1, all.contains({x, y}) != all.contains({x + dx, y + dy}));
                    bool inside = all.contains({x, y});
                    double last = 0.;
                    for (const auto& crossing : crossings)
                    {
                        ASSERT_EQ(crossing.enters, !inside);
                        ASSERT_GE(crossing.t, last);
                        ASSERT_LE(crossing.t, 1.);
                        const double along = crossing.normal[0] * dx + crossing.normal[1] * dy;
                        ASSERT_TRUE(crossing.enters ? along <= 0. : along >= 0.);
                        ASSERT_NEAR(std::hypot(crossing.normal[0], crossing.normal[1]), 1., 1e-12);
                        inside = crossing.enters;
                        last   = crossing.t;
                    }
                }
            }
        }
    }

    // The two ends of a link must see the same boundary, bit for bit.
    TEST(geometry, a_segment_and_its_reverse)
    {
        const Geometry<3> geometry = Geometry<3>(read_surface<3>(surfaces_dir / "apple.obj")).scaled(0.01).rotated(0.7, {1., 2., 3.});
        const auto box             = geometry.box();
        std::mt19937 random(3);
        std::size_t nb_crossings = 0;
        for (std::size_t n = 0; n < 2000; ++n)
        {
            Geometry<3>::point_t p;
            Geometry<3>::point_t q;
            for (std::size_t d = 0; d < 3; ++d)
            {
                p[d] = std::uniform_real_distribution(box.min_corner()[d], box.max_corner()[d])(random);
                q[d] = p[d] + std::uniform_real_distribution(-0.2, 0.2)(random);
            }
            const auto forwards  = geometry.crossings(p, q);
            const auto backwards = geometry.crossings(q, p);
            ASSERT_EQ(forwards.size(), backwards.size());
            nb_crossings += forwards.size();
            const bool swapped = q[0] < p[0];
            for (std::size_t i = 0; i < forwards.size(); ++i)
            {
                const auto& f = forwards[i];
                const auto& b = backwards[forwards.size() - 1 - i];
                ASSERT_EQ(swapped ? f.t : 1. - f.t, swapped ? 1. - b.t : b.t);
                ASSERT_EQ(f.normal, b.normal);
                ASSERT_EQ(f.label, b.label);
                ASSERT_NE(f.enters, b.enters);
            }
        }
        EXPECT_GT(nb_crossings, 100);
    }

    TEST(geometry, motion)
    {
        const auto bar      = make_polygon({
            {0., 0.},
            {3., 0.},
            {3., 1.},
            {0., 1.}
        });
        const auto geometry = Geometry<2>(bar).scaled(2.).rotated(std::numbers::pi / 2.).translated({10., 0.});
        // The bar now covers [8, 10] x [0, 6].
        EXPECT_TRUE(geometry.contains({8.5, 5.5}));
        EXPECT_FALSE(geometry.contains({10.5, 0.5}));
        EXPECT_FALSE(geometry.contains({8.5, -0.5}));
        const auto crossings = geometry.crossings({9., 5.}, {9., 7.});
        ASSERT_EQ(crossings.size(), 1);
        EXPECT_NEAR(crossings[0].t, 0.5, 1e-14);
        EXPECT_NEAR(crossings[0].normal[1], 1., 1e-14);
        EXPECT_NEAR(geometry.box().min_corner()[0], 8., 1e-14);
        EXPECT_NEAR(geometry.box().max_corner()[1], 6., 1e-14);

        // A quarter turn around z brings x on y.
        const auto cube = Geometry<3>(make_cube(1., 2.)).rotated(std::numbers::pi / 2., {0., 0., 5.});
        EXPECT_TRUE(cube.contains({-1.5, 1.5, 1.5}));
        EXPECT_FALSE(cube.contains({1.5, 1.5, 1.5}));
        EXPECT_THROW(cube.scaled(0.), std::invalid_argument);
        EXPECT_THROW(cube.rotated(1., {0., 0., 0.}), std::invalid_argument);
    }

    TEST(geometry, names_do_not_add_labels)
    {
        auto geometry = Geometry<2>(make_square(0., 1.));
        for (const std::string name : {"a", "b", "c", "d"})
        {
            geometry = geometry.named(name);
        }
        EXPECT_EQ(geometry.nb_labels(), 1);
        EXPECT_EQ(geometry.label_names(0), (LabelNames{"a", "b", "c", "d"}));
        EXPECT_THROW(geometry.label_names(1), std::out_of_range);
    }

    TEST(geometry, labels_by_condition)
    {
        const auto body = Geometry<2>(make_square(0., 1.))
                              .named("body")
                              .label("lid",
                                     [](const auto&, const auto& normal)
                                     {
                                         return normal[1] > 0.5;
                                     })
                              .label("left half",
                                     [](const auto& x, const auto&)
                                     {
                                         return x[0] < 0.5;
                                     });
        auto names_at = [&](double x)
        {
            const auto crossings = body.crossings({x, 2.}, {x, 0.5});
            EXPECT_EQ(crossings.size(), 1);
            return body.label_names(crossings.at(0).label);
        };
        EXPECT_EQ(names_at(0.3), (LabelNames{"body", "lid", "left half"}));
        EXPECT_EQ(names_at(0.7), (LabelNames{"body", "lid"}));
        EXPECT_EQ(body.label_names(body.crossings({0.3, -1.}, {0.3, 0.5}).at(0).label), (LabelNames{"body", "left half"}));
    }

    TEST(geometry, level_set)
    {
        const Geometry<3> ball(
            [](const auto& p)
            {
                return std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) - 1.;
        },
            {{-1., -1., -1.}, {1., 1., 1.}});
        EXPECT_TRUE(ball.contains({0.5, 0.5, 0.5}));
        EXPECT_FALSE(ball.contains({0., 1., 0.}));
        const auto crossings = ball.crossings({0.6, 0., 0.}, {0.6, 1.6, 0.});
        ASSERT_EQ(crossings.size(), 1);
        EXPECT_NEAR(crossings[0].t, 0.5, 1e-12);
        EXPECT_NEAR(crossings[0].normal[0], 0.6, 1e-8);
        EXPECT_NEAR(crossings[0].normal[1], 0.8, 1e-8);
        EXPECT_FALSE(crossings[0].enters);
    }

    TEST(geometry, level_set_scales)
    {
        // A small ball far from the origin, seen by segments much longer than it.
        for (const double radius : {1e-6, 1., 1e6})
        {
            for (const double ratio : {0., 1e3})
            {
                const double x0 = ratio * radius;
                auto phi        = [=](const auto& p)
                {
                    return std::hypot(p[0] - x0, p[1]) - radius;
                };
                const Box<double, 2> box{
                    {x0 - radius, -radius},
                    {x0 + radius, radius }
                };
                auto gradient = [=](const Box<double, 2>::point_t& p)
                {
                    return Box<double, 2>::point_t{7. * (p[0] - x0), 7. * p[1]};
                };
                for (const auto& [ball, tolerance] :
                     {std::pair(Geometry<2>(phi, box), 1e-4), std::pair(Geometry<2>(phi, box, gradient), 1e-7)})
                {
                    for (const double length : {1e-3, 1., 1e5})
                    {
                        const Geometry<2>::point_t p{x0 + radius * (0.6 - 0.8 * 1e-4), radius * (0.8 - 0.6 * 1e-4)};
                        const Geometry<2>::point_t q{x0 + radius * (0.6 + 0.6 * length), radius * (0.8 + 0.8 * length)};
                        const auto crossings = ball.crossings(p, q);
                        ASSERT_EQ(crossings.size(), 1);
                        EXPECT_NEAR(crossings[0].normal[0], 0.6, 2e-4 + tolerance) << radius << " " << ratio << " " << length;
                        EXPECT_NEAR(crossings[0].normal[1], 0.8, 2e-4 + tolerance) << radius << " " << ratio << " " << length;
                    }
                }
            }
        }

        // No normal is made up where there is none.
        const Geometry<2> flat(
            [](const auto& p)
            {
                return p[0] < 0. ? -1. : 0.;
        },
            {{-1., -1.}, {0., 1.}},
            [](const auto&)
            {
                return Geometry<2>::point_t{0., 0.};
            });
        EXPECT_NE(error_of(
                      [&]
                      {
                          flat.crossings({-0.5, 0.25}, {0.5, 0.25});
                      })
                      .find("0.25) could not be determined from the gradient"),
                  std::string::npos);
    }

    /// A prism on the unit square between the oblique planes z = low + x + y and z = high + x + y. Each face is
    /// cut along one diagonal or the other.
    void add_oblique_slab(double low, double high, bool other_diagonal, std::vector<point3>& v, std::vector<std::array<std::size_t, 3>>& f)
    {
        const std::size_t first = v.size();
        for (std::size_t i = 0; i < 8; ++i)
        {
            const double x = i & 1 ? 1. : 0.;
            const double y = i & 2 ? 1. : 0.;
            v.push_back({x, y, (i & 4 ? high : low) + x + y});
        }
        const std::vector<std::array<std::size_t, 4>> faces{
            {0, 2, 3, 1},
            {4, 5, 7, 6},
            {0, 1, 5, 4},
            {1, 3, 7, 5},
            {3, 2, 6, 7},
            {2, 0, 4, 6}
        };
        for (auto face : faces)
        {
            if (other_diagonal)
            {
                std::rotate(face.begin(), face.begin() + 1, face.end());
            }
            f.push_back({first + face[0], first + face[1], first + face[2]});
            f.push_back({first + face[0], first + face[2], first + face[3]});
        }
    }

    // The position of a crossing on the shared face depends on the triangles, in the last digits.
    TEST(geometry, bodies_that_share_an_oblique_face)
    {
        std::array<std::vector<point3>, 2> v;
        std::array<std::vector<std::array<std::size_t, 3>>, 2> f;
        add_oblique_slab(0., 1., false, v[0], f[0]);
        add_oblique_slab(1., 2., true, v[1], f[1]);
        const auto first   = Geometry<3>(Surface<3>(v[0], f[0])).named("first");
        const auto second  = Geometry<3>(Surface<3>(v[1], f[1])).named("second");
        const auto joined  = first | second;
        const auto removed = first - second;
        // The same two bodies in one surface, with their own diagonals inside each shared face.
        add_oblique_slab(1., 2., false, v[0], f[0]);
        const Geometry<3> together = Surface<3>(v[0], f[0]);

        std::mt19937 random(1);
        std::uniform_real_distribution<double> draw(0.05, 0.95);
        for (std::size_t n = 0; n < 20000; ++n)
        {
            Geometry<3>::point_t p{draw(random), draw(random), 0.5};
            Geometry<3>::point_t q{draw(random), draw(random), 1.5};
            p[2] += p[0] + p[1];
            q[2] += q[0] + q[1];
            ASSERT_TRUE(joined.crossings(p, q).empty());
            ASSERT_TRUE(together.crossings(p, q).empty());
            const auto crossings = removed.crossings(p, q);
            ASSERT_EQ(crossings.size(), 1);
            ASSERT_EQ(removed.label_names(crossings[0].label), LabelNames{"first"});
            ASSERT_NEAR(crossings[0].normal[2], 1. / std::sqrt(3.), 1e-12);
        }
    }

    // Two triangles of the plane z = x + y, met by a long segment almost parallel to it.
    TEST(geometry, position_on_a_grazing_segment)
    {
        const point3 p{7076.467017454221, 14020.295311343729, 21096.76232879795};
        const point3 q{-7071.467017454221, -14019.895311343727, -21091.36232879795};
        const std::array<point3, 3> a{
            {{0., 0., 0.}, {40., 0., 40.}, {0., 30., 30.}}
        };
        const std::array<point3, 3> b{
            {{-20., 10., -10.}, {30., -20., 10.}, {20., 40., 60.}}
        };
        ASSERT_NE(detail::exact::sign_of_volume(a[0], a[1], a[2], p), detail::exact::sign_of_volume(a[0], a[1], a[2], q));
        const double t = detail::exact::position_on_segment(a, p, q);
        EXPECT_GT(t, 0.1);
        EXPECT_LT(t, 0.9);
        EXPECT_NEAR(detail::exact::position_on_segment(b, p, q), t, 4e-12);

        const std::array<point2, 2> c{
            {{0., 0.}, {1., 3.}}
        };
        const std::array<point2, 2> d{
            {{-7., -21.}, {5., 15.}}
        };
        const point2 u{1000., 3000. + 1e-12 * 4096.};
        const point2 v{-3000., -9000. - 1e-12 * 8192.};
        EXPECT_NEAR(detail::exact::position_on_segment(c, u, v), detail::exact::position_on_segment(d, u, v), 4e-12);
    }

    // The second body is moved, so the shared face is not at the same place to the last digit.
    TEST(geometry, moved_bodies_that_share_a_face)
    {
        std::array<std::vector<point3>, 2> v;
        std::array<std::vector<std::array<std::size_t, 3>>, 2> f;
        add_oblique_slab(0., 1., false, v[0], f[0]);
        add_oblique_slab(1., 2., true, v[1], f[1]);
        for (auto& x : v[0])
        {
            x = plus(x, {0.1, 1000.3, 0.7});
        }
        const auto joined = Geometry<3>(Surface<3>(v[0], f[0])) | Geometry<3>(Surface<3>(v[1], f[1])).translated({0.1, 1000.3, 0.7});

        std::mt19937 random(5);
        std::uniform_real_distribution<double> draw(0.05, 0.95);
        // From segments across the face to segments almost parallel to it.
        for (const double height : {0.5, 1e-3, 1e-6, 1e-9, 1e-11})
        {
            for (std::size_t n = 0; n < 5000; ++n)
            {
                Geometry<3>::point_t p{draw(random), draw(random), 0.};
                Geometry<3>::point_t q{draw(random), draw(random), 0.};
                p = {p[0] + 0.1, p[1] + 1000.3, p[0] + p[1] + 1.7 - height};
                q = {q[0] + 0.1, q[1] + 1000.3, q[0] + q[1] + 1.7 + height};
                ASSERT_TRUE(joined.crossings(p, q).empty()) << height;
            }
        }
    }

    // Only the gaps of the size of the roundings are ignored.
    TEST(geometry, thin_gaps)
    {
        const auto left = Geometry<2>(make_square(0., 1.)).named("left");
        auto count      = [&](double gap, double length)
        {
            const auto right = Geometry<2>(make_polygon({
                                               {1. + gap, 0.},
                                               {2.,       0.},
                                               {2.,       1.},
                                               {1. + gap, 1.}
            }))
                                   .named("right");
            const auto both      = left | right;
            const auto crossings = both.crossings({1. - length, 0.5}, {1. + length, 0.5});
            if (crossings.size() == 2)
            {
                EXPECT_EQ(both.label_names(crossings[0].label), LabelNames{"left"});
                EXPECT_EQ(crossings[0].normal[0], 1.);
                EXPECT_EQ(both.label_names(crossings[1].label), LabelNames{"right"});
                EXPECT_EQ(crossings[1].normal[0], -1.);
            }
            return crossings.size();
        };
        for (const double length : {0.5, 1e-3, 1e-6})
        {
            EXPECT_EQ(count(0., length), 0);
            EXPECT_EQ(count(4e-15, length), 0);
            EXPECT_EQ(count(1e-11, length), 2);
            EXPECT_EQ(count(1e-9, length), 2);
        }
        EXPECT_EQ(count(4e-14, 1e-3), 2);

        // Where the two boundaries count as one, the crossing of the difference has the name of the body it leaves.
        const auto removed   = left - Geometry<2>(make_square(0., 1.)).translated({1. + 4e-15, 0.}).named("right");
        const auto crossings = removed.crossings({0.5, 0.5}, {1.5, 0.5});
        ASSERT_EQ(crossings.size(), 1);
        EXPECT_EQ(removed.label_names(crossings[0].label), LabelNames{"left"});
        EXPECT_EQ(crossings[0].normal[0], 1.);
    }

    TEST(geometry, range_of_the_coordinates)
    {
        const double low  = Surface<3>::min_coordinate;
        const double high = Surface<3>::max_coordinate;
        for (const double size : {10. * low, 1e-60, 1., 1e60, high})
        {
            const auto square = make_square(0., size);
            EXPECT_TRUE(square.contains({0.5 * size, 0.25 * size}));
            EXPECT_FALSE(square.contains({0.5 * size, -0.25 * size}));
            const Surface<3> corner(
                {
                    point3{0.,   0.,   0.  },
                    point3{size, 0.,   0.  },
                    point3{0.,   size, 0.  },
                    point3{0.,   0.,   size}
            },
                {{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3}});
            EXPECT_TRUE(corner.contains({0.2 * size, 0.2 * size, 0.2 * size}));
            EXPECT_FALSE(corner.contains({0.4 * size, 0.4 * size, 0.4 * size}));
            std::vector<Surface<3>::Hit> hits;
            corner.hits({0.2 * size, 0.2 * size, 0.2 * size}, {0.2 * size, 0.2 * size, size}, hits);
            ASSERT_EQ(hits.size(), 1);
            EXPECT_NEAR(hits[0].t, 0.5, 1e-12);
        }
        EXPECT_NE(error_of(
                      []
                      {
                          make_square(0., 1e-200);
                      })
                      .find("the coordinate 1e-200"),
                  std::string::npos);
        const auto cube = make_cube(0., 1.);
        EXPECT_TRUE(cube.contains({1e-200, 0.5, 0.5})); // as 0
        EXPECT_THROW(cube.contains({std::nan(""), 0.5, 0.5}), std::invalid_argument);
        EXPECT_THROW(cube.contains({0.5, 1e200, 0.5}), std::invalid_argument);
    }

    TEST(geometry, motions_that_are_not_finite)
    {
        const double inf       = std::numeric_limits<double>::infinity();
        const Geometry<2> flat = make_square(0., 1.);
        const Geometry<3> cube = make_cube(0., 1.);
        for (const double x : {inf, -inf, std::nan("")})
        {
            EXPECT_THROW(flat.rotated(x), std::invalid_argument);
            EXPECT_THROW(cube.rotated(x, {0., 0., 1.}), std::invalid_argument);
            EXPECT_THROW(cube.rotated(1., {0., x, 1.}), std::invalid_argument);
            EXPECT_THROW(flat.translated({x, 0.}), std::invalid_argument);
            EXPECT_THROW(cube.translated({0., 0., x}), std::invalid_argument);
            EXPECT_THROW(flat.scaled(x), std::invalid_argument);
        }
        EXPECT_THROW(flat.scaled(1e300).scaled(1e300), std::invalid_argument);
        EXPECT_NE(error_of(
                      [&]
                      {
                          flat.translated({0.5, inf});
                      })
                      .find("(0.5, inf)"),
                  std::string::npos);
        EXPECT_THROW(Geometry<2>(
                         [](const auto& p)
                         {
                             return p[0];
        },
                         {{-inf, 0.}, {0., 1.}}),
                     std::invalid_argument);
    }

    TEST(geometry, boxes_that_are_not_finite)
    {
        auto phi = [](const auto& p)
        {
            return p[0];
        };
        const std::array<double, 4> valid{-1., 0., 1., 1.};
        auto build = [&](const std::array<double, 4>& x)
        {
            return Geometry<2>(phi,
                               {
                                   {x[0], x[1]},
                                   {x[2], x[3]}
            });
        };
        EXPECT_NO_THROW(build(valid));
        for (const double bad : {std::nan(""), std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()})
        {
            for (std::size_t i = 0; i < 4; ++i)
            {
                auto x = valid;
                x[i]   = bad;
                EXPECT_THROW(build(x), std::invalid_argument) << bad << " at " << i;
            }
            EXPECT_THROW(build({bad, bad, bad, bad}), std::invalid_argument) << bad;
        }
    }

    TEST(geometry, slivers_have_a_normal)
    {
        // The rounded cross product of the two edges is zero, the exact one is not.
        const double e = std::numeric_limits<double>::epsilon();
        const Surface<3> sliver(
            {
                {0.,     0.,          0.},
                {1. + e, 1. + 2. * e, 0.},
                {1.,     1. + e,      0.}
        },
            {{0, 1, 2}});
        EXPECT_NEAR(std::abs(sliver.normal(0)[2]), 1., 1e-12);

        const Surface<3> aligned(
            {
                {0., 0., 0.},
                {1., 1., 1.},
                {2., 2., 2.}
        },
            {{0, 1, 2}});
        EXPECT_EQ(aligned.normal(0), (point3{0., 0., 0.}));

        for (const double size : {1e-90, 1., 1e100})
        {
            const auto normal = make_cube(0., size).normal(0);
            EXPECT_DOUBLE_EQ(std::hypot(normal[0], normal[1], normal[2]), 1.);
        }
    }

    // The cells kept inside and on the surface enclose its volume.
    template <std::size_t dim>
    void check_cells_of(const Surface<dim>& surface, std::size_t max_level)
    {
        const auto outside_and_on = from_geometry(surface, {.max_level = max_level, .keep_outside = true});
        const auto inside_and_on  = from_geometry(surface, {.max_level = max_level, .keep_inside = true});
        const auto on             = from_geometry(surface, {.max_level = max_level});
        auto volume               = [](const auto& cells)
        {
            double sum = 0.;
            for_each_cell(cells,
                          [&](const auto& cell)
                          {
                              sum += std::pow(cell.length, dim);
                          });
            return sum;
        };
        EXPECT_GT(on.nb_cells(), 0);
        EXPECT_EQ(on.nb_cells(), on[max_level].nb_cells());
        EXPECT_GE(volume(inside_and_on), surface.volume());
        EXPECT_LE(volume(inside_and_on) - volume(on), surface.volume());
        EXPECT_LT(volume(on), surface.volume());

        auto everything = from_geometry(surface, {.max_level = max_level, .keep_outside = true, .keep_inside = true});
        EXPECT_NEAR(volume(everything), volume(inside_and_on) + volume(outside_and_on) - volume(on), 1e-10 * volume(everything));
        const auto before = volume(everything);
        make_graduation(everything);
        EXPECT_NEAR(volume(everything), before, 1e-10 * before);
    }

    TEST(geometry, cells_around_a_surface)
    {
        std::vector<point2> circle;
        for (std::size_t i = 0; i < 100; ++i)
        {
            const double angle = 2. * std::numbers::pi * static_cast<double>(i) / 100.;
            circle.push_back({-7. + std::cos(angle), -5. + std::sin(angle)}); // negative coordinates, see #616
        }
        check_cells_of(make_polygon(circle), 7);
        check_cells_of(read_surface<3>(surfaces_dir / "apple.obj"), 6);
        EXPECT_NE(error_of(
                      [&]
                      {
                          from_geometry(make_polygon(circle), {.start_level = 5, .max_level = 4});
                      })
                      .find("start_level is 5 and max_level is 4"),
                  std::string::npos);
        // The cells of a tiny surface would have a length of zero.
        EXPECT_THROW(from_geometry(make_square(0., 1e-307), {.max_level = 10}), std::invalid_argument);
        EXPECT_GT(from_geometry(make_square(0., 1e-90), {.max_level = 5}).nb_cells(), 0);
        EXPECT_GT(from_geometry(make_square(-1e100, 1e100), {.max_level = 5}).nb_cells(), 0);
        EXPECT_THROW(make_square(-1e101, 1e101), std::invalid_argument);
    }
}
