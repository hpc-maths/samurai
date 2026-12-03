// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <type_traits>
#include <utility>

#include "../field/concepts.hpp"

// The cells an entry table gives to a kernel, and the values a kernel reads
// and writes through them:
//     u[c] = v[a] - v[b];
// where a, b and c are CellRef. For a scalar field, u[c] is a reference to the
// value of the cell. For a vector field, it is a CellProxy to its n_comp
// values, usable only as a temporary: read, it gives a CellValue; assigned, it
// writes component by component. A copy of the values is a CellValue:
//     CellValue<double, n_comp> w = v[a];
namespace samurai
{
    // A cell of an entry table: u[cell] reads or writes its value in any
    // field of the mesh the table was recorded on.
    struct CellRef
    {
        std::size_t index;
    };

    template <class T, std::size_t N>
    struct CellValue;

    template <class T, std::size_t N>
    class CellProxy;

    namespace detail
    {
        template <class X>
        struct cell_traits
        {
            static constexpr bool is_value = false;
            static constexpr bool is_proxy = false;
        };

        template <class T, std::size_t N>
        struct cell_traits<CellValue<T, N>>
        {
            static constexpr bool is_value    = true;
            static constexpr bool is_proxy    = false;
            static constexpr std::size_t size = N;
        };

        template <class T, std::size_t N>
        struct cell_traits<CellProxy<T, N>>
        {
            static constexpr bool is_value    = false;
            static constexpr bool is_proxy    = true;
            static constexpr std::size_t size = N;
        };

        // A CellValue or a CellProxy. The operators take their operands by
        // value: a temporary proxy, u[c], is passed without a copy, while a
        // named proxy, even through std::move, needs the copy constructor of
        // CellProxy, which is deleted. So `auto v = u[c]` cannot alias a cell
        // of a vector field where it copies the value of a scalar field.
        template <class X>
        concept cell = cell_traits<std::remove_cvref_t<X>>::is_value || cell_traits<std::remove_cvref_t<X>>::is_proxy;

        template <class X>
        concept number = std::is_arithmetic_v<std::remove_cvref_t<X>>;

        // A cell, or a number, which stands for the same number in each component.
        template <class X, std::size_t N>
        concept operand_of_size = number<X> || (cell<X> && cell_traits<std::remove_cvref_t<X>>::size == N);

        struct CellAccess
        {
            // The component c of a cell, a reference into it; a number as it is.
            template <class X>
            static decltype(auto) component(X& x, std::size_t c)
            {
                if constexpr (number<X>)
                {
                    return x;
                }
                else if constexpr (cell_traits<std::remove_const_t<X>>::is_proxy)
                {
                    return x.at(c);
                }
                else
                {
                    return x[c];
                }
            }
        };

        // op applied component by component; each component has the type the
        // same expression has on numbers, integral promotion included.
        template <std::size_t N, class A, class B, class Op>
        auto componentwise(const A& a, const B& b, Op op)
        {
            using R = std::remove_cvref_t<decltype(op(CellAccess::component(a, 0), CellAccess::component(b, 0)))>;
            CellValue<R, N> result;
            for (std::size_t c = 0; c < N; ++c)
            {
                result[c] = op(CellAccess::component(a, c), CellAccess::component(b, c));
            }
            return result;
        }

        template <std::size_t N, class Dest, class Src, class Op>
        void assign_componentwise(Dest& dest, const Src& src, Op op)
        {
            for (std::size_t c = 0; c < N; ++c)
            {
                auto& d = CellAccess::component(dest, c);
                d       = static_cast<std::remove_reference_t<decltype(d)>>(op(d, CellAccess::component(src, c)));
            }
        }

        struct assign_op
        {
            template <class D, class S>
            auto operator()(const D&, const S& s) const
            {
                return s;
            }
        };
    }

    // The values of one cell of a vector field, as a copy: N numbers.
    template <class T, std::size_t N>
    struct CellValue
    {
        static constexpr std::size_t size = N;
        using value_type                  = T;

        std::array<T, N> values;

        CellValue() = default;

        CellValue(const std::array<T, N>& v) // NOLINT(google-explicit-constructor)
            : values(v)
        {
        }

        // From any cell of the same size, a proxy or a value of another type;
        // a CellValue of this type is copied by the copy constructor.
        template <detail::cell Other>
            requires(detail::cell_traits<Other>::size == N && !std::is_same_v<Other, CellValue>)
        CellValue(Other other) // NOLINT(google-explicit-constructor)
        {
            detail::assign_componentwise<N>(*this, other, detail::assign_op{});
        }

        T& operator[](std::size_t c)
        {
            return values[c];
        }

        const T& operator[](std::size_t c) const
        {
            return values[c];
        }

        // Assigned or combined with a cell or a number, component by component;
        // a number goes to each component.
        template <detail::operand_of_size<N> S>
            requires(!std::is_same_v<S, CellValue>)
        CellValue& operator=(S s)
        {
            detail::assign_componentwise<N>(*this, s, detail::assign_op{});
            return *this;
        }

        // clang-format off
        template <detail::operand_of_size<N> S> CellValue& operator+=(S s) { detail::assign_componentwise<N>(*this, s, std::plus<>{}); return *this; }
        template <detail::operand_of_size<N> S> CellValue& operator-=(S s) { detail::assign_componentwise<N>(*this, s, std::minus<>{}); return *this; }
        template <detail::operand_of_size<N> S> CellValue& operator*=(S s) { detail::assign_componentwise<N>(*this, s, std::multiplies<>{}); return *this; }
        template <detail::operand_of_size<N> S> CellValue& operator/=(S s) { detail::assign_componentwise<N>(*this, s, std::divides<>{}); return *this; }

        // clang-format on
    };

    // One cell of a vector field, in place: its N values, next to each other
    // in the storage. Only usable as a temporary, `u[c]`: every member is
    // &&-qualified and every operation takes it by value.
    template <class T, std::size_t N>
    class CellProxy
    {
      public:

        static constexpr std::size_t size = N;
        using value_type                  = std::remove_const_t<T>;

        explicit CellProxy(T* values)
            : m_values(values)
        {
        }

        // Deleted, and no move constructor: a proxy is created by u[c] and
        // passed on as a temporary only, without a copy.
        CellProxy(const CellProxy&) = delete;

        T& operator[](std::size_t c) const&&
        {
            return m_values[c];
        }

        // u[c] = v[a]: copies the values of the other cell.
        CellProxy&& operator=(CellProxy other) && noexcept
        {
            detail::assign_componentwise<N>(*this, other, detail::assign_op{});
            return std::move(*this);
        }

        // Assigned or combined with a cell or a number, component by component.
        // clang-format off
        template <detail::operand_of_size<N> S> CellProxy&& operator=(S s) && { detail::assign_componentwise<N>(*this, s, detail::assign_op{}); return std::move(*this); }
        template <detail::operand_of_size<N> S> CellProxy&& operator+=(S s) && { detail::assign_componentwise<N>(*this, s, std::plus<>{}); return std::move(*this); }
        template <detail::operand_of_size<N> S> CellProxy&& operator-=(S s) && { detail::assign_componentwise<N>(*this, s, std::minus<>{}); return std::move(*this); }
        template <detail::operand_of_size<N> S> CellProxy&& operator*=(S s) && { detail::assign_componentwise<N>(*this, s, std::multiplies<>{}); return std::move(*this); }
        template <detail::operand_of_size<N> S> CellProxy&& operator/=(S s) && { detail::assign_componentwise<N>(*this, s, std::divides<>{}); return std::move(*this); }

        // clang-format on

      private:

        friend struct detail::CellAccess;

        T& at(std::size_t c) const
        {
            return m_values[c];
        }

        T* m_values;
    };

    namespace detail
    {
        // The size of the cells among A and B, which a binary operator needs:
        // at least one cell, all of the same size.
        template <class A, class B>
        constexpr std::size_t operator_size()
        {
            if constexpr (cell<A>)
            {
                return cell_traits<std::remove_cvref_t<A>>::size;
            }
            else
            {
                return cell_traits<std::remove_cvref_t<B>>::size;
            }
        }

        template <class A, class B>
        concept cell_operands = (cell<A> || cell<B>)
                             && operand_of_size<A, operator_size<A, B>()> && operand_of_size<B, operator_size<A, B>()>;
    }

    // Component by component: cell and cell, cell and number, number and cell.
    // clang-format off
    template <class A, class B> requires detail::cell_operands<A, B> auto operator+(A a, B b) { return detail::componentwise<detail::operator_size<A, B>()>(a, b, std::plus<>{}); }
    template <class A, class B> requires detail::cell_operands<A, B> auto operator-(A a, B b) { return detail::componentwise<detail::operator_size<A, B>()>(a, b, std::minus<>{}); }
    template <class A, class B> requires detail::cell_operands<A, B> auto operator*(A a, B b) { return detail::componentwise<detail::operator_size<A, B>()>(a, b, std::multiplies<>{}); }
    template <class A, class B> requires detail::cell_operands<A, B> auto operator/(A a, B b) { return detail::componentwise<detail::operator_size<A, B>()>(a, b, std::divides<>{}); }

    // clang-format on

    template <detail::cell A>
    auto operator-(A a)
    {
        return detail::componentwise<detail::cell_traits<std::remove_cvref_t<A>>::size>(0,
                                                                                        a,
                                                                                        [](const auto&, const auto& x)
                                                                                        {
                                                                                            return -x;
                                                                                        });
    }

    // Zero, as the value of one cell of `field`: a number for a scalar field,
    // a CellValue of n_comp numbers for a vector field.
    template <class Field>
    auto zero_value(const Field&)
    {
        using value_t = typename Field::value_type;
        if constexpr (scalar_field<Field>)
        {
            return value_t{0};
        }
        else
        {
            CellValue<value_t, Field::n_comp> zero;
            zero.values.fill(value_t{0});
            return zero;
        }
    }

    // The type of a copy of one cell of a field: a number for a scalar field, a
    // CellValue for a vector field. The same kernel keeps a copy of a cell of
    // either kind with `cell_value_t<Field> v = u[c];`.
    template <class Field>
    using cell_value_t = decltype(zero_value(std::declval<const Field&>()));
}
