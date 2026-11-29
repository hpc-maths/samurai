// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <type_traits>

// The cells an entry table gives to a kernel, and the values a kernel reads
// and writes through them:
//     u[c] = v[a] - v[b];
// where a, b and c are CellRef. For a scalar field, u[c] is a reference to the
// value of the cell. For a vector field, it is a CellProxy to its n_comp
// values: read, it behaves as a CellValue; assigned, it writes component by
// component.
namespace samurai
{
    // A cell of an entry table: u[cell] reads or writes its value in any
    // field of the mesh the table was recorded on.
    struct CellRef
    {
        std::size_t index;
    };

    // The value of one cell of a vector field, as a copy: N numbers.
    template <class T, std::size_t N>
    struct CellValue
    {
        static constexpr std::size_t size = N;
        using value_type                  = T;

        std::array<T, N> values;

        T& operator[](std::size_t c)
        {
            return values[c];
        }

        const T& operator[](std::size_t c) const
        {
            return values[c];
        }

        template <class Other>
            requires(Other::size == N)
        CellValue& operator+=(const Other& other)
        {
            for (std::size_t c = 0; c < N; ++c)
            {
                values[c] = static_cast<T>(values[c] + other[c]);
            }
            return *this;
        }

        template <class Other>
            requires(Other::size == N)
        CellValue& operator-=(const Other& other)
        {
            for (std::size_t c = 0; c < N; ++c)
            {
                values[c] = static_cast<T>(values[c] - other[c]);
            }
            return *this;
        }

        template <class S>
            requires std::is_arithmetic_v<S>
        CellValue& operator*=(S scalar)
        {
            for (std::size_t c = 0; c < N; ++c)
            {
                values[c] = static_cast<T>(values[c] * scalar);
            }
            return *this;
        }

        template <class S>
            requires std::is_arithmetic_v<S>
        CellValue& operator/=(S scalar)
        {
            for (std::size_t c = 0; c < N; ++c)
            {
                values[c] = static_cast<T>(values[c] / scalar);
            }
            return *this;
        }
    };

    // One cell of a vector field, in place: its N values, next to each other
    // in the storage. It cannot be copied, and assigning a proxy to another
    // copies the values.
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

        // Not copyable: `auto v = u[c]` would alias the cell of a vector field
        // where it copies the value of a scalar field. Write CellValue v = u[c].
        CellProxy(const CellProxy&) = delete;

        T& operator[](std::size_t c) const
        {
            return m_values[c];
        }

        operator CellValue<value_type, N>() const // NOLINT(google-explicit-constructor)
        {
            CellValue<value_type, N> value;
            for (std::size_t c = 0; c < N; ++c)
            {
                value[c] = m_values[c];
            }
            return value;
        }

        CellProxy& operator=(const CellProxy& other)
        {
            for (std::size_t c = 0; c < N; ++c)
            {
                m_values[c] = static_cast<value_type>(other[c]);
            }
            return *this;
        }

        template <class Other>
            requires(Other::size == N)
        CellProxy& operator=(const Other& other)
        {
            for (std::size_t c = 0; c < N; ++c)
            {
                m_values[c] = static_cast<value_type>(other[c]);
            }
            return *this;
        }

        template <class Other>
            requires(Other::size == N)
        CellProxy& operator+=(const Other& other)
        {
            for (std::size_t c = 0; c < N; ++c)
            {
                m_values[c] = static_cast<value_type>(m_values[c] + other[c]);
            }
            return *this;
        }

        template <class Other>
            requires(Other::size == N)
        CellProxy& operator-=(const Other& other)
        {
            for (std::size_t c = 0; c < N; ++c)
            {
                m_values[c] = static_cast<value_type>(m_values[c] - other[c]);
            }
            return *this;
        }

        template <class S>
            requires std::is_arithmetic_v<S>
        CellProxy& operator*=(S scalar)
        {
            for (std::size_t c = 0; c < N; ++c)
            {
                m_values[c] = static_cast<value_type>(m_values[c] * scalar);
            }
            return *this;
        }

        template <class S>
            requires std::is_arithmetic_v<S>
        CellProxy& operator/=(S scalar)
        {
            for (std::size_t c = 0; c < N; ++c)
            {
                m_values[c] = static_cast<value_type>(m_values[c] / scalar);
            }
            return *this;
        }

      private:

        T* m_values;
    };

    // A CellValue or a CellProxy.
    template <class T>
    concept cell_value = requires {
        T::size;
        typename T::value_type;
    } && (std::same_as<T, CellValue<typename T::value_type, T::size>> || std::same_as<T, CellProxy<typename T::value_type, T::size>> || std::same_as<T, CellProxy<const typename T::value_type, T::size>>);

    // Component by component, in the common type of the operands: each
    // component goes through the operations the same code would apply to a
    // scalar field, in the same order and the same type.
    template <cell_value A, cell_value B>
        requires(A::size == B::size)
    auto operator+(const A& a, const B& b)
    {
        using T = std::common_type_t<typename A::value_type, typename B::value_type>;
        CellValue<T, A::size> result;
        for (std::size_t c = 0; c < A::size; ++c)
        {
            result[c] = static_cast<T>(a[c]) + static_cast<T>(b[c]);
        }
        return result;
    }

    template <cell_value A, cell_value B>
        requires(A::size == B::size)
    auto operator-(const A& a, const B& b)
    {
        using T = std::common_type_t<typename A::value_type, typename B::value_type>;
        CellValue<T, A::size> result;
        for (std::size_t c = 0; c < A::size; ++c)
        {
            result[c] = static_cast<T>(a[c]) - static_cast<T>(b[c]);
        }
        return result;
    }

    template <cell_value A>
    auto operator-(const A& a)
    {
        CellValue<typename A::value_type, A::size> result;
        for (std::size_t c = 0; c < A::size; ++c)
        {
            result[c] = -a[c];
        }
        return result;
    }

    template <cell_value A, class S>
        requires std::is_arithmetic_v<S>
    auto operator*(const A& a, S scalar)
    {
        using T = std::common_type_t<typename A::value_type, S>;
        CellValue<T, A::size> result;
        for (std::size_t c = 0; c < A::size; ++c)
        {
            result[c] = static_cast<T>(a[c]) * static_cast<T>(scalar);
        }
        return result;
    }

    template <cell_value A, class S>
        requires std::is_arithmetic_v<S>
    auto operator*(S scalar, const A& a)
    {
        using T = std::common_type_t<typename A::value_type, S>;
        CellValue<T, A::size> result;
        for (std::size_t c = 0; c < A::size; ++c)
        {
            result[c] = static_cast<T>(scalar) * static_cast<T>(a[c]);
        }
        return result;
    }

    template <cell_value A, class S>
        requires std::is_arithmetic_v<S>
    auto operator/(const A& a, S scalar)
    {
        using T = std::common_type_t<typename A::value_type, S>;
        CellValue<T, A::size> result;
        for (std::size_t c = 0; c < A::size; ++c)
        {
            result[c] = static_cast<T>(a[c]) / static_cast<T>(scalar);
        }
        return result;
    }

    // Zero, as the value of one cell of `field`: a number for a scalar field,
    // a CellValue of n_comp numbers for a vector field.
    template <class Field>
    auto zero_value(const Field&)
    {
        using value_t = typename Field::value_type;
        if constexpr (Field::is_scalar)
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
}
