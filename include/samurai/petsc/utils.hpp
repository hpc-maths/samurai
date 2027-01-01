// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once
#include <petsc.h>
#include <type_traits>
#include <xtensor/containers/xfixed.hpp>

#include "../field/concepts.hpp"

namespace samurai
{
    namespace petsc
    {

        enum class BlockAssemblyType
        {
            Monolithic,
            NestedMatrices
        };

        // Concept to check if a type is xt::xtensor
        template <typename T>
        struct is_xtensor_impl : std::false_type
        {
        };

        template <typename T, std::size_t N, xt::layout_type L, class A>
        struct is_xtensor_impl<xt::xtensor<T, N, L, A>> : std::true_type
        {
        };

        template <typename T>
        concept is_xtensor = is_xtensor_impl<std::remove_cv_t<T>>::value;

        inline Vec create_petsc_vector(PetscInt local_size)
        {
            Vec v;
            VecCreate(PETSC_COMM_WORLD, &v);
#ifdef SAMURAI_WITH_MPI
            VecSetType(v, VECMPI);
#else
            VecSetType(v, VECSEQ);
#endif
            VecSetFromOptions(v);
            VecSetSizes(v, local_size, PETSC_DETERMINE);
            return v;
        }

        template <class Field>
        Vec create_petsc_vector_from(Field& f)
        {
            Vec v;
            auto n = static_cast<PetscInt>(f.mesh().nb_cells() * Field::n_comp);
            VecCreateSeqWithArray(PETSC_COMM_SELF, 1, n, f.array().data(), &v);
            PetscObjectSetName(reinterpret_cast<PetscObject>(v), f.name().data());
            return v;
        }

        template <class T, std::size_t N, xt::layout_type L, class A>
        Vec create_petsc_vector_from(const xt::xtensor<T, N, L, A>& f)
        {
            Vec v;
            auto n = static_cast<PetscInt>(f.size());
            VecCreateSeqWithArray(PETSC_COMM_SELF, 1, n, f.data(), &v);
            return v;
        }

        template <class Field>
        void copy(Field& f, Vec& v)
        {
            PetscInt n_vec;
            VecGetLocalSize(v, &n_vec);
            assert(static_cast<PetscInt>(f.mesh().nb_cells() * Field::n_comp) == n_vec);

            double* v_data;
            VecGetArray(v, &v_data);
            std::copy(f.array().begin(), f.array().end(), v_data);
            VecRestoreArray(v, &v_data);
        }

        template <class Field>
        void copy(const Field& f, Vec& v, PetscInt shift)
        {
            auto n = static_cast<PetscInt>(f.mesh().nb_cells() * Field::n_comp);

            PetscInt n_vec;
            VecGetSize(v, &n_vec);
            assert(shift + n <= n_vec);

            for (PetscInt i = 0; i < n; ++i)
            {
                double value = f.array().data()[i];
                VecSetValue(v, shift + i, value, INSERT_VALUES);
            }
        }

        template <class T, std::size_t N, xt::layout_type L, class A>
        void copy(const xt::xtensor<T, N, L, A>& f, Vec& v, PetscInt shift)
        {
            auto n = static_cast<PetscInt>(f.size());

            PetscInt n_vec;
            VecGetSize(v, &n_vec);
            assert(shift + n <= n_vec);

            for (PetscInt i = 0; i < n; ++i)
            {
                double value = f.data()[i];
                VecSetValue(v, shift + i, value, INSERT_VALUES);
            }
        }

        template <class Field>
        void copy(Vec& v, Field& f)
        {
            std::size_t n = f.mesh().nb_cells() * Field::n_comp;

            PetscInt n_vec;
            VecGetLocalSize(v, &n_vec);
            assert(static_cast<PetscInt>(n) == n_vec);

            const double* arr;
            VecGetArrayRead(v, &arr);

            for (std::size_t i = 0; i < n; ++i)
            {
                f.array().data()[i] = arr[i];
            }

            VecRestoreArrayRead(v, &arr);
        }

        template <class Field>
        void copy(PetscInt shift, Vec& v, Field& f)
        {
            std::size_t n = f.mesh().nb_cells() * Field::n_comp;

            PetscInt n_vec;
            VecGetSize(v, &n_vec);
            assert(shift + static_cast<PetscInt>(n) <= n_vec);

            const double* arr;
            VecGetArrayRead(v, &arr);

            for (std::size_t i = 0; i < n; ++i)
            {
                f.array().data()[i] = arr[static_cast<std::size_t>(shift) + i];
            }

            VecRestoreArrayRead(v, &arr);
        }

        template <class T, std::size_t N, xt::layout_type L, class A>
        void copy(Vec& v, xt::xtensor<T, N, L, A>& f)
        {
            std::size_t n = f.size();

            PetscInt n_vec;
            VecGetSize(v, &n_vec);
            assert(static_cast<PetscInt>(n) == n_vec);

            const double* arr;
            VecGetArrayRead(v, &arr);

            for (std::size_t i = 0; i < n; ++i)
            {
                f.data()[i] = arr[i];
            }
        }

        template <class T, std::size_t N, xt::layout_type L, class A>
        void copy(PetscInt shift, Vec& v, xt::xtensor<T, N, L, A>& f)
        {
            std::size_t n = f.size();

            PetscInt n_vec;
            VecGetSize(v, &n_vec);
            assert(shift + static_cast<PetscInt>(n) <= n_vec);

            const double* arr;
            VecGetArrayRead(v, &arr);

            for (std::size_t i = 0; i < n; ++i)
            {
                f.data()[i] = arr[static_cast<std::size_t>(shift) + i];
            }
        }

        inline bool check_nan_or_inf(const Vec& v)
        {
            PetscInt n;
            VecGetSize(v, &n);
            const double* arr;
            VecGetArrayRead(v, &arr);

            bool is_nan_or_inf = false;
            for (PetscInt i = 0; i < n; ++i)
            {
                if (std::isnan(arr[i]) || std::isinf(arr[i]) || (std::abs(arr[i]) < 1e-300 && std::abs(arr[i]) != 0))
                {
                    is_nan_or_inf = true;
                    VecView(v, PETSC_VIEWER_STDOUT_(PETSC_COMM_SELF));
                    std::cout << std::endl;
                    break;
                }
            }
            VecRestoreArrayRead(v, &arr);
            return !is_nan_or_inf;
        }

        template <class Field>
        void copy(Field& f, const typename Field::cell_t& cell, Vec& v)
        {
#if !defined(NDEBUG)
            PetscInt n_vec;
            VecGetSize(v, &n_vec);
            assert(static_cast<PetscInt>(Field::n_comp) == n_vec);
#endif
            double* v_data;
            VecGetArray(v, &v_data);

            if constexpr (scalar_field<Field>)
            {
                v_data[0] = f[cell];
            }
            else
            {
                for (std::size_t i = 0; i < Field::n_comp; ++i)
                {
                    v_data[i] = f[cell](i);
                }
            }

            VecRestoreArray(v, &v_data);
        }

        template <class Field>
        Vec create_petsc_vector_from(Field& f, const typename Field::cell_t& cell)
        {
            Vec v;
            auto vec_size        = static_cast<PetscInt>(Field::n_comp);
            auto cell_data_index = Field::n_comp * static_cast<std::size_t>(cell.index);
            VecCreateSeqWithArray(PETSC_COMM_SELF, 1, vec_size, &f.array().data()[cell_data_index], &v);
            return v;
        }

        template <class Field>
        void copy(Vec& v, Field& f, const typename Field::cell_t& cell)
        {
#if !defined(NDEBUG)
            PetscInt n_vec;
            VecGetSize(v, &n_vec);
            assert(static_cast<PetscInt>(Field::n_comp) == n_vec);
#endif
            const double* v_data;
            VecGetArrayRead(v, &v_data);

            if constexpr (scalar_field<Field>)
            {
                f[cell] = v_data[0];
            }
            else
            {
                for (std::size_t i = 0; i < Field::n_comp; ++i)
                {
                    f[cell][i] = v_data[i];
                }
            }

            VecRestoreArrayRead(v, &v_data);
        }

        inline void copy(PetscScalar value, Vec& v)
        {
#if !defined(NDEBUG)
            PetscInt n_vec;
            VecGetSize(v, &n_vec);
            assert(n_vec == 1);
#endif
            PetscScalar* v_data;
            VecGetArray(v, &v_data);
            v_data[0] = value;
            VecRestoreArray(v, &v_data);
        }

        template <std::size_t size>
        void copy(xt::xtensor_fixed<PetscScalar, xt::xshape<size>>& container, Vec& v)
        {
#if !defined(NDEBUG)
            PetscInt n_vec;
            VecGetSize(v, &n_vec);
            assert(n_vec == size);
#endif
            PetscScalar* v_data;
            VecGetArray(v, &v_data);
            std::copy(container.linear_begin(), container.linear_end(), v_data);
            VecRestoreArray(v, &v_data);
        }

    } // end namespace petsc

    template <class Mesh>
    bool is_uniform(const Mesh& mesh)
    {
        using mesh_id_t = typename Mesh::mesh_id_t;
        return mesh[mesh_id_t::cells].min_level() == mesh[mesh_id_t::cells].max_level();
    }
} // end namespace samurai
