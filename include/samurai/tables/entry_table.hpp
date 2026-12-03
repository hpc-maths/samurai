// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <any>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../row_chunks.hpp"

// The engine of the entry tables: the store of a mesh, the keys, and the two
// paths of for_each_table_entry, from the table of the mesh or from a traversal
// of the set. The interface is in table.hpp; the protocol (keys, emit, pool,
// lifetime, threads) is described in docs/source/reference/entry_tables.md.
//
// A key gives `entry_type`, is trivially copyable without padding (two keys
// are the same when their bytes are), and produces its entries:
//     template <class Mesh, class Emit>
//     void produce(const Mesh& mesh, Emit& emit) const; // emit(entry)
// A row separable key (static constexpr bool row_separable = true, see table.hpp)
// also produces the entries of a chunk of the rows of its traversal:
//     void produce(const Mesh& mesh, Emit& emit, RowChunk rows) const;
namespace samurai
{
    // `count` storage indices from `first` in the pool of a table: the cells
    // of an entry that has a variable number of them.
    struct PoolRange
    {
        std::size_t first;
        std::size_t count;
    };

    // The storage indices of `range`.
    inline std::span<const std::size_t> cells_of(std::span<const std::size_t> pool, const PoolRange& range)
    {
        return pool.subspan(range.first, range.count);
    }

    namespace detail
    {
        // Read from the environment once; atomic, so that a thread may change
        // it while others call for_each_entry.
        inline std::atomic<bool>& entry_tables_flag()
        {
            static std::atomic<bool> enabled{[]
                                             {
                                                 const char* value = std::getenv("SAMURAI_ENTRY_TABLES");
                                                 return value == nullptr || std::string_view(value) != "0";
                                             }()};
            return enabled;
        }
    }

    // Whether meshes keep tables. The environment variable SAMURAI_ENTRY_TABLES
    // set to 0 disables them; set_entry_tables_enabled changes it in a program.
    inline bool entry_tables_enabled() noexcept
    {
        return detail::entry_tables_flag().load();
    }

    // With false, every for_each_entry traverses its set expression; the tables
    // already recorded stay in their mesh.
    inline void set_entry_tables_enabled(bool enabled) noexcept
    {
        detail::entry_tables_flag().store(enabled);
    }

    namespace detail
    {
        // N rows of `len` consecutive cells, each given by the storage index of its first cell.
        template <std::size_t N>
        struct Rows
        {
            std::size_t len;
            std::array<std::size_t, N> at;
        };

        template <class Key>
        constexpr void check_entry_table_key()
        {
            static_assert(requires { typename Key::entry_type; }, "an entry table key gives the type of its entries: using entry_type = ...;");
            static_assert(std::is_trivially_copyable_v<typename Key::entry_type>, "the entries of an entry table are trivially copyable");
            static_assert(
                std::is_trivially_copyable_v<Key> && (std::is_empty_v<Key> || std::has_unique_object_representations_v<Key>),
                "an entry table key is compared through its bytes: trivially copyable, without padding (members of one integer type)");
        }

        template <class Entry>
        struct EntryTable
        {
            std::vector<Entry> entries;
            std::vector<std::size_t> pool;
        };

        template <class Kernel, class Entry>
        void call_kernel(Kernel& kernel, const Entry& entry, std::span<const std::size_t> pool)
        {
            if constexpr (std::invocable<Kernel&, const Entry&, std::span<const std::size_t>>)
            {
                kernel(entry, pool);
            }
            else
            {
                kernel(entry);
            }
        }

        // The ranges a producer opens and fills in a pool.
        class PoolWriter
        {
          public:

            explicit PoolWriter(std::vector<std::size_t>& pool)
                : m_pool(pool)
            {
            }

            PoolRange new_range() const
            {
                return {.first = m_pool.size(), .count = 0};
            }

            // Appends to the range opened last.
            void add(PoolRange& range, std::size_t index)
            {
                assert(range.first + range.count == m_pool.size() && "emit.add() appends to the range opened last");
                m_pool.push_back(index);
                ++range.count;
            }

          private:

            std::vector<std::size_t>& m_pool;
        };

        // What produce() emits to when the entries are kept.
        template <class Entry>
        class EntryRecorder : public PoolWriter
        {
          public:

            explicit EntryRecorder(EntryTable<Entry>& table)
                : PoolWriter(table.pool)
                , m_table(table)
            {
            }

            void operator()(const Entry& entry)
            {
                m_table.entries.push_back(entry);
            }

          private:

            EntryTable<Entry>& m_table;
        };

        // What produce() emits to when they are not: each entry goes straight
        // to the kernel. The pool is kept for the whole traversal, as in a
        // table, so that a range opened before an entry is emitted stays valid.
        template <class Entry, class Kernel>
        class EntryForwarder : public PoolWriter
        {
          public:

            EntryForwarder(Kernel& kernel, std::vector<std::size_t>& pool)
                : PoolWriter(pool)
                , m_kernel(kernel)
                , m_pool(pool)
            {
            }

            void operator()(const Entry& entry)
            {
                call_kernel(m_kernel, entry, std::span<const std::size_t>(m_pool));
            }

          private:

            Kernel& m_kernel;
            const std::vector<std::size_t>& m_pool;
        };

        struct KeyBytesHash
        {
            template <class Key>
            std::size_t operator()(const Key& key) const noexcept
            {
                if constexpr (std::is_empty_v<Key>)
                {
                    return 0; // a key without members: one table per mesh
                }
                else
                {
                    // A key has no padding (see check_entry_table_key), so its bytes
                    // are its value: hashed as a string of bytes by the standard library.
                    const auto bytes = std::bit_cast<std::array<char, sizeof(Key)>>(key);
                    return std::hash<std::string_view>{}(std::string_view(bytes.data(), bytes.size()));
                }
            }
        };

        struct KeyBytesEqual
        {
            template <class Key>
            bool operator()(const Key& a, const Key& b) const noexcept
            {
                if constexpr (std::is_empty_v<Key>)
                {
                    return true;
                }
                else
                {
                    return std::memcmp(&a, &b, sizeof(Key)) == 0;
                }
            }
        };

        // The tables of the keys of one type, by key.
        template <class Key>
        using key_tables_t = std::unordered_map<Key, EntryTable<typename Key::entry_type>, KeyBytesHash, KeyBytesEqual>;

        // The entries of `key` on `mesh`, from its set expression.
        template <class Mesh, class Key>
        auto record_entries(const Mesh& mesh, const Key& key)
        {
            EntryTable<typename Key::entry_type> recorded;
            EntryRecorder<typename Key::entry_type> recorder(recorded);
            key.produce(mesh, recorder);
            return recorded;
        }

        // The tables of one mesh, each recorded the first time it is asked for.
        // It knows nothing of the keys. A mesh owns one and empties it each
        // time it rebuilds its cells or the meshes of its neighbours (see
        // Mesh_base): a table is valid as long as the mesh is not modified
        // behind its back, through its non-const accessors.
        //
        // Recording behind a const mesh makes it safe to read the tables of one
        // mesh from several threads, as the prediction caches are.
        class EntryTableStore
        {
          public:

            EntryTableStore() = default;

            // A copy starts empty and records its tables again on first use: they
            // are a cache, and std::shared_mutex is not copyable, so the copy of a
            // mesh would be deleted without this constructor.
            EntryTableStore(const EntryTableStore&) noexcept
            {
            }

            // Same for an assignment: the store assigned to is emptied, not
            // filled with the tables of `other`.
            EntryTableStore& operator=(const EntryTableStore& other) noexcept
            {
                if (this != &other)
                {
                    clear();
                }
                return *this;
            }

            EntryTableStore(EntryTableStore&& other) noexcept
            {
                swap(other);
            }

            EntryTableStore& operator=(EntryTableStore&& other) noexcept
            {
                if (this != &other)
                {
                    clear();
                    swap(other);
                }
                return *this;
            }

            ~EntryTableStore() = default;

            void swap(EntryTableStore& other) noexcept
            {
                if (this != &other)
                {
                    const std::scoped_lock lock(m_mutex, other.m_mutex);
                    m_tables.swap(other.m_tables);
                }
            }

            void clear() noexcept
            {
                const std::unique_lock lock(m_mutex);
                m_tables.clear();
            }

            // The table of `key`, recorded on `mesh` the first time. The
            // reference stays valid until clear().
            template <class Key, class Mesh>
            const EntryTable<typename Key::entry_type>& get(const Key& key, const Mesh& mesh) const
            {
                {
                    const std::shared_lock lock(m_mutex);
                    if (const auto* found = find_table(key))
                    {
                        return *found;
                    }
                }
                // Recorded outside the lock: a producer may read other tables. When
                // two threads record the same table, the first one kept wins.
                auto recorded = record_entries(mesh, key);
                const std::unique_lock lock(m_mutex);
                return emplace_table(key, std::move(recorded));
            }

            // Whether the table of `key` is recorded.
            template <class Key>
            bool has(const Key& key) const
            {
                const std::shared_lock lock(m_mutex);
                return find_table(key) != nullptr;
            }

            // Keeps `table`, recorded elsewhere, as the table of `key`: what get()
            // would have recorded. When the table of `key` is already there, the
            // first one is kept.
            template <class Key>
            void insert(const Key& key, EntryTable<typename Key::entry_type>&& table) const
            {
                const std::unique_lock lock(m_mutex);
                emplace_table(key, std::move(table));
            }

          private:

            mutable std::shared_mutex m_mutex;

            // One address per key type, without RTTI. The variable is writable
            // so that no linker folds the tags of two key types into one
            // address, as identical read-only data may be. Shared libraries
            // built with hidden visibility may each have their own: they then
            // record their own tables, never read the tables of another.
            template <class Key>
            inline static char table_type_tag = 0; // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

            // The tables of the keys of each type, by type.
            mutable std::unordered_map<const void*, std::any> m_tables;

            // The table of `key`, or null. The caller holds the lock.
            template <class Key>
            const EntryTable<typename Key::entry_type>* find_table(const Key& key) const
            {
                const auto slot = m_tables.find(&table_type_tag<Key>);
                if (slot == m_tables.end() || !slot->second.has_value())
                {
                    return nullptr;
                }
                const auto& tables = std::any_cast<const key_tables_t<Key>&>(slot->second);
                const auto found   = tables.find(key);
                return found == tables.end() ? nullptr : &found->second;
            }

            // Keeps `table` for `key`, unless a table is already there, and returns
            // the one kept. The caller holds the lock exclusively.
            template <class Key>
            const EntryTable<typename Key::entry_type>& emplace_table(const Key& key, EntryTable<typename Key::entry_type>&& table) const
            {
                auto& slot = m_tables[&table_type_tag<Key>];
                if (!slot.has_value())
                {
                    slot.template emplace<key_tables_t<Key>>();
                }
                return std::any_cast<key_tables_t<Key>&>(slot).try_emplace(key, std::move(table)).first->second;
            }
        };

        template <class Mesh>
        concept has_entry_tables = requires(const Mesh& mesh) {
            { mesh.entry_tables() } -> std::same_as<const EntryTableStore&>;
        };
    }

    namespace detail
    {
        // Calls kernel(entry), or kernel(entry, pool), for each entry of `key` on
        // `mesh`, in the order produce() emits them: from the table of the mesh when
        // it keeps tables, by traversing the set expression otherwise.
        template <class Mesh, class Key, class Kernel>
        void for_each_table_entry(const Mesh& mesh, const Key& key, Kernel&& kernel)
        {
            check_entry_table_key<Key>();
            if constexpr (has_entry_tables<Mesh>)
            {
                if (entry_tables_enabled())
                {
                    const auto& kept = mesh.entry_tables().get(key, mesh);
                    const std::span<const std::size_t> pool(kept.pool);
                    for (const auto& entry : kept.entries)
                    {
                        call_kernel(kernel, entry, pool);
                    }
                    return;
                }
            }
            std::vector<std::size_t> pool;
            EntryForwarder<typename Key::entry_type, std::remove_reference_t<Kernel>> forwarder(kernel, pool);
            key.produce(mesh, forwarder);
        }
    }

    namespace detail
    {
        template <class Key>
        concept row_separable_key = requires { requires Key::row_separable; };

        // What the produce() of a row separable key emits to when its table is recorded by
        // chunks of rows: the entries only. A row separable family has no pool (see table.hpp),
        // and one that would use it does not compile here.
        template <class Entry>
        struct ChunkRecorder
        {
            std::vector<Entry>& entries;

            void operator()(const Entry& entry)
            {
                entries.push_back(entry);
            }
        };

        // The tables of several row separable keys recorded in a single parallel region, ahead of
        // the first call of for_each_entry that would have recorded them one by one. The table of a
        // key is cut in chunks of rows by weight, the chunks of all the tables are shared out
        // between the threads, the heaviest first, and the chunks of a table are put end to end in
        // the order of their rows: the table is the one that a sequential recording gives, entry for
        // entry (the traversal of a key visits its rows in increasing order). Without OpenMP, with one
        // thread, or when the tables are disabled, nothing is recorded: the tables are then recorded
        // one by one when asked for.
        //
        // Call it outside any parallel region.
        template <class Mesh>
        class TableRecording
        {
          public:

            explicit TableRecording(const Mesh& mesh)
                : m_mesh(mesh)
                , m_threads(available_threads())
            {
            }

            // Adds the table of `key`, whose set expression has `weight` intervals to traverse, unless
            // the mesh has it already.
            template <class Key>
            void add(const Key& key, std::size_t weight)
            {
                static_assert(row_separable_key<Key>, "only the tables of row separable keys are recorded ahead");
                check_entry_table_key<Key>();
                if (m_mesh.entry_tables().has(key))
                {
                    return;
                }
                using entry_t = typename Key::entry_type;
                // the chunks of the table, at most one per thread
                std::vector<std::vector<entry_t>> chunks(static_cast<std::size_t>(m_threads));
                m_jobs.push_back({weight,
                                  [&mesh = m_mesh, key, chunks = std::move(chunks)](Step step, RowChunk rows) mutable
                                  {
                                      if (step == Step::record)
                                      {
                                          ChunkRecorder<entry_t> recorder{chunks[static_cast<std::size_t>(rows.index)]};
                                          key.produce(mesh, recorder, rows);
                                          return;
                                      }
                                      EntryTable<entry_t> table;
                                      table.entries = std::move(chunks.front());
                                      for (std::size_t c = 1; c < static_cast<std::size_t>(rows.count); ++c)
                                      {
                                          table.entries.insert(table.entries.end(), chunks[c].begin(), chunks[c].end());
                                      }
                                      mesh.entry_tables().insert(key, std::move(table));
                                  }});
            }

            // Records the tables and gives them to the store of the mesh.
            void run()
            {
                if (!m_jobs.empty() && m_threads > 1 && entry_tables_enabled())
                {
                    const auto tasks = plan_row_chunks<Mesh::dim>(
                        m_jobs.size(),
                        [&](std::size_t job)
                        {
                            return m_jobs[job].weight;
                        },
                        m_threads,
                        RowCut::by_weight,
                        ChunkOrder::heaviest_first);
                    std::vector<int> counts(m_jobs.size(), 1);
                    for (const auto& task : tasks)
                    {
                        counts[task.job] = task.rows.count;
                    }
                    run_row_chunk_tasks(
                        tasks,
                        [&](const RowChunkTask& task)
                        {
                            m_jobs[task.job].run(Step::record, task.rows);
                        },
                        m_jobs.size(),
                        [&](std::size_t job)
                        {
                            m_jobs[job].run(Step::store, {0, counts[job]});
                        });
                }
                m_jobs.clear();
            }

          private:

            enum class Step
            {
                record, // records the chunk `rows` of the table
                store   // puts the `rows.count` chunks end to end and gives the table to the store
            };

            struct Job
            {
                std::size_t weight;
                std::function<void(Step, RowChunk)> run;
            };

            const Mesh& m_mesh;
            int m_threads; // those of the region, fixed when the recording starts
            std::vector<Job> m_jobs;
        };

        // Same as for_each_table_entry, for kernels whose entries are independent: no entry reads or
        // writes a cell that another entry of the table writes. The entries of a table of at least
        // thread_tuning().parallel_replay_min_entries are shared out between the threads, in blocks.
        // The kernel must not throw. With one thread, in a parallel region, without tables, or for a
        // smaller table, it is for_each_table_entry.
        template <class Mesh, class Key, class Kernel>
        void for_each_table_entry_parallel(const Mesh& mesh, const Key& key, Kernel&& kernel)
        {
            check_entry_table_key<Key>();
            if constexpr (has_entry_tables<Mesh>)
            {
                if (entry_tables_enabled() && available_threads() > 1)
                {
                    const auto& kept = mesh.entry_tables().get(key, mesh);
                    const auto n     = static_cast<long>(kept.entries.size());
                    if (static_cast<std::size_t>(n) >= thread_tuning().parallel_replay_min_entries)
                    {
                        const std::span<const std::size_t> pool(kept.pool);
                        const auto* entries = kept.entries.data();
#ifdef SAMURAI_WITH_OPENMP
#pragma omp parallel for schedule(static)
#endif
                        for (long k = 0; k < n; ++k)
                        {
                            call_kernel(kernel, entries[k], pool);
                        }
                        return;
                    }
                }
            }
            for_each_table_entry(mesh, key, std::forward<Kernel>(kernel));
        }
    }
}
