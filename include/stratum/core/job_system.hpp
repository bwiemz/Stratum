#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace stratum {

struct JobHandle {
    std::shared_ptr<std::atomic<uint32_t>> counter;

    [[nodiscard]] bool is_complete() const noexcept {
        return !counter || counter->load(std::memory_order_acquire) == 0;
    }
};

class JobSystem {
public:
    explicit JobSystem(uint32_t worker_count = 0);
    ~JobSystem();

    JobSystem(const JobSystem&) = delete;
    JobSystem& operator=(const JobSystem&) = delete;
    JobSystem(JobSystem&&) = delete;
    JobSystem& operator=(JobSystem&&) = delete;

    template <typename Fn>
    JobHandle dispatch(Fn&& fn) {
        auto counter = std::make_shared<std::atomic<uint32_t>>(1u);
        JobNode* node = make_job_node(std::forward<Fn>(fn), counter);
        enqueue_node(node, true);
        return JobHandle{std::move(counter)};
    }

    template <typename Fn>
    JobHandle parallel_for(uint32_t count, uint32_t grain, Fn&& fn) {
        if (count == 0) {
            return JobHandle{};
        }
        const uint32_t effective_grain = grain > 0 ? grain : 1u;
        const uint32_t num_chunks = (count + effective_grain - 1u) / effective_grain;

        if (workers_.empty()) {
            fn(0u, count);
            return JobHandle{};
        }

        using DecayFn = std::decay_t<Fn>;
        auto shared_fn = std::make_shared<DecayFn>(std::forward<Fn>(fn));
        auto counter = std::make_shared<std::atomic<uint32_t>>(num_chunks);

        for (uint32_t chunk = 0; chunk < num_chunks; ++chunk) {
            const uint32_t begin = chunk * effective_grain;
            const uint32_t end = (begin + effective_grain < count) ? (begin + effective_grain) : count;
            JobNode* node = make_job_node(
                [shared_fn, begin, end]() { (*shared_fn)(begin, end); },
                counter
            );
            enqueue_node(node, false);
        }
        wake_all();
        return JobHandle{std::move(counter)};
    }

    void wait(const JobHandle& handle);

    // Runs fn(0) to fn(count - 1) on the calling thread and on workers that are free, and returns when all are done. For
    // work that a frame has to finish: wait() would also make the caller run, and queue behind, unrelated jobs such as
    // file loads, while here busy workers only cost the speed-up. fn must be safe to call from several threads at once.
    template <typename Fn>
    void run_with_free_workers(uint32_t count, const Fn& fn) {
        struct Progress {
            std::atomic<uint32_t> next{0u};
            std::atomic<uint32_t> done{0u};
        };
        // Helpers that only start after this call has returned find nothing left and touch nothing but `progress`
        const auto progress = std::make_shared<Progress>();
        const auto take_part = [progress, count, call = &fn]() noexcept {
            for (uint32_t i = progress->next.fetch_add(1u, std::memory_order_relaxed); i < count;
                 i = progress->next.fetch_add(1u, std::memory_order_relaxed)) {
                (*call)(i);
                progress->done.fetch_add(1u, std::memory_order_release);
            }
        };
        const uint32_t helpers = count > 0u ? std::min(count - 1u, worker_count()) : 0u;
        for (uint32_t i = 0u; i < helpers; ++i) {
            (void)dispatch(take_part);
        }
        take_part();
        while (progress->done.load(std::memory_order_acquire) < count) {
            std::this_thread::yield();
        }
    }

    // Weak liveness token invalidated at the start of ~JobSystem() so async queues
    // caching a JobSystem* never dereference a destroyed executor.
    [[nodiscard]] std::weak_ptr<std::atomic<bool>> liveness_token() const noexcept {
        return alive_token_;
    }

    [[nodiscard]] uint32_t worker_count() const noexcept {
        return static_cast<uint32_t>(workers_.size());
    }

private:
    struct JobNode {
        void (*run_and_destroy)(JobNode* self) = nullptr;
        std::shared_ptr<std::atomic<uint32_t>> counter;
        void* heap_payload = nullptr;
        alignas(16) std::byte inline_storage[48]{};
    };

    class WorkStealingDeque {
    public:
        static constexpr size_t kCapacity = 4096;
        static constexpr size_t kMask = kCapacity - 1;

        WorkStealingDeque();
        ~WorkStealingDeque();

        WorkStealingDeque(const WorkStealingDeque&) = delete;
        WorkStealingDeque& operator=(const WorkStealingDeque&) = delete;

        bool push(JobNode* job) noexcept;
        JobNode* pop() noexcept;
        JobNode* steal() noexcept;

    private:
        alignas(64) std::atomic<int64_t> top_{0};
        alignas(64) std::atomic<int64_t> bottom_{0};
        std::atomic<JobNode*>* buffer_ = nullptr;
    };

    template <typename Fn>
    static JobNode* make_job_node(Fn&& fn, std::shared_ptr<std::atomic<uint32_t>> counter) {
        using DecayFn = std::decay_t<Fn>;
        auto* node = new JobNode();
        node->counter = std::move(counter);

        if constexpr (sizeof(DecayFn) <= sizeof(JobNode::inline_storage) &&
                      alignof(DecayFn) <= alignof(decltype(JobNode::inline_storage)) &&
                      std::is_nothrow_move_constructible_v<DecayFn>) {
            std::construct_at(reinterpret_cast<DecayFn*>(node->inline_storage), std::forward<Fn>(fn));
            node->run_and_destroy = [](JobNode* self) {
                auto cnt = std::move(self->counter);
                auto* callable = std::launder(reinterpret_cast<DecayFn*>(self->inline_storage));
                (*callable)();
                std::destroy_at(callable);
                delete self;
                if (cnt) {
                    cnt->fetch_sub(1u, std::memory_order_release);
                }
            };
        } else {
            auto* heap_fn = new DecayFn(std::forward<Fn>(fn));
            node->heap_payload = heap_fn;
            node->run_and_destroy = [](JobNode* self) {
                auto cnt = std::move(self->counter);
                auto* callable = static_cast<DecayFn*>(self->heap_payload);
                (*callable)();
                delete callable;
                delete self;
                if (cnt) {
                    cnt->fetch_sub(1u, std::memory_order_release);
                }
            };
        }
        return node;
    }

    void enqueue_node(JobNode* node, bool notify);
    void wake_one();
    void wake_all();
    void shutdown_workers() noexcept;
    JobNode* try_acquire_job(uint32_t worker_idx);
    void worker_loop(uint32_t worker_idx);
    static void execute_job(JobNode* node);

    std::vector<std::unique_ptr<WorkStealingDeque>> deques_;

    std::mutex queue_mutex_;
    std::condition_variable cv_;
    std::deque<JobNode*> global_queue_;

    alignas(64) std::atomic<uint64_t> work_seq_{0};
    alignas(64) std::atomic<uint32_t> sleeping_workers_{0};
    std::atomic<bool> stop_{false};
    std::shared_ptr<std::atomic<bool>> alive_token_ = std::make_shared<std::atomic<bool>>(true);
    std::vector<std::thread> workers_;
};

} // namespace stratum

namespace stratum::core {
using stratum::JobHandle;
using stratum::JobSystem;
} // namespace stratum::core
