#include "stratum/core/job_system.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/profiler.hpp"

#include <algorithm>
#include <memory>
#include <string>

namespace stratum {
namespace {

thread_local JobSystem* t_job_system = nullptr;
thread_local uint32_t t_worker_index = UINT32_MAX;

} // namespace

JobSystem::WorkStealingDeque::WorkStealingDeque() {
    const size_t bytes = kCapacity * sizeof(std::atomic<JobNode*>);
    buffer_ = static_cast<std::atomic<JobNode*>*>(tracked_alloc(bytes, 64, MemoryTag::Core));
    for (size_t i = 0; i < kCapacity; ++i) {
        std::construct_at(&buffer_[i], nullptr);
    }
}

JobSystem::WorkStealingDeque::~WorkStealingDeque() {
    if (buffer_) {
        for (size_t i = 0; i < kCapacity; ++i) {
            std::destroy_at(&buffer_[i]);
        }
        tracked_free(buffer_, kCapacity * sizeof(std::atomic<JobNode*>), MemoryTag::Core);
        buffer_ = nullptr;
    }
}

bool JobSystem::WorkStealingDeque::push(JobNode* job) noexcept {
    const int64_t b = bottom_.load(std::memory_order_relaxed);
    const int64_t t = top_.load(std::memory_order_acquire);
    if (b - t >= static_cast<int64_t>(kCapacity)) {
        return false;
    }
    buffer_[static_cast<size_t>(b) & kMask].store(job, std::memory_order_release);
    bottom_.store(b + 1, std::memory_order_release);
    return true;
}

JobSystem::JobNode* JobSystem::WorkStealingDeque::pop() noexcept {
    const int64_t b = bottom_.load(std::memory_order_relaxed) - 1;
    bottom_.store(b, std::memory_order_seq_cst);
    int64_t t = top_.load(std::memory_order_seq_cst);

    if (t <= b) {
        JobNode* job = buffer_[static_cast<size_t>(b) & kMask].load(std::memory_order_acquire);
        if (t == b) {
            if (!top_.compare_exchange_strong(t, t + 1,
                                              std::memory_order_seq_cst,
                                              std::memory_order_relaxed)) {
                job = nullptr;
            }
            bottom_.store(b + 1, std::memory_order_relaxed);
        }
        return job;
    }
    bottom_.store(b + 1, std::memory_order_relaxed);
    return nullptr;
}

JobSystem::JobNode* JobSystem::WorkStealingDeque::steal() noexcept {
    int64_t t = top_.load(std::memory_order_seq_cst);
    const int64_t b = bottom_.load(std::memory_order_seq_cst);
    if (t < b) {
        JobNode* job = buffer_[static_cast<size_t>(t) & kMask].load(std::memory_order_acquire);
        if (!top_.compare_exchange_strong(t, t + 1,
                                          std::memory_order_seq_cst,
                                          std::memory_order_relaxed)) {
            return nullptr;
        }
        return job;
    }
    return nullptr;
}

JobSystem::JobSystem(uint32_t worker_count) {
    uint32_t count = worker_count;
    if (count == 0) {
        const uint32_t hw = std::thread::hardware_concurrency();
        count = hw > 1u ? (hw - 1u) : 1u;
    }

    deques_.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        deques_.push_back(std::make_unique<WorkStealingDeque>());
    }

    workers_.reserve(count);
    try {
        for (uint32_t i = 0; i < count; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    } catch (...) {
        shutdown_workers();
        throw;
    }
}

void JobSystem::shutdown_workers() noexcept {
    {
        std::scoped_lock lock(queue_mutex_);
        stop_.store(true, std::memory_order_release);
    }
    cv_.notify_all();
    for (std::thread& w : workers_) {
        if (w.joinable()) {
            w.join();
        }
    }
    workers_.clear();
}

JobSystem::~JobSystem() {
    if (alive_token_) {
        alive_token_->store(false, std::memory_order_release);
    }
    shutdown_workers();

    // Drain any residual jobs
    while (true) {
        JobNode* job = nullptr;
        {
            std::scoped_lock lock(queue_mutex_);
            if (!global_queue_.empty()) {
                job = global_queue_.front();
                global_queue_.pop_front();
            }
        }
        if (!job) {
            for (auto& dq : deques_) {
                job = dq->pop();
                if (job) {
                    break;
                }
            }
        }
        if (!job) {
            break;
        }
        execute_job(job);
    }

    deques_.clear();
}

void JobSystem::execute_job(JobNode* node) {
    if (node && node->run_and_destroy) {
        STRATUM_PROFILE_CAT("JobSystem::Task", "jobs");
        node->run_and_destroy(node);
    }
}

void JobSystem::wake_one() {
    if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
        std::scoped_lock lock(queue_mutex_);
        cv_.notify_one();
    }
}

void JobSystem::wake_all() {
    if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
        std::scoped_lock lock(queue_mutex_);
        cv_.notify_all();
    }
}

void JobSystem::enqueue_node(JobNode* node, bool notify) {
    if (workers_.empty()) {
        execute_job(node);
        return;
    }

    bool pushed_local = false;
    if (t_job_system == this && t_worker_index < deques_.size()) {
        pushed_local = deques_[t_worker_index]->push(node);
    }

    if (!pushed_local) {
        std::scoped_lock lock(queue_mutex_);
        global_queue_.push_back(node);
    }

    work_seq_.fetch_add(1, std::memory_order_seq_cst);
    if (notify) {
        wake_one();
    }
}

JobSystem::JobNode* JobSystem::try_acquire_job(uint32_t worker_idx) {
    const uint32_t num_workers = static_cast<uint32_t>(deques_.size());

    if (worker_idx < num_workers) {
        if (JobNode* job = deques_[worker_idx]->pop()) {
            return job;
        }
    }

    {
        std::scoped_lock lock(queue_mutex_);
        if (!global_queue_.empty()) {
            JobNode* job = global_queue_.front();
            global_queue_.pop_front();
            return job;
        }
    }

    const uint32_t start = (worker_idx < num_workers) ? (worker_idx + 1u) : 0u;
    for (uint32_t offset = 0; offset < num_workers; ++offset) {
        const uint32_t idx = (start + offset) % num_workers;
        if (idx == worker_idx) {
            continue;
        }
        if (JobNode* job = deques_[idx]->steal()) {
            return job;
        }
    }
    return nullptr;
}

void JobSystem::worker_loop(uint32_t worker_idx) {
    t_job_system = this;
    t_worker_index = worker_idx;
    core::Profiler::set_thread_name("JobWorker-" + std::to_string(worker_idx));

    while (!stop_.load(std::memory_order_acquire)) {
        const uint64_t seq = work_seq_.load(std::memory_order_seq_cst);
        if (JobNode* job = try_acquire_job(worker_idx)) {
            execute_job(job);
            continue;
        }

        std::unique_lock<std::mutex> lock(queue_mutex_);
        if (stop_.load(std::memory_order_acquire)) {
            break;
        }
        sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
        if (global_queue_.empty() &&
            work_seq_.load(std::memory_order_seq_cst) == seq &&
            !stop_.load(std::memory_order_acquire)) {
            cv_.wait(lock, [&]() {
                return stop_.load(std::memory_order_acquire) ||
                       !global_queue_.empty() ||
                       work_seq_.load(std::memory_order_acquire) != seq;
            });
        }
        sleeping_workers_.fetch_sub(1, std::memory_order_acq_rel);
    }

    t_job_system = nullptr;
    t_worker_index = UINT32_MAX;
}

void JobSystem::wait(const JobHandle& handle) {
    if (!handle.counter) {
        return;
    }

    const uint32_t self_idx = (t_job_system == this) ? t_worker_index : UINT32_MAX;
    while (handle.counter->load(std::memory_order_acquire) > 0) {
        if (JobNode* job = try_acquire_job(self_idx)) {
            execute_job(job);
        } else {
            std::this_thread::yield();
        }
    }
}

} // namespace stratum
