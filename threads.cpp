#include "threads.hpp"

#include <algorithm>
#include <atomic>
#include <memory>
#include <thread>
#include <vector>

// Starting a thread takes about as long as a small matmul, so the threads are started
// once and wait for work between jobs.
class ThreadPool {
private:
    std::vector<std::thread> workers;

    // the current job. only read these after claiming a chunk: the job can't finish,
    // and so can't be replaced by the next one, until that chunk is done
    const std::function<void(size_t, size_t)>* job = nullptr;
    size_t job_size = 0;
    size_t job_chunk = 1;
    size_t num_chunks = 0;

    std::atomic<size_t> unclaimed{0};     // chunks nobody has taken yet
    std::atomic<size_t> unfinished{0};    // chunks that aren't done yet
    std::atomic<unsigned> job_id{0};      // goes up by one to announce a new job
    std::atomic<bool> stopping{false};

    // take chunks until there are none left. faster cores end up taking more of them
    void run_chunks() {
        size_t left = unclaimed.load();
        while (left > 0) {
            // claim one, unless another thread changed the count first (then left is
            // updated and we try again)
            if (!unclaimed.compare_exchange_weak(left, left - 1)) continue;

            const size_t start = (num_chunks - left) * job_chunk;
            (*job)(start, std::min(start + job_chunk, job_size));
            unfinished.fetch_sub(1);

            left = unclaimed.load();
        }
    }

    void worker_loop() {
        while (true) {
            const unsigned seen = job_id.load();
            if (stopping) return;
            run_chunks();

            // the next job usually comes within microseconds, so check for a while
            // before going to sleep, because waking up is slow
            for (int i = 0; i < 2000 && job_id.load() == seen; ++i) std::this_thread::yield();
            job_id.wait(seen);
        }
    }

public:
    explicit ThreadPool(size_t num_threads) {
        for (size_t i = 1; i < num_threads; ++i) workers.emplace_back([this] { worker_loop(); });
    }

    ~ThreadPool() {
        stopping = true;
        job_id.fetch_add(1);
        job_id.notify_all();
        for (std::thread& worker : workers) worker.join();
    }

    void run(size_t n, size_t chunk, const std::function<void(size_t, size_t)>& fn) {
        job = &fn;
        job_size = n;
        job_chunk = chunk;
        num_chunks = (n + chunk - 1) / chunk;
        unfinished = num_chunks;
        unclaimed = num_chunks;    // last, because workers can start as soon as this is set

        job_id.fetch_add(1);
        job_id.notify_all();

        run_chunks();    // the calling thread works too

        // wait for the work, not the workers: one that woke up late or got paused by
        // the OS without a chunk doesn't hold anything up
        while (unfinished.load() > 0) std::this_thread::yield();
    }
};

static size_t num_threads = std::max(1u, std::thread::hardware_concurrency());
static std::unique_ptr<ThreadPool> pool;

void set_num_threads(size_t n) {
    num_threads = std::max<size_t>(1, n);
    pool.reset();
}

void parallel_for(size_t n, size_t chunk, const std::function<void(size_t, size_t)>& fn) {
    if (num_threads == 1) {
        if (n > 0) fn(0, n);
        return;
    }
    if (!pool) pool = std::make_unique<ThreadPool>(num_threads);
    pool->run(n, chunk, fn);
}
