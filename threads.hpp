#pragma once

#include <cstddef>
#include <functional>

// How many threads parallel_for uses, counting the one that calls it.
// Call it before any work starts. The default is one per CPU core.
void set_num_threads(size_t n);

// Split the range [0, n) into chunks and run fn(start, end) on each one, spread over
// all the threads. Returns once everything is done. Only call it from one thread.
void parallel_for(size_t n, size_t chunk, const std::function<void(size_t, size_t)>& fn);
