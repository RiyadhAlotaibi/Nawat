// Nawat - a from-scratch LLM inference engine
// Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
// Licensed under the MIT License. See LICENSE in the project root.
//
// A small fork-join pool. parallel_for splits [0, n) into chunks that the
// calling thread and the workers grab from a shared atomic counter. Workers
// spin briefly between jobs (a forward pass issues hundreds of short jobs per
// token) before falling back to sleeping on a condition variable.

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace nawat {

class ThreadPool {
 public:
  // fn(begin, end, thread_index); thread_index is in [0, size()).
  using Task = std::function<void(int, int, int)>;

  explicit ThreadPool(int n_threads);
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  int size() const { return n_threads_; }
  void parallel_for(int n, int grain, const Task& fn);

 private:
  void worker_main(int index);
  void run_chunks(int index);

  int n_threads_;
  std::vector<std::thread> workers_;

  const Task* task_ = nullptr;
  int n_ = 0;
  int grain_ = 1;
  std::atomic<int> next_{0};
  std::atomic<int> pending_{0};
  std::atomic<uint64_t> generation_{0};
  std::atomic<bool> stop_{false};

  std::mutex mu_;
  std::condition_variable cv_;
  std::mutex done_mu_;
  std::condition_variable done_cv_;
};

}  // namespace nawat
