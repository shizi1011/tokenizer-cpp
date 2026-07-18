#pragma once

#include <condition_variable>
#include <functional>
#include <future>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

class ThreadPool {
public:
  explicit ThreadPool(size_t num_threads) : stop(false) {
    workers.reserve(num_threads);

    for (size_t i = 0; i < num_threads; ++i) {
      workers.emplace_back([this] {
        while (true) {
          std::function<void()> task;

          {
            std::unique_lock<std::mutex> lock(queue_mutex);

            condition.wait(lock, [this] { return stop || !tasks.empty(); });

            if (stop && tasks.empty())
              return;

            task = std::move(tasks.front());
            tasks.pop();
          }

          task();
        }
      });
    }
  }

  ~ThreadPool() {
    {
      std::unique_lock<std::mutex> lock(queue_mutex);
      stop = true;
    }

    condition.notify_all();

    for (auto &worker : workers)
      worker.join();
  }

  template <class F>
  auto enqueue(F &&f) -> std::future<typename std::invoke_result<F>::type> {
    using ReturnType = typename std::invoke_result<F>::type;

    auto task =
        std::make_shared<std::packaged_task<ReturnType()>>(std::forward<F>(f));

    std::future<ReturnType> result = task->get_future();

    {
      std::unique_lock<std::mutex> lock(queue_mutex);

      tasks.emplace([task]() { (*task)(); });
    }

    condition.notify_one();

    return result;
  }

private:
  std::vector<std::thread> workers;

  std::queue<std::function<void()>> tasks;

  std::mutex queue_mutex;
  std::condition_variable condition;

  bool stop;
};
