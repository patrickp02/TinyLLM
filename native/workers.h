#pragma once
#include <atomic>
#include <array>
#include <thread>

// Persistent, fixed-size team. The calling thread handles stripe zero.
// Sleep between jobs so interactive chat consumes no cores while waiting for input.
class Workers {
    struct alignas(64) Slot {
        std::atomic<int> state{0}; // 0 idle, 1 work, 2 shutdown
        std::thread thread;
    };
    std::array<Slot, 4> slots;
    int count;
    void* work = nullptr;
    void (*invoke)(void*, int) = nullptr;

    void worker(int index) {
        auto& state = slots[index].state;
        for (;;) {
            state.wait(0);
            if (state.load() == 2) return;
            invoke(work, index);
            state.store(0);
            state.notify_one();
        }
    }
    void stop() {
        for (auto& slot : slots) {
            if (!slot.thread.joinable()) continue;
            slot.state.store(2);
            slot.state.notify_one();
            slot.thread.join();
        }
    }

public:
    explicit Workers(int size) : count(size) {
        try {
            for (int i = 1; i < count; ++i) slots[i].thread = std::thread(&Workers::worker, this, i);
        } catch (...) {
            stop();
            throw;
        }
    }
    ~Workers() { stop(); }

    template<typename Task>
    void run(int tiles, Task task) {
        if (count == 1) {
            task(0, tiles);
            return;
        }
        auto stripe = [&](int i) { task(tiles*i/count, tiles*(i+1)/count); };
        work = &stripe;
        invoke = [](void* job, int i) { (*static_cast<decltype(stripe)*>(job))(i); };
        for (int i = 1; i < count; ++i) {
            slots[i].state.store(1);
            slots[i].state.notify_one();
        }
        stripe(0);
        for (int i = 1; i < count; ++i) slots[i].state.wait(1);
    }
};
