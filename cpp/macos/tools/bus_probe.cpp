// Read-only bus diagnostic for the macOS SerialPort/MotorProtocol port.
// Sends ONLY mode=0 (stop) frames to motor IDs 0..7, the same way r1_bus.hpp does, and
// measures how long it takes until every motor of that cycle has replied.
//
// usage: bus_probe <port> [cycles=300] [gap_us=200]
// Healthy result on macOS (FT232H, 1 ms latency timer): ~99% complete cycles,
// all-8 round trip p50 ~3 ms / p99 ~6 ms.
#include "MotorProtocol.h"
#include "SerialPort.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <port> [cycles] [gap_us]\n", argv[0]);
        return 2;
    }
    const int cycles = argc > 2 ? std::atoi(argv[2]) : 300;
    const int gap_us = argc > 3 ? std::atoi(argv[3]) : 200;

    SerialPort sp;
    MotorProtocol tx, rx;
    if (!sp.open(argv[1], 6000000, 0.05)) {
        return 1;
    }
    std::atomic<uint32_t> seen_mask{0};
    std::atomic<int> crc_bad{0};
    sp.startAsyncRead([&](const std::vector<uint8_t>& f) {
        auto fb = rx.parseFeedbackPacket(f);
        if (!fb) {
            ++crc_bad;
        } else if (fb->motor_id < 8) {
            seen_mask |= (1u << fb->motor_id);
        }
    });

    std::vector<double> rtt_ms;
    std::vector<int> missing_per_id(8, 0);
    int incomplete = 0;
    for (int c = 0; c < cycles; ++c) {
        seen_mask = 0;
        const auto t0 = Clock::now();
        for (uint8_t id = 0; id < 8; ++id) {
            sp.write(tx.buildControlPacket(id, 0, false, 0, 0, 0, 0, 0));
            std::this_thread::sleep_for(std::chrono::microseconds(gap_us));
        }
        const auto deadline = t0 + std::chrono::milliseconds(50);
        while (seen_mask.load() != 0xFFu && Clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        const uint32_t m = seen_mask.load();
        if (m == 0xFFu) {
            rtt_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        } else {
            ++incomplete;
            for (int i = 0; i < 8; ++i) {
                missing_per_id[i] += !(m & (1u << i));
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    sp.stopAsyncRead();
    sp.close();

    std::sort(rtt_ms.begin(), rtt_ms.end());
    auto pct = [&](double p) { return rtt_ms.empty() ? -1.0 : rtt_ms[size_t(p * (rtt_ms.size() - 1))]; };
    std::printf("cycles=%d gap=%dus complete=%zu incomplete=%d crc_bad=%d\n", cycles, gap_us, rtt_ms.size(),
                incomplete, crc_bad.load());
    std::printf("all-8 round trip ms: p50 %.2f p90 %.2f p99 %.2f max %.2f\n", pct(.5), pct(.9), pct(.99),
                rtt_ms.empty() ? -1.0 : rtt_ms.back());
    std::printf("missing per id (in incomplete cycles):");
    for (int v : missing_per_id) std::printf(" %d", v);
    std::printf("\n");
    return 0;
}
