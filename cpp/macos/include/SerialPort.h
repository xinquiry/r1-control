#pragma once
// Source-compatible reimplementation of Unitree r1-7a_sdk SerialPort for macOS.
//
// Opens /dev/cu.* FTDI ports at non-standard baud rates (6 Mbaud) via IOSSIOSPEED,
// requests 1 ms receive latency via IOSSDATALAT, and splits the receive stream into
// 26-byte feedback frames (header 0xFC 0xEE) delivered to the async callback.

#include "motor_controller_export.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

class MOTOR_CONTROLLER_API SerialPort {
public:
    using DataReceivedCallback = std::function<void(const std::vector<uint8_t>&)>;

    SerialPort();
    ~SerialPort();

    bool open(const std::string& port, int baudrate, double timeout = 0.1);
    void close();
    bool isOpen() const;
    void write(const std::vector<uint8_t>& data);
    std::vector<uint8_t> read(size_t size);
    void flush();

    void startAsyncRead(DataReceivedCallback callback);
    void stopAsyncRead();

    // macOS-only diagnostics (not in upstream API).
    uint64_t bytesReceived() const { return m_bytesReceived.load(); }
    uint64_t framesReceived() const { return m_framesReceived.load(); }

private:
    int m_fd;
    std::atomic<bool> m_isOpen;
    std::atomic<bool> m_running;
    std::thread m_readThread;
    DataReceivedCallback m_callback;
    double m_timeoutSec;

    std::mutex m_writeMutex;
    std::mutex m_bufferMutex;
    std::vector<uint8_t> m_buffer;

    std::atomic<uint64_t> m_bytesReceived{0};
    std::atomic<uint64_t> m_framesReceived{0};

    bool configurePort(int baudrate, double timeout);
    void readThreadFunc();
    bool readAvailableData();
    void processBuffer();
};
