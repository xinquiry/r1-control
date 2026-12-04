// macOS reimplementation of Unitree r1-7a_sdk SerialPort (see include/SerialPort.h).

#include "SerialPort.h"

#include <IOKit/serial/ioss.h>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <sys/ioctl.h>
#include <sys/select.h>
#include <termios.h>
#include <unistd.h>

namespace {

constexpr size_t kFrameSize = 26;
constexpr uint8_t kHead0 = 0xFC;
constexpr uint8_t kHead1 = 0xEE;
constexpr size_t kMaxBuffer = 4096;

}  // namespace

SerialPort::SerialPort() : m_fd(-1), m_isOpen(false), m_running(false), m_timeoutSec(0.1) {}

SerialPort::~SerialPort() {
    stopAsyncRead();
    close();
}

bool SerialPort::open(const std::string& port, int baudrate, double timeout) {
    if (m_isOpen) {
        close();
    }
    // O_NONBLOCK so open() never waits for DCD; cleared again in configurePort().
    m_fd = ::open(port.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (m_fd < 0) {
        std::cerr << "[SerialPort] open(" << port << ") failed: " << std::strerror(errno) << std::endl;
        return false;
    }
    if (ioctl(m_fd, TIOCEXCL) == -1) {
        std::cerr << "[SerialPort] TIOCEXCL failed: " << std::strerror(errno) << std::endl;
    }
    if (!configurePort(baudrate, timeout)) {
        ::close(m_fd);
        m_fd = -1;
        return false;
    }
    m_timeoutSec = timeout;
    {
        std::lock_guard<std::mutex> lock(m_bufferMutex);
        m_buffer.clear();
    }
    m_isOpen = true;
    return true;
}

bool SerialPort::configurePort(int baudrate, double timeout) {
    (void)timeout;  // reads are select()-driven, not VMIN/VTIME-driven.
    if (fcntl(m_fd, F_SETFL, 0) == -1) {
        std::cerr << "[SerialPort] clearing O_NONBLOCK failed: " << std::strerror(errno) << std::endl;
        return false;
    }
    struct termios tio;
    if (tcgetattr(m_fd, &tio) != 0) {
        std::cerr << "[SerialPort] tcgetattr failed: " << std::strerror(errno) << std::endl;
        return false;
    }
    cfmakeraw(&tio);
    tio.c_cflag |= (CLOCAL | CREAD);
    tio.c_cflag &= ~(CSTOPB | PARENB | CRTSCTS | CSIZE);
    tio.c_cflag |= CS8;
    tio.c_iflag &= ~(IXON | IXOFF | IXANY);
    tio.c_cc[VMIN] = 0;
    tio.c_cc[VTIME] = 0;
    // A standard placeholder speed first; the real (non-POSIX) rate is set below.
    cfsetispeed(&tio, B115200);
    cfsetospeed(&tio, B115200);
    if (tcsetattr(m_fd, TCSANOW, &tio) != 0) {
        std::cerr << "[SerialPort] tcsetattr failed: " << std::strerror(errno) << std::endl;
        return false;
    }
    speed_t speed = static_cast<speed_t>(baudrate);
    if (ioctl(m_fd, IOSSIOSPEED, &speed) == -1) {
        std::cerr << "[SerialPort] IOSSIOSPEED(" << baudrate << ") failed: " << std::strerror(errno)
                  << std::endl;
        return false;
    }
    // FTDI latency timer. AppleUSBFTDI maps IOSSDATALAT onto the chip's latency timer in
    // *milliseconds* (despite the header saying microseconds): 1 -> ~1 ms round trip,
    // 50 -> ~40 ms, 0 -> data never flushed, default -> replies held until the next TX.
    // 1 ms matches what upstream gets on Linux via ASYNC_LOW_LATENCY (TIOCSSERIAL).
    unsigned long latency = 1;
    if (ioctl(m_fd, IOSSDATALAT, &latency) == -1) {
        std::cerr << "[SerialPort] IOSSDATALAT failed (continuing): " << std::strerror(errno) << std::endl;
    }
    tcflush(m_fd, TCIOFLUSH);
    return true;
}

void SerialPort::close() {
    m_isOpen = false;
    stopAsyncRead();
    std::lock_guard<std::mutex> lock(m_writeMutex);
    if (m_fd >= 0) {
        tcdrain(m_fd);
        ::close(m_fd);
        m_fd = -1;
    }
}

bool SerialPort::isOpen() const { return m_isOpen; }

void SerialPort::write(const std::vector<uint8_t>& data) {
    if (!m_isOpen || data.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(m_writeMutex);
    if (!m_isOpen || m_fd < 0) {
        return;
    }
    size_t written = 0;
    while (written < data.size()) {
        const ssize_t n = ::write(m_fd, data.data() + written, data.size() - written);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN) {
                continue;
            }
            std::cerr << "[SerialPort] write failed: " << std::strerror(errno) << std::endl;
            return;
        }
        written += static_cast<size_t>(n);
    }
}

std::vector<uint8_t> SerialPort::read(size_t size) {
    std::vector<uint8_t> out;
    if (!m_isOpen || size == 0) {
        return out;
    }
    out.resize(size);
    size_t got = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(m_timeoutSec);
    while (got < size) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            break;
        }
        const auto remain_us = std::chrono::duration_cast<std::chrono::microseconds>(deadline - now).count();
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(m_fd, &rfds);
        struct timeval tv;
        tv.tv_sec = static_cast<long>(remain_us / 1000000);
        tv.tv_usec = static_cast<int>(remain_us % 1000000);
        const int r = select(m_fd + 1, &rfds, nullptr, nullptr, &tv);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) {
                continue;
            }
            break;
        }
        const ssize_t n = ::read(m_fd, out.data() + got, size - got);
        if (n > 0) {
            got += static_cast<size_t>(n);
        } else if (n < 0 && errno != EINTR && errno != EAGAIN) {
            break;
        }
    }
    out.resize(got);
    return out;
}

void SerialPort::flush() {
    if (m_fd >= 0) {
        tcflush(m_fd, TCIOFLUSH);
    }
    std::lock_guard<std::mutex> lock(m_bufferMutex);
    m_buffer.clear();
}

void SerialPort::startAsyncRead(DataReceivedCallback callback) {
    stopAsyncRead();
    if (!m_isOpen) {
        return;
    }
    m_callback = std::move(callback);
    m_running = true;
    m_readThread = std::thread(&SerialPort::readThreadFunc, this);
}

void SerialPort::stopAsyncRead() {
    m_running = false;
    if (m_readThread.joinable()) {
        m_readThread.join();
    }
}

void SerialPort::readThreadFunc() {
    while (m_running) {
        if (!readAvailableData()) {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    }
}

bool SerialPort::readAvailableData() {
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(m_fd, &rfds);
    struct timeval tv;
    tv.tv_sec = 0;
    tv.tv_usec = 10000;  // wake up periodically to observe m_running
    const int r = select(m_fd + 1, &rfds, nullptr, nullptr, &tv);
    if (r <= 0) {
        return r == 0;  // timeout is fine; error -> back off briefly
    }
    uint8_t tmp[1024];
    const ssize_t n = ::read(m_fd, tmp, sizeof(tmp));
    if (n <= 0) {
        return false;
    }
    m_bytesReceived += static_cast<uint64_t>(n);
    {
        std::lock_guard<std::mutex> lock(m_bufferMutex);
        m_buffer.insert(m_buffer.end(), tmp, tmp + n);
    }
    processBuffer();
    return true;
}

void SerialPort::processBuffer() {
    std::vector<std::vector<uint8_t>> frames;
    {
        std::lock_guard<std::mutex> lock(m_bufferMutex);
        size_t pos = 0;
        while (m_buffer.size() - pos >= kFrameSize) {
            if (m_buffer[pos] == kHead0 && m_buffer[pos + 1] == kHead1) {
                frames.emplace_back(m_buffer.begin() + pos, m_buffer.begin() + pos + kFrameSize);
                pos += kFrameSize;
            } else {
                ++pos;  // resync on the next byte; CRC is validated by MotorProtocol
            }
        }
        m_buffer.erase(m_buffer.begin(), m_buffer.begin() + pos);
        if (m_buffer.size() > kMaxBuffer) {
            m_buffer.erase(m_buffer.begin(), m_buffer.end() - kFrameSize);
        }
    }
    for (const auto& f : frames) {
        ++m_framesReceived;
        if (m_callback) {
            m_callback(f);
        }
    }
}
