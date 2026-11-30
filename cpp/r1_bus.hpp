#pragma once

#include "MotorProtocol.h"
#include "SerialPort.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace r1 {

constexpr int kArmJointCount = 7;
constexpr int kDefaultBaudrate = 6000000;
constexpr int kDefaultInterPacketUs = 200;

struct JointCalibration {
    float dir = 1.0f;
    float scale = 1.0f;
    float offset = 0.0f;
};

struct MotorCmd {
    float q = 0.0f;      // rad (URDF frame for arm, output rad for gripper)
    float dq = 0.0f;     // rad/s
    float tau = 0.0f;    // Nm
    float kp = 0.0f;     // Nm/rad
    float kd = 0.0f;     // Nm/(rad/s)
    uint8_t mode = 0;    // 0: stop, 1: FOC
    bool timeout = true; // host timeout flag
};

struct MotorState {
    uint8_t motor_id = 0;
    float q = 0.0f;
    float dq = 0.0f;
    float tau = 0.0f;
    uint8_t mode = 0;
    uint8_t timeout = 0;
    int temp_driver = 0;
    int temp_winding = 0;
    float voltage = 0.0f;
    uint32_t error_code = 0;
    uint8_t warning_code = 0;
    bool ready = false;
    int64_t stamp_ns = 0;
};

namespace detail {

inline float axisGain(const JointCalibration& c) {
    const float d = (std::fabs(c.dir) < 1e-6f) ? 1.0f : c.dir;
    const float s = (std::fabs(c.scale) < 1e-6f) ? 1.0f : std::fabs(c.scale);
    return d * s;
}

inline int64_t nowNs() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

}  // namespace detail

/**
 * Thin wrapper around Unitree's official SerialPort + MotorProtocol library.
 * Drives 7 arm joints (IDs 0..6, calibrated to URDF frame) and an optional
 * Dex1-1 gripper (ID 7, output-axis radians) on the same RS-485 bus.
 */
class NativeArmBus {
public:
    NativeArmBus() {
        for (int i = 0; i < kArmJointCount; ++i) {
            arm_ids_[i] = static_cast<uint8_t>(i);
            arm_states_[i].motor_id = static_cast<uint8_t>(i);
        }
        gripper_state_.motor_id = gripper_id_;
    }

    ~NativeArmBus() { close(); }

    NativeArmBus(const NativeArmBus&) = delete;
    NativeArmBus& operator=(const NativeArmBus&) = delete;

    void configureGripper(bool enabled, uint8_t motor_id = 7, double gear_ratio = 25.0) {
        std::lock_guard<std::mutex> lock(fb_mutex_);
        gripper_enabled_ = enabled;
        gripper_id_ = motor_id;
        gripper_gear_ratio_ = gear_ratio;
        gripper_state_ = MotorState{};
        gripper_state_.motor_id = motor_id;
    }

    bool loadCalibration(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) {
            return false;
        }
        std::array<JointCalibration, kArmJointCount> loaded{};
        std::array<bool, kArmJointCount> seen{};
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.empty() || line[0] == '#') {
                continue;
            }
            std::stringstream ss(line);
            int joint = -1;
            float a = 0.0f, b = 0.0f, c = 0.0f;
            if (!(ss >> joint >> a >> b)) {
                continue;
            }
            if (joint < 0 || joint >= kArmJointCount) {
                continue;
            }
            if (ss >> c) {
                loaded[joint] = JointCalibration{a, b, c};
            } else {
                loaded[joint] = JointCalibration{a, 1.0f, b};
            }
            seen[joint] = true;
        }
        for (bool ok : seen) {
            if (!ok) {
                return false;
            }
        }
        std::lock_guard<std::mutex> lock(fb_mutex_);
        calib_ = loaded;
        return true;
    }

    bool open(const std::string& port, const std::string& calib_path, int baudrate = kDefaultBaudrate) {
        close();
        if (!loadCalibration(calib_path)) {
            throw std::runtime_error("Failed to load joint calibration file: " + calib_path);
        }
        port_ = port;
        baudrate_ = baudrate;
        if (!serial_.open(port, baudrate, 0.05)) {
            return false;
        }
        {
            std::lock_guard<std::mutex> lock(fb_mutex_);
            for (int i = 0; i < kArmJointCount; ++i) {
                arm_states_[i] = MotorState{};
                arm_states_[i].motor_id = arm_ids_[i];
            }
            gripper_state_ = MotorState{};
            gripper_state_.motor_id = gripper_id_;
        }
        serial_.startAsyncRead([this](const std::vector<uint8_t>& packet) { onPacket(packet); });
        opened_ = true;
        return true;
    }

    void close() {
        if (!opened_) {
            return;
        }
        stopAll();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        serial_.stopAsyncRead();
        serial_.close();
        opened_ = false;
    }

    bool isOpen() const { return opened_; }

    void step(const std::array<MotorCmd, kArmJointCount>& arm_cmds,
              const std::optional<MotorCmd>& gripper_cmd = std::nullopt) {
        if (!opened_) {
            return;
        }
        std::lock_guard<std::mutex> tx_lock(tx_mutex_);
        for (int i = 0; i < kArmJointCount; ++i) {
            const auto& cmd = arm_cmds[i];
            const auto& cal = calib_[i];
            const float gain = detail::axisGain(cal);
            const uint8_t mode = (cmd.mode == 0) ? 0 : 1;
            const float mq = (mode == 1) ? ((cmd.q - cal.offset) / gain) : 0.0f;
            const float mdq = (mode == 1) ? (cmd.dq / gain) : 0.0f;
            const float mtau = (mode == 1) ? (cmd.tau / gain) : 0.0f;
            const float kp = (mode == 1) ? cmd.kp : 0.0f;
            const float kd = (mode == 1) ? cmd.kd : 0.0f;
            auto pkt = tx_protocol_.buildControlPacket(
                arm_ids_[i], mode, (mode == 1) ? cmd.timeout : false,
                mtau, mdq, mq, kp, kd);
            serial_.write(pkt);
            std::this_thread::sleep_for(std::chrono::microseconds(inter_packet_us_));
        }

        if (gripper_enabled_ && gripper_cmd.has_value()) {
            sendGripperCmdLocked(*gripper_cmd);
        }
    }

    void stopArm() {
        if (!opened_) {
            return;
        }
        std::lock_guard<std::mutex> tx_lock(tx_mutex_);
        for (int i = 0; i < kArmJointCount; ++i) {
            auto pkt = tx_protocol_.buildControlPacket(
                arm_ids_[i], 0, false, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
            serial_.write(pkt);
            std::this_thread::sleep_for(std::chrono::microseconds(inter_packet_us_));
        }
    }

    void stopGripper() {
        if (!opened_ || !gripper_enabled_) {
            return;
        }
        std::lock_guard<std::mutex> tx_lock(tx_mutex_);
        auto pkt = tx_protocol_.buildControlPacket(
            gripper_id_, 0, false, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
        serial_.write(pkt);
        std::this_thread::sleep_for(std::chrono::microseconds(inter_packet_us_));
    }

    void stopAll() {
        stopArm();
        stopGripper();
    }

    void clearFaults(bool include_gripper = true) {
        if (!opened_) {
            return;
        }
        std::lock_guard<std::mutex> tx_lock(tx_mutex_);
        for (int i = 0; i < kArmJointCount; ++i) {
            serial_.write(tx_protocol_.buildClearPacket(arm_ids_[i]));
            std::this_thread::sleep_for(std::chrono::microseconds(inter_packet_us_));
        }
        if (include_gripper && gripper_enabled_) {
            serial_.write(tx_protocol_.buildClearPacket(gripper_id_));
            std::this_thread::sleep_for(std::chrono::microseconds(inter_packet_us_));
        }
    }

    std::array<MotorState, kArmJointCount> armStates() const {
        std::lock_guard<std::mutex> lock(fb_mutex_);
        std::array<MotorState, kArmJointCount> out{};
        for (int i = 0; i < kArmJointCount; ++i) {
            out[i] = arm_states_[i];
            const auto& cal = calib_[i];
            const float gain = detail::axisGain(cal);
            out[i].q = gain * arm_states_[i].q + cal.offset;
            out[i].dq = gain * arm_states_[i].dq;
            out[i].tau = gain * arm_states_[i].tau;
        }
        return out;
    }

    MotorState gripperState() const {
        std::lock_guard<std::mutex> lock(fb_mutex_);
        MotorState out = gripper_state_;
        const double s = gripperScale();
        out.q = static_cast<float>(gripper_state_.q / s);
        out.dq = static_cast<float>(gripper_state_.dq / s);
        out.tau = static_cast<float>(gripper_state_.tau * s);
        return out;
    }

    bool allArmReady() const {
        std::lock_guard<std::mutex> lock(fb_mutex_);
        for (const auto& st : arm_states_) {
            if (!st.ready) {
                return false;
            }
        }
        return true;
    }

    bool gripperReady() const {
        std::lock_guard<std::mutex> lock(fb_mutex_);
        return gripper_state_.ready;
    }

    static double motorGearRatio(uint8_t motor_id) {
        return MotorProtocol::gearRatio(motor_id);
    }

    static std::string errorDescription(uint32_t code) {
        return MotorProtocol::getErrorDescription(code);
    }

private:
    // Ratio factor converting Dex1 output-axis quantities to MotorProtocol's default ratio.
    double gripperScale() const {
        return gripper_gear_ratio_ / MotorProtocol::gearRatio(gripper_id_);
    }

    void sendGripperCmdLocked(const MotorCmd& cmd) {
        const uint8_t mode = (cmd.mode == 0) ? 0 : 1;
        const double s = gripperScale();
        const float q_arg = (mode == 1) ? static_cast<float>(cmd.q * s) : 0.0f;
        const float dq_arg = (mode == 1) ? static_cast<float>(cmd.dq * s) : 0.0f;
        const float tau_arg = (mode == 1) ? static_cast<float>(cmd.tau / s) : 0.0f;
        const float kp_arg = (mode == 1) ? static_cast<float>(cmd.kp / (s * s)) : 0.0f;
        const float kd_arg = (mode == 1) ? static_cast<float>(cmd.kd / (s * s)) : 0.0f;
        auto pkt = tx_protocol_.buildControlPacket(
            gripper_id_, mode, (mode == 1) ? cmd.timeout : false,
            tau_arg, dq_arg, q_arg, kp_arg, kd_arg);
        serial_.write(pkt);
        std::this_thread::sleep_for(std::chrono::microseconds(inter_packet_us_));
    }

    void onPacket(const std::vector<uint8_t>& data) {
        auto fb = rx_protocol_.parseFeedbackPacket(data);
        if (!fb) {
            return;
        }
        const int64_t ts = detail::nowNs();
        std::lock_guard<std::mutex> lock(fb_mutex_);
        for (int i = 0; i < kArmJointCount; ++i) {
            if (arm_ids_[i] == fb->motor_id) {
                fillState(arm_states_[i], *fb, ts);
                return;
            }
        }
        if (gripper_enabled_ && fb->motor_id == gripper_id_) {
            fillState(gripper_state_, *fb, ts);
        }
    }

    static void fillState(MotorState& dst, const MotorFeedback& fb, int64_t ts) {
        dst.motor_id = fb.motor_id;
        dst.q = fb.position;
        dst.dq = fb.speed;
        dst.tau = fb.torque;
        dst.mode = fb.mode;
        dst.timeout = fb.timeout;
        dst.temp_driver = static_cast<int>(fb.temp_driver);
        dst.temp_winding = static_cast<int>(fb.temp_winding);
        dst.voltage = fb.voltage;
        dst.error_code = fb.error_code;
        dst.warning_code = fb.warning_code;
        dst.ready = true;
        dst.stamp_ns = ts;
    }

    SerialPort serial_;
    MotorProtocol tx_protocol_;
    MotorProtocol rx_protocol_;
    std::array<uint8_t, kArmJointCount> arm_ids_{};
    std::array<JointCalibration, kArmJointCount> calib_{};
    bool gripper_enabled_ = true;
    uint8_t gripper_id_ = 7;
    double gripper_gear_ratio_ = 25.0;
    int inter_packet_us_ = kDefaultInterPacketUs;

    mutable std::mutex fb_mutex_;
    std::mutex tx_mutex_;
    std::array<MotorState, kArmJointCount> arm_states_{};
    MotorState gripper_state_{};
    bool opened_ = false;
    std::string port_;
    int baudrate_ = kDefaultBaudrate;
};

}  // namespace r1
