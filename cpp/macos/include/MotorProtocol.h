#pragma once
// Source-compatible reimplementation of Unitree r1-7a_sdk MotorProtocol for macOS.
//
// The official SDK only ships closed Linux .so builds of libmotor_controller. This
// header keeps the exact public API of
//   third_party/r1-7a_sdk/thirdparty/motor_controller/include/MotorProtocol.h
// so cpp/r1_bus.hpp and cpp/bindings.cpp compile unchanged. The wire format is the
// public "HG" motor protocol (third_party/dex1_1_service/include/unitreeMotor/include/
// motor_msg_HG.h); scaling constants, clamps and rounding were recovered from the
// official library and are checked byte-for-byte by cpp/macos/golden/run_golden.sh.
//
// Differences from upstream (see cpp/macos/README.md): the private `M_PI` constant is
// renamed (it collides with the <math.h> macro on macOS); a speed that overflows the
// int16 wire field (|dq| > 100 rad/s on ratio-32 joints) saturates where upstream wraps;
// a position that overflows int32 saturates like upstream's aarch64 build (its x86 build
// yields INT32_MIN). The MotorController class is not provided.

#include "motor_controller_export.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct MOTOR_CONTROLLER_API MotorFeedback
{
    uint8_t motor_id;     // 0-14
    uint8_t mode;         // 0: stop, 1: FOC
    uint8_t timeout;      // 0: ok, 1: host timeout tripped
    int8_t temp_driver;   // degC
    uint8_t temp_winding; // degC
    float voltage;        // V
    float torque;         // Nm (output side)
    float speed;          // rad/s (output side)
    float position;       // rad (output side)
    uint32_t error_code;
    uint8_t warning_code;
};

class MOTOR_CONTROLLER_API MotorProtocol
{
public:
    MotorProtocol();
    ~MotorProtocol() = default;

    std::vector<uint8_t> buildControlPacket(
        uint8_t motor_id,
        uint8_t mode,
        bool timeout,
        float torque,
        float speed,
        float position,
        float kp,
        float kd);
    std::vector<uint8_t> buildClearPacket(uint8_t motor_id);
    std::vector<uint8_t> buildResetPacket(uint8_t motor_id);

    std::shared_ptr<MotorFeedback> parseFeedbackPacket(const std::vector<uint8_t> &data);

    static std::string getErrorDescription(uint32_t error_code);
    static std::string getWarningDescription(uint8_t warning_code);

    // Rotor -> output reduction: id 0-1: 32; 2-4: 38/3; 5-6: 16; others 38/3.
    static double gearRatio(uint8_t motor_id);

private:
    uint32_t calculateCRC32(const uint8_t *data, size_t len);
    static float clamp(float value, float min_val, float max_val);
    static int16_t clampToInt16(int32_t value);
    static int32_t clampToInt32(int64_t value);

    static constexpr double kPi = 3.14159265358979323846;
    static constexpr double kDefaultRatio = 38.0 / 3.0;
    static const uint32_t CRC32_TABLE[256];
};
