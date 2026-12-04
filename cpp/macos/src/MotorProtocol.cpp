// macOS reimplementation of Unitree r1-7a_sdk MotorProtocol (see include/MotorProtocol.h).
//
// Control packet (20 B, host -> motor):
//   [0..1] 0xFE 0xEE  [2] id:4 | mode:3 | timeout:1  [3] 0
//   [4..5]  int16 torque  = round(2560 * tau / ratio)
//   [6..7]  int16 speed   = round(64 * (dq * ratio) / pi / 2)
//   [8..11] int32 pos     = round(32768 * (q * ratio) / pi / 2)
//   [12..13] u16 k_pos    = round(12800 * kp / ratio^2)
//   [14..15] u16 k_spd    = round(51200 * kd / ratio^2)
//   [16..19] CRC32 (poly 0x04C11DB7, MSB-first, 32-bit LE words) over bytes 0..15
// Feedback packet (26 B, motor -> host):
//   [0..1] 0xFC 0xEE  [2] id:4 | mode:3 | timeout:1  [3] int8 temp_driver
//   [4] u8 temp_winding  [5] u8 voltage*2  [6..7] int16 tau*2560/ratio
//   [8..9] int16 rotor speed (64 per pi rad/s)  [10..13] int32 rotor pos (32768 per 2pi)
//   [14..17] u32 error  [18..19] u16 (warning = >>13)  [20..21] reserved
//   [22..25] CRC32 over bytes 2..21

#include "MotorProtocol.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>

namespace {

// Clamp limits recovered from the official library (float32 exact).
constexpr float kKpMax = 0x1.9ab9aap+8f;    // 410.72525
constexpr float kKdMax = 0x1.9ab9aap+6f;    // 102.68131
constexpr float kTorMax = 0x1.4441bcp+7f;   // 162.12839
constexpr float kTorMin = -0x1.444444p+7f;  // -162.13333
constexpr float kSpdMax = 0x1.fbee30p+7f;   // 253.96521
constexpr float kSpdMin = -0x1.fbf228p+7f;  // -253.97296
constexpr float kPosMax = 0x1.fbf228p+14f;  // 32508.539
constexpr float kPosMin = -0x1.fbf228p+14f;

int32_t saturateToInt32(double v) {
    if (std::isnan(v)) {
        return 0;
    }
    if (v >= 2147483647.0) {
        return std::numeric_limits<int32_t>::max();
    }
    if (v <= -2147483648.0) {
        return std::numeric_limits<int32_t>::min();
    }
    return static_cast<int32_t>(v);
}

uint16_t saturateToUint16(int32_t v) {
    return static_cast<uint16_t>(std::min<int32_t>(std::max<int32_t>(v, 0), 0xFFFF));
}

template <typename T>
void putLE(std::vector<uint8_t>& pkt, size_t offset, T value) {
    std::memcpy(pkt.data() + offset, &value, sizeof(T));  // macOS arm64/x86_64 are LE
}

template <typename T>
T getLE(const std::vector<uint8_t>& pkt, size_t offset) {
    T value;
    std::memcpy(&value, pkt.data() + offset, sizeof(T));
    return value;
}

uint8_t statusByte(uint8_t id, uint8_t mode, uint8_t timeout) {
    return static_cast<uint8_t>((id & 0x0F) | ((mode << 4) & 0x70) | ((timeout & 0x01) << 7));
}

}  // namespace

const uint32_t MotorProtocol::CRC32_TABLE[256] = {
    0x00000000u, 0x04C11DB7u, 0x09823B6Eu, 0x0D4326D9u, 0x130476DCu, 0x17C56B6Bu,
    0x1A864DB2u, 0x1E475005u, 0x2608EDB8u, 0x22C9F00Fu, 0x2F8AD6D6u, 0x2B4BCB61u,
    0x350C9B64u, 0x31CD86D3u, 0x3C8EA00Au, 0x384FBDBDu, 0x4C11DB70u, 0x48D0C6C7u,
    0x4593E01Eu, 0x4152FDA9u, 0x5F15ADACu, 0x5BD4B01Bu, 0x569796C2u, 0x52568B75u,
    0x6A1936C8u, 0x6ED82B7Fu, 0x639B0DA6u, 0x675A1011u, 0x791D4014u, 0x7DDC5DA3u,
    0x709F7B7Au, 0x745E66CDu, 0x9823B6E0u, 0x9CE2AB57u, 0x91A18D8Eu, 0x95609039u,
    0x8B27C03Cu, 0x8FE6DD8Bu, 0x82A5FB52u, 0x8664E6E5u, 0xBE2B5B58u, 0xBAEA46EFu,
    0xB7A96036u, 0xB3687D81u, 0xAD2F2D84u, 0xA9EE3033u, 0xA4AD16EAu, 0xA06C0B5Du,
    0xD4326D90u, 0xD0F37027u, 0xDDB056FEu, 0xD9714B49u, 0xC7361B4Cu, 0xC3F706FBu,
    0xCEB42022u, 0xCA753D95u, 0xF23A8028u, 0xF6FB9D9Fu, 0xFBB8BB46u, 0xFF79A6F1u,
    0xE13EF6F4u, 0xE5FFEB43u, 0xE8BCCD9Au, 0xEC7DD02Du, 0x34867077u, 0x30476DC0u,
    0x3D044B19u, 0x39C556AEu, 0x278206ABu, 0x23431B1Cu, 0x2E003DC5u, 0x2AC12072u,
    0x128E9DCFu, 0x164F8078u, 0x1B0CA6A1u, 0x1FCDBB16u, 0x018AEB13u, 0x054BF6A4u,
    0x0808D07Du, 0x0CC9CDCAu, 0x7897AB07u, 0x7C56B6B0u, 0x71159069u, 0x75D48DDEu,
    0x6B93DDDBu, 0x6F52C06Cu, 0x6211E6B5u, 0x66D0FB02u, 0x5E9F46BFu, 0x5A5E5B08u,
    0x571D7DD1u, 0x53DC6066u, 0x4D9B3063u, 0x495A2DD4u, 0x44190B0Du, 0x40D816BAu,
    0xACA5C697u, 0xA864DB20u, 0xA527FDF9u, 0xA1E6E04Eu, 0xBFA1B04Bu, 0xBB60ADFCu,
    0xB6238B25u, 0xB2E29692u, 0x8AAD2B2Fu, 0x8E6C3698u, 0x832F1041u, 0x87EE0DF6u,
    0x99A95DF3u, 0x9D684044u, 0x902B669Du, 0x94EA7B2Au, 0xE0B41DE7u, 0xE4750050u,
    0xE9362689u, 0xEDF73B3Eu, 0xF3B06B3Bu, 0xF771768Cu, 0xFA325055u, 0xFEF34DE2u,
    0xC6BCF05Fu, 0xC27DEDE8u, 0xCF3ECB31u, 0xCBFFD686u, 0xD5B88683u, 0xD1799B34u,
    0xDC3ABDEDu, 0xD8FBA05Au, 0x690CE0EEu, 0x6DCDFD59u, 0x608EDB80u, 0x644FC637u,
    0x7A089632u, 0x7EC98B85u, 0x738AAD5Cu, 0x774BB0EBu, 0x4F040D56u, 0x4BC510E1u,
    0x46863638u, 0x42472B8Fu, 0x5C007B8Au, 0x58C1663Du, 0x558240E4u, 0x51435D53u,
    0x251D3B9Eu, 0x21DC2629u, 0x2C9F00F0u, 0x285E1D47u, 0x36194D42u, 0x32D850F5u,
    0x3F9B762Cu, 0x3B5A6B9Bu, 0x0315D626u, 0x07D4CB91u, 0x0A97ED48u, 0x0E56F0FFu,
    0x1011A0FAu, 0x14D0BD4Du, 0x19939B94u, 0x1D528623u, 0xF12F560Eu, 0xF5EE4BB9u,
    0xF8AD6D60u, 0xFC6C70D7u, 0xE22B20D2u, 0xE6EA3D65u, 0xEBA91BBCu, 0xEF68060Bu,
    0xD727BBB6u, 0xD3E6A601u, 0xDEA580D8u, 0xDA649D6Fu, 0xC423CD6Au, 0xC0E2D0DDu,
    0xCDA1F604u, 0xC960EBB3u, 0xBD3E8D7Eu, 0xB9FF90C9u, 0xB4BCB610u, 0xB07DABA7u,
    0xAE3AFBA2u, 0xAAFBE615u, 0xA7B8C0CCu, 0xA379DD7Bu, 0x9B3660C6u, 0x9FF77D71u,
    0x92B45BA8u, 0x9675461Fu, 0x8832161Au, 0x8CF30BADu, 0x81B02D74u, 0x857130C3u,
    0x5D8A9099u, 0x594B8D2Eu, 0x5408ABF7u, 0x50C9B640u, 0x4E8EE645u, 0x4A4FFBF2u,
    0x470CDD2Bu, 0x43CDC09Cu, 0x7B827D21u, 0x7F436096u, 0x7200464Fu, 0x76C15BF8u,
    0x68860BFDu, 0x6C47164Au, 0x61043093u, 0x65C52D24u, 0x119B4BE9u, 0x155A565Eu,
    0x18197087u, 0x1CD86D30u, 0x029F3D35u, 0x065E2082u, 0x0B1D065Bu, 0x0FDC1BECu,
    0x3793A651u, 0x3352BBE6u, 0x3E119D3Fu, 0x3AD08088u, 0x2497D08Du, 0x2056CD3Au,
    0x2D15EBE3u, 0x29D4F654u, 0xC5A92679u, 0xC1683BCEu, 0xCC2B1D17u, 0xC8EA00A0u,
    0xD6AD50A5u, 0xD26C4D12u, 0xDF2F6BCBu, 0xDBEE767Cu, 0xE3A1CBC1u, 0xE760D676u,
    0xEA23F0AFu, 0xEEE2ED18u, 0xF0A5BD1Du, 0xF464A0AAu, 0xF9278673u, 0xFDE69BC4u,
    0x89B8FD09u, 0x8D79E0BEu, 0x803AC667u, 0x84FBDBD0u, 0x9ABC8BD5u, 0x9E7D9662u,
    0x933EB0BBu, 0x97FFAD0Cu, 0xAFB010B1u, 0xAB710D06u, 0xA6322BDFu, 0xA2F33668u,
    0xBCB4666Du, 0xB8757BDAu, 0xB5365D03u, 0xB1F740B4u,
};

MotorProtocol::MotorProtocol() = default;

double MotorProtocol::gearRatio(uint8_t motor_id) {
    if (motor_id <= 1) {
        return 32.0;
    }
    if (motor_id <= 4) {
        return kDefaultRatio;
    }
    if (motor_id <= 6) {
        return 16.0;
    }
    return kDefaultRatio;
}

float MotorProtocol::clamp(float value, float min_val, float max_val) {
    return std::max(min_val, std::min(max_val, value));
}

int16_t MotorProtocol::clampToInt16(int32_t value) {
    return static_cast<int16_t>(std::max<int32_t>(-32768, std::min<int32_t>(32767, value)));
}

int32_t MotorProtocol::clampToInt32(int64_t value) {
    return static_cast<int32_t>(std::max<int64_t>(std::numeric_limits<int32_t>::min(),
                                                  std::min<int64_t>(std::numeric_limits<int32_t>::max(), value)));
}

uint32_t MotorProtocol::calculateCRC32(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i + 3 < len; i += 4) {
        // Each 32-bit little-endian word is fed most-significant byte first.
        const uint8_t bytes[4] = {data[i + 3], data[i + 2], data[i + 1], data[i]};
        for (uint8_t b : bytes) {
            crc = CRC32_TABLE[(crc >> 24) ^ b] ^ (crc << 8);
        }
    }
    return crc;
}

std::vector<uint8_t> MotorProtocol::buildControlPacket(
    uint8_t motor_id, uint8_t mode, bool timeout,
    float torque, float speed, float position, float kp, float kd) {
    motor_id = std::min<uint8_t>(motor_id, 15);
    mode = std::min<uint8_t>(mode, 1);
    const uint8_t to = timeout ? 1 : 0;
    const double ratio = gearRatio(motor_id);

    kp = clamp(kp, 0.0f, kKpMax);
    kd = clamp(kd, 0.0f, kKdMax);
    torque = clamp(torque, kTorMin, kTorMax);
    speed = clamp(speed, kSpdMin, kSpdMax);
    position = clamp(position, kPosMin, kPosMax);

    // Same operation order as upstream so float rounding matches bit-for-bit.
    const double k_pos = std::round(12800.0 * (static_cast<double>(kp) / (ratio * ratio)));
    const double k_spd = std::round(51200.0 * (static_cast<double>(kd) / (ratio * ratio)));
    const double pos = std::round(32768.0 * (static_cast<double>(position) * ratio) / kPi / 2.0);
    const double spd = std::round(64.0 * (static_cast<double>(speed) * ratio) / kPi / 2.0);
    const double tor = std::round(2560.0 * (static_cast<double>(torque) / ratio));

    std::vector<uint8_t> pkt(20, 0);
    pkt[0] = 0xFE;
    pkt[1] = 0xEE;
    pkt[2] = statusByte(motor_id, mode, to);
    pkt[3] = 0;
    putLE<int16_t>(pkt, 4, clampToInt16(saturateToInt32(tor)));
    putLE<int16_t>(pkt, 6, clampToInt16(saturateToInt32(spd)));
    putLE<int32_t>(pkt, 8, saturateToInt32(pos));
    putLE<uint16_t>(pkt, 12, saturateToUint16(saturateToInt32(k_pos)));
    putLE<uint16_t>(pkt, 14, saturateToUint16(saturateToInt32(k_spd)));
    putLE<uint32_t>(pkt, 16, calculateCRC32(pkt.data(), 16));
    return pkt;
}

std::vector<uint8_t> MotorProtocol::buildClearPacket(uint8_t motor_id) {
    motor_id = std::min<uint8_t>(motor_id, 15);
    std::vector<uint8_t> pkt(20, 0);
    pkt[0] = 0xFE;
    pkt[1] = 0xEE;
    pkt[2] = statusByte(motor_id, 6, 0);
    putLE<uint16_t>(pkt, 4, 0xFF00);  // torque field carries the clear magic
    putLE<uint32_t>(pkt, 16, calculateCRC32(pkt.data(), 16));
    return pkt;
}

std::vector<uint8_t> MotorProtocol::buildResetPacket(uint8_t motor_id) {
    motor_id = std::min<uint8_t>(motor_id, 15);
    std::vector<uint8_t> pkt(20, 0);
    pkt[0] = 0xFE;
    pkt[1] = 0xEE;
    pkt[2] = statusByte(motor_id, 7, 0);
    putLE<uint32_t>(pkt, 16, calculateCRC32(pkt.data(), 16));
    return pkt;
}

std::shared_ptr<MotorFeedback> MotorProtocol::parseFeedbackPacket(const std::vector<uint8_t>& data) {
    if (data.size() != 26) {
        std::cerr << "[Parse Error] Invalid packet length: " << data.size() << " (expected 26)" << std::endl;
        return nullptr;
    }
    if (data[0] != 0xFC || data[1] != 0xEE) {
        std::cerr << "[Parse Error] Invalid header" << std::endl;
        return nullptr;
    }
    const uint8_t status = data[2];
    const uint32_t crc_rx = getLE<uint32_t>(data, 22);
    const uint32_t crc_calc = calculateCRC32(data.data() + 2, 20);
    if (crc_rx != crc_calc) {
        std::cerr << "[CRC Error] Received: 0x" << std::hex << crc_rx << " Computed: 0x" << crc_calc
                  << std::dec << std::endl;
        return nullptr;
    }

    auto fb = std::make_shared<MotorFeedback>();
    fb->motor_id = status & 0x0F;
    fb->mode = (status >> 4) & 0x07;
    fb->timeout = status >> 7;
    const double ratio = gearRatio(fb->motor_id);
    fb->temp_driver = static_cast<int8_t>(data[3]);
    fb->temp_winding = data[4];
    fb->voltage = static_cast<float>(data[5]) / 2.0f;
    fb->torque = static_cast<float>(
        static_cast<double>(static_cast<float>(getLE<int16_t>(data, 6)) / 2560.0f) * ratio);
    float spd_half_turns = static_cast<float>(getLE<int16_t>(data, 8)) / 64.0f;
    spd_half_turns = spd_half_turns + spd_half_turns;
    fb->speed = static_cast<float>(kPi * static_cast<double>(spd_half_turns) / ratio);
    fb->position = static_cast<float>(
        (2.0 * kPi) * static_cast<double>(getLE<int32_t>(data, 10)) / 32768.0 / ratio);
    fb->error_code = getLE<uint32_t>(data, 14);
    fb->warning_code = static_cast<uint8_t>(getLE<uint16_t>(data, 18) >> 13);
    return fb;
}

std::string MotorProtocol::getErrorDescription(uint32_t error_code) {
    if (error_code == 0) {
        return "Normal";
    }
    static const struct {
        uint32_t bit;
        const char* text;
    } kErrors[] = {
        {0x1, "Overcurrent "},
        {0x2, "Transient overvoltage "},
        {0x4, "Persistent overvoltage "},
        {0x8, "Transient undervoltage "},
        {0x10, "Chip overheat "},
        {0x20, "MOS overheat/cold "},
        {0x40, "MOS temperature abnormal "},
        {0x100, "Housing temperature abnormal "},
        {0x200, "Winding overheat "},
        {0x400, "Rotor encoder1 error "},
        {0x1000, "Output encoder error "},
        {0x2000, "Storage data error "},
        {0x4000, "Abnormal reset "},
        {0x10000, "Chip verification error "},
        {0x20000, "Calibration mode "},
        {0x80000, "Driver version too low "},
        {0x100000, "Firmware model error "},
        {0x400000, "Hardware overcurrent "},
    };
    std::ostringstream oss;
    for (const auto& e : kErrors) {
        if (error_code & e.bit) {
            oss << e.text;
        }
    }
    return oss.str();
}

std::string MotorProtocol::getWarningDescription(uint8_t warning_code) {
    if (warning_code == 0) {
        return "Normal";
    }
    std::ostringstream oss;
    if (warning_code & 0x1) {
        oss << "Low voltage power abnormal ";
    }
    return oss.str();
}
