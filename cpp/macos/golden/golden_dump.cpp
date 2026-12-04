// Golden-vector dump for MotorProtocol.
//
// Built twice: against Unitree's official libmotor_controller.so (inside a linux/arm64
// container) and against the macOS reimplementation in cpp/macos/src. Both binaries
// must print identical output; run_golden.sh diffs them.
//
// Note: do NOT include <cmath> before MotorProtocol.h; the official header defines a
// class constant named M_PI that clashes with the math.h macro.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#define private public
#include "MotorProtocol.h"
#undef private

namespace {

uint32_t g_state = 0x12345678u;

uint32_t nextU32() {
    g_state = g_state * 1664525u + 1013904223u;
    return g_state;
}

float uniform(float lo, float hi) {
    const float u = static_cast<float>(nextU32() >> 8) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}

uint32_t bits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return b;
}

void printHex(const char* tag, const std::vector<uint8_t>& v) {
    std::printf("%s", tag);
    for (uint8_t b : v) {
        std::printf(" %02x", b);
    }
    std::printf("\n");
}

void dumpControl(MotorProtocol& p, uint8_t id, uint8_t mode, bool to, float tau, float dq, float q,
                 float kp, float kd) {
    char tag[160];
    std::snprintf(tag, sizeof(tag), "ctrl id=%u mode=%u to=%d tau=%08x dq=%08x q=%08x kp=%08x kd=%08x |",
                  id, mode, to ? 1 : 0, bits(tau), bits(dq), bits(q), bits(kp), bits(kd));
    printHex(tag, p.buildControlPacket(id, mode, to, tau, dq, q, kp, kd));
}

void dumpFeedback(MotorProtocol& p, std::vector<uint8_t> pkt) {
    printHex("fb_in |", pkt);
    auto fb = p.parseFeedbackPacket(pkt);
    if (!fb) {
        std::printf("fb_out null\n");
        return;
    }
    std::printf("fb_out id=%u mode=%u to=%u td=%d tw=%u v=%08x tau=%08x dq=%08x q=%08x err=%08x warn=%u\n",
                fb->motor_id, fb->mode, fb->timeout, fb->temp_driver, fb->temp_winding, bits(fb->voltage),
                bits(fb->torque), bits(fb->speed), bits(fb->position), fb->error_code, fb->warning_code);
}

}  // namespace

int main() {
    MotorProtocol p;

    for (int id = 0; id < 20; ++id) {
        std::printf("ratio id=%d %.17g\n", id, MotorProtocol::gearRatio(static_cast<uint8_t>(id)));
        printHex("clear |", p.buildClearPacket(static_cast<uint8_t>(id)));
        printHex("reset |", p.buildResetPacket(static_cast<uint8_t>(id)));
    }

    // Representative commands, including the exact values r1-control sends.
    const float home[7] = {0.0f, 0.02f, 0.0f, 0.02f, 0.0f, -0.45f, 0.0f};
    const float kp[7] = {60, 60, 60, 60, 40, 40, 30};
    const float kd[7] = {1.5f, 1.5f, 1.5f, 1.5f, 1.0f, 1.0f, 0.8f};
    for (int i = 0; i < 7; ++i) {
        dumpControl(p, static_cast<uint8_t>(i), 0, false, 0, 0, 0, 0, 0);
        dumpControl(p, static_cast<uint8_t>(i), 1, true, 0.5f, 0.1f, home[i], kp[i], kd[i]);
    }
    dumpControl(p, 7, 1, true, 0.2f, 0.0f, 2.5f * (25.0f * 3.0f / 38.0f), 5.0f / 3.9f, 0.05f / 3.9f);

    // Random commands within (and slightly beyond) the clamp ranges that keep every
    // field inside its integer width.
    for (int n = 0; n < 20000; ++n) {
        const uint8_t id = static_cast<uint8_t>(nextU32() % 20);
        const uint8_t mode = static_cast<uint8_t>(nextU32() % 3);
        const bool to = (nextU32() & 1) != 0;
        const float tau = uniform(-200.0f, 200.0f);
        const float dq = uniform(-40.0f, 40.0f);
        const float q = uniform(-30.0f, 30.0f);
        const float kpv = uniform(-10.0f, 500.0f);
        const float kdv = uniform(-2.0f, 130.0f);
        dumpControl(p, id, mode, to, tau, dq, q, kpv, kdv);
    }

    // Random feedback frames with valid CRC, plus corrupted / malformed variants.
    for (int n = 0; n < 20000; ++n) {
        std::vector<uint8_t> pkt(26);
        pkt[0] = 0xFC;
        pkt[1] = 0xEE;
        for (int i = 2; i < 22; ++i) {
            pkt[i] = static_cast<uint8_t>(nextU32() >> 24);
        }
        const uint32_t crc = p.calculateCRC32(pkt.data() + 2, 20);
        std::memcpy(pkt.data() + 22, &crc, 4);
        dumpFeedback(p, pkt);
        if (n % 50 == 0) {
            auto bad = pkt;
            bad[2 + nextU32() % 24] ^= static_cast<uint8_t>(1u << (nextU32() % 8));
            dumpFeedback(p, bad);
        }
    }
    {
        std::vector<uint8_t> shortpkt(25, 0);
        shortpkt[0] = 0xFC;
        shortpkt[1] = 0xEE;
        dumpFeedback(p, shortpkt);
        std::vector<uint8_t> badhead(26, 0);
        dumpFeedback(p, badhead);
    }

    for (int b = 0; b < 32; ++b) {
        std::printf("err %08x [%s]\n", 1u << b, MotorProtocol::getErrorDescription(1u << b).c_str());
    }
    for (int n = 0; n < 200; ++n) {
        const uint32_t code = nextU32();
        std::printf("err %08x [%s]\n", code, MotorProtocol::getErrorDescription(code).c_str());
    }
    std::printf("err 00000000 [%s]\n", MotorProtocol::getErrorDescription(0).c_str());
    for (int w = 0; w < 8; ++w) {
        std::printf("warn %u [%s]\n", w, MotorProtocol::getWarningDescription(static_cast<uint8_t>(w)).c_str());
    }
    return 0;
}
