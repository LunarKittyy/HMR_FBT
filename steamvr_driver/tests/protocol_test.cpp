#include "native_protocol.h"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>

#define CHECK(value) do { if (!(value)) { std::cerr << "Failed at line " << __LINE__ << ": " #value << "\n"; return 1; } } while (false)
using namespace hmr;

Packet sample(uint8_t command = kPose, uint16_t tracker = 1) {
    Packet packet{};
    packet.magic = kMagic;
    packet.version = kVersion;
    packet.command = command;
    packet.tracker = tracker;
    packet.rotation[0] = 1.0;
    packet.checksum = checksum(&packet, offsetof(Packet, checksum));
    return packet;
}

int main() {
    Packet packet = sample();
    CHECK(valid_packet(packet));
    packet.position[2] = -2.0;
    packet.checksum = checksum(&packet, offsetof(Packet, checksum));
    CHECK(valid_packet(packet));
    packet.position[2] = 1.0; // stale checksum
    CHECK(!valid_packet(packet));
    packet = sample();
    packet.magic += 1;
    CHECK(!valid_packet(packet));
    packet = sample();
    packet.rotation[0] = std::numeric_limits<double>::quiet_NaN();
    CHECK(!valid_packet(packet));
    CHECK(!valid_packet(sample(kPose, 0)));
    CHECK(!valid_packet(sample(kPose, 9)));
    CHECK(!valid_packet(sample(99, 1)));
    CHECK(valid_packet(sample(kDisable, 8)));
    CHECK(valid_packet(sample(kRecenter, 0)));
    CHECK(!valid_packet(sample(kRecenter, 1)));

    const Vector head = {0.0, 1.7, 0.0};
    const Quaternion yaw90 = {0.7071067811865476, 0.0, 0.7071067811865476, 0.0};
    const Vector head_on_camera = {0.0, -0.8, -2.0};  // head 2 m in front of the camera, OpenVR z back
    const Anchor anchor = make_anchor(head, yaw90, head_on_camera);
    CHECK(anchor.valid);
    packet.position[0] = 0.0;
    packet.position[1] = -0.9;
    packet.position[2] = -2.0;
    packet.checksum = checksum(&packet, offsetof(Packet, checksum));
    // Hips are 0.1 m below the head in camera space, so they end up 0.1 m below the headset.
    const Vector world = body_to_anchor_space(anchor, packet);
    CHECK(std::fabs(world[0]) < 1e-9 && std::fabs(world[2]) < 1e-9);
    CHECK(std::fabs(world[1] - 1.6) < 1e-9);
    CHECK(std::fabs(anchor.translation[0] - 2.0) < 1e-9 && std::fabs(anchor.translation[1] - 2.5) < 1e-9
        && std::fabs(anchor.translation[2]) < 1e-9);  // camera 2 m in front of the headset
    const Quaternion composed = multiply(yaw90, {1, 0, 0, 0});
    CHECK(std::fabs(composed.w - yaw90.w) < 1e-9 && std::fabs(composed.y - yaw90.y) < 1e-9);
    CHECK(!Anchor{}.valid);

    float identity[3][4]{};
    identity[0][0] = identity[1][1] = identity[2][2] = 1.0f;
    const Quaternion yaw = yaw_from_head(identity);
    CHECK(std::fabs(yaw.w - 1.0) < 1e-6 && std::fabs(yaw.y) < 1e-6);
    float quarter_turn[3][4]{};
    quarter_turn[0][0] = quarter_turn[1][1] = quarter_turn[2][2] = 1.0f;
    quarter_turn[0][2] = 1.0f;
    quarter_turn[2][2] = 0.0f;
    const Quaternion turned = yaw_from_head(quarter_turn);
    CHECK(std::fabs(turned.w - 0.70710678) < 1e-6 && std::fabs(turned.y - 0.70710678) < 1e-6);
    std::cout << "Native protocol and head-relative pose tests passed.\n";
    return 0;
}
