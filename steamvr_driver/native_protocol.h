#pragma once

// Wire format shared with hmr_fbt/steamvr.py. Never change field order or packing.
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace hmr {

constexpr uint32_t kMagic = 0x31524d48; // ASCII HMR1, little endian
constexpr uint8_t kVersion = 1;
constexpr uint8_t kDisable = 0;
constexpr uint8_t kPose = 1;
constexpr uint8_t kRecenter = 2;
constexpr uint8_t kTrackerCount = 8;

#pragma pack(push, 1)
struct Packet {
    uint32_t magic;
    uint8_t version;
    uint8_t command;
    uint16_t tracker; // 1..8 for pose/disable; 0 for recenter
    uint32_t reserved; // 0, or 1 on a recenter the user asked for
    double position[3]; // x right, y up, z back (OpenVR), metres
    double rotation[4]; // w, x, y, z, unit quaternion
    uint32_t checksum; // FNV-1a over every preceding byte
};
#pragma pack(pop)
static_assert(sizeof(Packet) == 72, "Python and native protocol sizes must match");

inline uint32_t checksum(const void *data, size_t length) {
    const auto *bytes = static_cast<const uint8_t *>(data);
    uint32_t hash = 2166136261u;
    for (size_t i = 0; i < length; ++i) {
        hash = (hash ^ bytes[i]) * 16777619u;
    }
    return hash;
}

inline bool valid_packet(const Packet &packet) {
    if (packet.magic != kMagic || packet.version != kVersion || packet.reserved > 1 ||
        packet.checksum != checksum(&packet, offsetof(Packet, checksum))) {
        return false;
    }
    if (packet.command == kRecenter) {
        return packet.tracker == 0;
    }
    if (packet.tracker < 1 || packet.tracker > kTrackerCount) {
        return false;
    }
    if (packet.command == kDisable) {
        return true;
    }
    if (packet.command != kPose) {
        return false;
    }
    double norm = 0.0;
    for (double value : packet.position) {
        if (!std::isfinite(value) || std::fabs(value) > 100.0) {
            return false;
        }
    }
    for (double value : packet.rotation) {
        if (!std::isfinite(value) || std::fabs(value) > 1.001) {
            return false;
        }
        norm += value * value;
    }
    return norm > 0.9 && norm < 1.1;
}

struct Quaternion {
    double w = 1.0, x = 0.0, y = 0.0, z = 0.0;
};

using Vector = std::array<double, 3>;

inline Vector rotate(Quaternion q, Vector value) {
    const auto quat = [&] {
        const double n = std::sqrt(q.w*q.w + q.x*q.x + q.y*q.y + q.z*q.z);
        q.w /= n; q.x /= n; q.y /= n; q.z /= n;
        return q;
    }();
    const double w = quat.w, x = quat.x, y = quat.y, z = quat.z;
    return {
        (1 - 2*(y*y + z*z))*value[0] + 2*(x*y - z*w)*value[1] + 2*(x*z + y*w)*value[2],
        2*(x*y + z*w)*value[0] + (1 - 2*(x*x + z*z))*value[1] + 2*(y*z - x*w)*value[2],
        2*(x*z - y*w)*value[0] + 2*(y*z + x*w)*value[1] + (1 - 2*(x*x + y*y))*value[2],
    };
}

// Where the camera sits in the raw tracking space. Fixed between recenters, so the
// body stays put in the room instead of following the headset. All values are OpenVR space.
struct Anchor {
    Quaternion rotation;
    Vector translation{};
    bool valid = false;
};

inline Quaternion yaw_from_head(const float m[3][4]) {
    const float yaw = std::atan2(m[0][2], m[2][2]);
    return {std::cos(yaw * 0.5f), 0, std::sin(yaw * 0.5f), 0};
}

// camera_space = rotate(yaw, head_seen_by_camera). The camera-space head pose comes from the
// same body frame as the trackers, so hips land below the headset, not 2 m in front of it.
inline Anchor make_anchor(const Vector head, Quaternion yaw, const Vector head_in_camera_space) {
    const Vector rotated = rotate(yaw, head_in_camera_space);
    return {yaw, {head[0] - rotated[0], head[1] - rotated[1], head[2] - rotated[2]}, true};
}

inline Vector body_to_anchor_space(const Anchor &anchor, const Packet &body) {
    const Vector rotated = rotate(anchor.rotation, {body.position[0], body.position[1], body.position[2]});
    return {rotated[0] + anchor.translation[0], rotated[1] + anchor.translation[1], rotated[2] + anchor.translation[2]};
}

inline Quaternion multiply(const Quaternion a, const Quaternion b) {
    return {
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    };
}

} // namespace hmr
