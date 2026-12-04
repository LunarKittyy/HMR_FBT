#include <windows.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include "openvr_driver.h"
#include "native_protocol.h"

namespace {
constexpr char kPipeName[] = R"(\\.\pipe\hmr_fbt_trackers)";
constexpr char kHandshake[] = "HMRFBT1\n"; // 8 bytes, no terminator: exactly what the Python client writes
const size_t kHandshakeSize = sizeof(kHandshake) - 1;
constexpr ULONGLONG kStaleMs = 500;
const char *const kInterfaces[] = {
    vr::IServerTrackedDeviceProvider_Version, vr::ITrackedDeviceServerDriver_Version, nullptr,
};
const char *const kTrackerNames[hmr::kTrackerCount] = {
    "hips", "left_foot", "right_foot", "left_knee",
    "right_knee", "chest", "left_elbow", "right_elbow",
};
const char *const kRoles[hmr::kTrackerCount] = {
    "TrackerRole_Waist", "TrackerRole_LeftFoot", "TrackerRole_RightFoot",
    "TrackerRole_LeftKnee", "TrackerRole_RightKnee", "TrackerRole_Chest",
    "TrackerRole_LeftElbow", "TrackerRole_RightElbow",
};
void Log(const std::string &message) {
    if (vr::VRDriverLog()) vr::VRDriverLog()->Log(message.c_str());
}
bool ReadExact(HANDLE pipe, void *destination, size_t bytes) {
    auto *cursor = static_cast<char *>(destination);
    while (bytes) {
        DWORD received = 0;
        if (!ReadFile(pipe, cursor, static_cast<DWORD>(bytes), &received, nullptr) || received == 0) return false;
        cursor += received;
        bytes -= received;
    }
    return true;
}
struct FeedState {
    std::array<hmr::Packet, hmr::kTrackerCount> packets{};
    std::array<bool, hmr::kTrackerCount> enabled{};
    ULONGLONG received_ms = 0;
    bool connected = false;
};
struct SharedState {
    std::mutex mutex;
    FeedState feed;
    bool recenter = false;
    bool recenter_forced = false;
    hmr::Vector recenter_head{};
    hmr::Anchor anchor;
};
}

class Tracker final : public vr::ITrackedDeviceServerDriver {
public:
    explicit Tracker(size_t index) : index_(index), serial_(std::string("hmrfbt_") + kTrackerNames[index]) {}
    const std::string &Serial() const { return serial_; }
    vr::EVRInitError Activate(uint32_t object) override {
        std::lock_guard lock(mutex_);
        object_ = object;
        auto properties = vr::VRProperties()->TrackedDeviceToPropertyContainer(object);
        vr::VRProperties()->SetStringProperty(properties, vr::Prop_TrackingSystemName_String, "hmrfbt");
        vr::VRProperties()->SetStringProperty(properties, vr::Prop_ModelNumber_String, "HMR_FBT");
        vr::VRProperties()->SetStringProperty(properties, vr::Prop_SerialNumber_String, serial_.c_str());
        vr::VRProperties()->SetStringProperty(properties, vr::Prop_RenderModelName_String, "{htc}/rendermodels/vr_tracker_vive_1_0");
        vr::VRProperties()->SetStringProperty(properties, vr::Prop_ManufacturerName_String, "HMR_FBT");
        vr::VRProperties()->SetStringProperty(properties, vr::Prop_ControllerType_String, "hmrfbt_tracker");
        vr::VRProperties()->SetStringProperty(properties, vr::Prop_InputProfilePath_String, "{hmrfbt}/resources/input/tracker_profile.json");
        vr::VRProperties()->SetBoolProperty(properties, vr::Prop_DeviceIsWireless_Bool, true);
        vr::VRProperties()->SetBoolProperty(properties, vr::Prop_DeviceIsCharging_Bool, false);
        vr::VRProperties()->SetBoolProperty(properties, vr::Prop_DeviceCanPowerOff_Bool, false);
        vr::VRProperties()->SetFloatProperty(properties, vr::Prop_DeviceBatteryPercentage_Float, 1.0f);
        vr::VRProperties()->SetInt32Property(properties, vr::Prop_ControllerRoleHint_Int32, vr::TrackedControllerRole_OptOut);
        vr::VRSettings()->SetString("trackers", ("/devices/hmrfbt/" + serial_).c_str(), kRoles[index_]);
        return vr::VRInitError_None;
    }
    void Deactivate() override {
        std::lock_guard lock(mutex_);
        object_ = vr::k_unTrackedDeviceIndexInvalid;
    }
    void EnterStandby() override {}
    void *GetComponent(const char *) override { return nullptr; }
    void DebugRequest(const char *, char *response, uint32_t size) override { if (size) *response = '\0'; }
    vr::DriverPose_t GetPose() override {
        std::lock_guard lock(mutex_);
        return InvalidPose();
    }
    void Update(FeedState &feed, hmr::Anchor &anchor, bool head_known) {
        vr::DriverPose_t pose = InvalidPose();
        const hmr::Packet &packet = feed.packets[index_];
        if (feed.connected && feed.enabled[index_] && hmr::valid_packet(packet) && anchor.valid && head_known) {
            pose.result = vr::TrackingResult_Running_OK;
            pose.poseIsValid = true;
            pose.deviceIsConnected = true;
            pose.qWorldFromDriverRotation = {1, 0, 0, 0};  // positions below are already in raw tracking space
            const auto position = hmr::body_to_anchor_space(anchor, packet);
            std::copy(position.begin(), position.end(), pose.vecPosition);
            const auto turn = hmr::multiply(anchor.rotation,
                {packet.rotation[0], packet.rotation[1], packet.rotation[2], packet.rotation[3]});
            pose.qRotation = {turn.w, turn.x, turn.y, turn.z};
        }
        std::lock_guard lock(mutex_);
        if (object_ != vr::k_unTrackedDeviceIndexInvalid) {
            vr::VRServerDriverHost()->TrackedDevicePoseUpdated(object_, pose, sizeof(pose));
        }
    }
private:
    static vr::DriverPose_t InvalidPose() {
        vr::DriverPose_t pose{};
        pose.qWorldFromDriverRotation = {1, 0, 0, 0};
        pose.qDriverFromHeadRotation = {1, 0, 0, 0};
        pose.qRotation = {1, 0, 0, 0};
        pose.result = vr::TrackingResult_Uninitialized;
        pose.deviceIsConnected = false;
        return pose;
    }
    const size_t index_;
    const std::string serial_;
    std::mutex mutex_;
    uint32_t object_ = vr::k_unTrackedDeviceIndexInvalid;
};

class Provider final : public vr::IServerTrackedDeviceProvider {
public:
    vr::EVRInitError Init(vr::IVRDriverContext *context) override {
        VR_INIT_SERVER_DRIVER_CONTEXT(context)
        try {
            stopping_ = false;
            pipe_ = CreateNamedPipeA(kPipeName, PIPE_ACCESS_INBOUND | FILE_FLAG_FIRST_PIPE_INSTANCE,
                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT, 1, sizeof(hmr::Packet), sizeof(hmr::Packet), 0, nullptr);
            if (pipe_ == INVALID_HANDLE_VALUE)
                throw std::runtime_error("cannot create HMR_FBT pipe (another HMR_FBT provider may already be loaded)");
            worker_ = std::thread(&Provider::Receive, this);
            for (size_t i = 0; i < trackers_.size(); ++i) {
                trackers_[i] = std::make_unique<Tracker>(i);
                if (!vr::VRServerDriverHost()->TrackedDeviceAdded(trackers_[i]->Serial().c_str(),
                        vr::TrackedDeviceClass_GenericTracker, trackers_[i].get())) {
                    trackers_[i].reset();
                    throw std::runtime_error("SteamVR rejected an HMR_FBT tracker");
                }
            }
            Log("HMR_FBT driver ready: waiting for local tracker data\n");
            return vr::VRInitError_None;
        } catch (const std::exception &error) {
            Log(std::string("HMR_FBT driver initialization failed: ") + error.what() + "\n");
            Cleanup();
            return vr::VRInitError_Driver_Failed;
        } catch (...) {
            Log("HMR_FBT driver initialization failed with an unknown error\n");
            Cleanup();
            return vr::VRInitError_Driver_Failed;
        }
    }
    void Cleanup() override {
        stopping_ = true;
        if (pipe_ != INVALID_HANDLE_VALUE) CancelIoEx(pipe_, nullptr);
        if (worker_.joinable()) worker_.join();
        if (pipe_ != INVALID_HANDLE_VALUE) {
            CloseHandle(pipe_);
            pipe_ = INVALID_HANDLE_VALUE;
        }
        for (auto &tracker : trackers_) {
            if (tracker) tracker->Deactivate();
            tracker.reset();
        }
        VR_CLEANUP_SERVER_DRIVER_CONTEXT();
    }
    const char *const *GetInterfaceVersions() override { return kInterfaces; }
    void RunFrame() override {
        vr::VREvent_t event{};
        while (vr::VRServerDriverHost()->PollNextEvent(&event, sizeof(event))) {}
        FeedState feed;
        hmr::Anchor anchor;
        bool recenter = false;
        bool recenter_forced = false;
        hmr::Vector recenter_head{};
        {
            std::lock_guard lock(shared_.mutex);
            feed = shared_.feed;
            recenter = shared_.recenter;
            recenter_forced = shared_.recenter_forced;
            recenter_head = shared_.recenter_head;
            shared_.recenter = false;
            anchor = shared_.anchor;
        }
        if (feed.connected && GetTickCount64() - feed.received_ms > kStaleMs) {
            std::lock_guard lock(shared_.mutex);
            if (shared_.feed.connected && GetTickCount64() - shared_.feed.received_ms > kStaleMs) {
                shared_.feed.connected = false;
                shared_.feed.enabled = {};
            }
            feed.connected = false;
        }
        if (!feed.connected) {
            if (recenter && recenter_forced) {
                anchor = {};
            }
            static FeedState empty_feed;
            static hmr::Anchor empty_anchor;
            for (auto &tracker : trackers_) tracker->Update(empty_feed, empty_anchor, false);
            return;
        }
        vr::TrackedDevicePose_t poses[vr::k_unMaxTrackedDeviceCount]{};
        vr::VRServerDriverHost()->GetRawTrackedDevicePoses(0.0f, poses, vr::k_unMaxTrackedDeviceCount);
        const auto &head = poses[0];
        bool head_valid = head.bPoseIsValid && head.bDeviceIsConnected && head.eTrackingResult == vr::TrackingResult_Running_OK;
        for (int i = 0; i < 12 && head_valid; ++i)
            if (!std::isfinite(head.mDeviceToAbsoluteTracking.m[i / 4][i % 4])) head_valid = false;
        if (!head_valid && !anchor.valid) return;
        if (head_valid && recenter) {
            // Only an explicit request from the app re-anchors, using the head pose the camera
            // saw in the same frame as the body. Nothing follows the headset between requests.
            hmr::Vector position = {head.mDeviceToAbsoluteTracking.m[0][3],
                head.mDeviceToAbsoluteTracking.m[1][3], head.mDeviceToAbsoluteTracking.m[2][3]};
            anchor = hmr::make_anchor(position, hmr::yaw_from_head(head.mDeviceToAbsoluteTracking.m), recenter_head);
            std::lock_guard lock(shared_.mutex);
            shared_.anchor = anchor;
        }
        if (anchor.valid) {
            for (auto &tracker : trackers_) tracker->Update(feed, anchor, true);
        }
    }
    bool ShouldBlockStandbyMode() override { return false; }
    void EnterStandby() override {}
    void LeaveStandby() override {}
private:
    void Receive() {
        while (!stopping_) {
            if (ConnectNamedPipe(pipe_, nullptr) || GetLastError() == ERROR_PIPE_CONNECTED) {
                char handshake[kHandshakeSize]{};
                {
                    std::lock_guard lock(shared_.mutex);
                    shared_.feed = {};
                    // The room anchor survives a dropped connection: only an explicit recenter moves it.
                }
                if (ReadExact(pipe_, handshake, kHandshakeSize) && !std::memcmp(handshake, kHandshake, kHandshakeSize)) {
                    Log("HMR_FBT tracker client connected\n");
                    PipeLoop();
                    Log("HMR_FBT tracker client disconnected; poses disabled\n");
                } else {
                    Log("HMR_FBT rejected an invalid local pipe handshake\n");
                }
                std::lock_guard lock(shared_.mutex);
                shared_.feed = {};
            }
            if (!stopping_) DisconnectNamedPipe(pipe_);
        }
    }
    void PipeLoop() {
        shared_.feed.connected = true;
        shared_.feed.received_ms = GetTickCount64();
        while (!stopping_) {
            hmr::Packet packet{};
            if (!ReadExact(pipe_, &packet, sizeof(packet))) return;
            if (!hmr::valid_packet(packet)) {
                Log("HMR_FBT rejected a malformed or corrupted pose packet\n");
                return;
            }
            std::lock_guard lock(shared_.mutex);
            if (packet.command == hmr::kRecenter) {
                // reserved 0 = automatic (first frame after a reconnect); 1 = the user's Recenter.
                if (packet.reserved == 0 && shared_.anchor.valid) continue;
                shared_.recenter = true;
                shared_.recenter_forced = packet.reserved == 1;
                shared_.recenter_head = {packet.position[0], packet.position[1], packet.position[2]};
                continue;
            }
            const size_t index = packet.tracker - 1;
            shared_.feed.connected = true;
            shared_.feed.received_ms = GetTickCount64();
            if (packet.command == hmr::kDisable) {
                shared_.feed.enabled[index] = false;
            } else {
                shared_.feed.packets[index] = packet;
                shared_.feed.enabled[index] = true;
            }
        }
    }
    std::array<std::unique_ptr<Tracker>, hmr::kTrackerCount> trackers_;
    HANDLE pipe_ = INVALID_HANDLE_VALUE;
    std::thread worker_;
    SharedState shared_;
    std::atomic<bool> stopping_{true};
};

// SteamVR looks up "HmdDriverFactory" in the driver DLL. pReturnCode receives
// VRInitError_None when the interface is found; a null return with a code means failure.
extern "C" __declspec(dllexport) void *HmdDriverFactory(const char *interface_name, int *return_code) {
    static Provider provider;
    if (return_code) {
        *return_code = vr::VRInitError_None;
    }
    if (interface_name && std::strcmp(interface_name, vr::IServerTrackedDeviceProvider_Version) == 0)
        return &provider;
    if (return_code) {
        *return_code = vr::VRInitError_Init_InterfaceNotFound;
    }
    return nullptr;
}

// Older name kept as an alias so tools that expect it still work.
extern "C" __declspec(dllexport) void *HmdFactory(const char *interface_name) {
    return HmdDriverFactory(interface_name, nullptr);
}
