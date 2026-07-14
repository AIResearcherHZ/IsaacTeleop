// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "imu_posture_plugin.hpp"

#include "solarxr_generated.h"

#include <flatbuffers/flatbuffers.h>
#include <oxr/oxr_session.hpp>
#include <oxr_utils/os_time.hpp>
#include <schema/imu_posture_generated.h>

#include <iostream>

namespace plugins
{
namespace imu_posture
{

namespace
{

constexpr size_t kMaxFlatbufferSize = 256;
constexpr int64_t kReconnectIntervalNs = 1000000000;

namespace sxr = solarxr_protocol;

std::vector<uint8_t> build_start_data_feed_request()
{
    flatbuffers::FlatBufferBuilder builder(256);

    sxr::data_feed::tracker::TrackerDataMaskBuilder tracker_mask_builder(builder);
    tracker_mask_builder.add_info(true);
    tracker_mask_builder.add_status(true);
    const auto tracker_mask = tracker_mask_builder.Finish();

    sxr::data_feed::device_data::DeviceDataMaskBuilder device_mask_builder(builder);
    device_mask_builder.add_tracker_data(tracker_mask);
    device_mask_builder.add_device_data(true);
    const auto device_mask = device_mask_builder.Finish();

    sxr::data_feed::DataFeedConfigBuilder config_builder(builder);
    config_builder.add_minimum_time_since_last(10);
    config_builder.add_bone_mask(true);
    config_builder.add_data_mask(device_mask);
    const auto config = config_builder.Finish();

    const auto configs = builder.CreateVector(&config, 1);
    const auto start = sxr::data_feed::CreateStartDataFeed(builder, configs);
    const auto header = sxr::data_feed::CreateDataFeedMessageHeader(
        builder, sxr::data_feed::DataFeedMessage::StartDataFeed, start.Union());
    const auto headers = builder.CreateVector(&header, 1);
    const auto bundle = sxr::CreateMessageBundle(builder, headers);
    builder.Finish(bundle);

    return { builder.GetBufferPointer(), builder.GetBufferPointer() + builder.GetSize() };
}

core::ImuBodyPose make_part(const sxr::datatypes::math::Vec3f* position,
                            const sxr::datatypes::math::Quat* rotation,
                            bool is_valid)
{
    const core::Point point(
        position ? position->x() : 0.0f, position ? position->y() : 0.0f, position ? position->z() : 0.0f);
    const core::Quaternion quat(rotation ? rotation->x() : 0.0f, rotation ? rotation->y() : 0.0f,
                                rotation ? rotation->z() : 0.0f, rotation ? rotation->w() : 1.0f);
    return core::ImuBodyPose(core::Pose(point, quat), is_valid);
}

} // namespace

ImuPosturePlugin::ImuPosturePlugin(const std::string& solarxr_host, uint16_t solarxr_port, const std::string& collection_id)
    : solarxr_host_(solarxr_host),
      solarxr_port_(solarxr_port),
      collection_id_(collection_id),
      session_(std::make_shared<core::OpenXRSession>("ImuPosturePlugin", core::SchemaPusher::get_required_extensions()))
{
}

bool ImuPosturePlugin::ensure_connected()
{
    if (ws_.is_connected())
        return true;

    pusher_.reset();

    const int64_t now_ns = core::os_monotonic_now_ns();
    if (now_ns - last_connect_attempt_ns_ < kReconnectIntervalNs)
        return false;
    last_connect_attempt_ns_ = now_ns;

    if (!ws_.connect(solarxr_host_, solarxr_port_, "/"))
        return false;

    const auto request = build_start_data_feed_request();
    if (!ws_.send_binary(request.data(), request.size()))
        return false;

    pusher_ = std::make_unique<core::SchemaPusher>(
        session_->get_handles(), core::SchemaPusherConfig{ .collection_id = collection_id_,
                                                           .max_flatbuffer_size = kMaxFlatbufferSize,
                                                           .tensor_identifier = "imu_posture",
                                                           .localized_name = "IMU Posture",
                                                           .app_name = "ImuPosturePlugin" });
    std::cout << "ImuPosturePlugin: connected to SolarXR at " << solarxr_host_ << ":" << solarxr_port_ << std::endl;
    return true;
}

void ImuPosturePlugin::update()
{
    if (!ensure_connected())
        return;

    std::vector<uint8_t> buffer;
    std::vector<uint8_t> latest;
    int result = 0;
    while ((result = ws_.poll_binary(buffer, 0)) == 1)
        latest = std::move(buffer);

    if (result == -1)
    {
        std::cout << "ImuPosturePlugin: SolarXR connection lost" << std::endl;
        pusher_.reset();
        last_connect_attempt_ns_ = core::os_monotonic_now_ns();
        return;
    }

    if (!latest.empty())
        handle_feed_update(latest);
}

void ImuPosturePlugin::handle_feed_update(const std::vector<uint8_t>& buffer)
{
    flatbuffers::Verifier verifier(buffer.data(), buffer.size());
    if (!verifier.VerifyBuffer<sxr::MessageBundle>(nullptr))
        return;

    const auto* bundle = flatbuffers::GetRoot<sxr::MessageBundle>(buffer.data());
    if (bundle->data_feed_msgs() == nullptr)
        return;

    const sxr::data_feed::DataFeedUpdate* update = nullptr;
    for (const auto* header : *bundle->data_feed_msgs())
    {
        if (header->message_type() == sxr::data_feed::DataFeedMessage::DataFeedUpdate)
            update = header->message_as_DataFeedUpdate();
    }
    if (update == nullptr || update->bones() == nullptr || pusher_ == nullptr)
        return;

    bool waist_tracker_ok = true;
    bool left_tracker_ok = true;
    bool right_tracker_ok = true;
    if (update->devices() != nullptr)
    {
        for (const auto* device : *update->devices())
        {
            if (device->trackers() == nullptr)
                continue;
            for (const auto* tracker : *device->trackers())
            {
                if (tracker->info() == nullptr)
                    continue;
                const bool ok = tracker->status() == sxr::datatypes::TrackerStatus::OK;
                switch (tracker->info()->body_part())
                {
                case sxr::datatypes::BodyPart::WAIST:
                    waist_tracker_ok = ok;
                    break;
                case sxr::datatypes::BodyPart::LEFT_UPPER_ARM:
                    left_tracker_ok = ok;
                    break;
                case sxr::datatypes::BodyPart::RIGHT_UPPER_ARM:
                    right_tracker_ok = ok;
                    break;
                default:
                    break;
                }
            }
        }
    }

    const sxr::data_feed::Bone* waist = nullptr;
    const sxr::data_feed::Bone* left_upper = nullptr;
    const sxr::data_feed::Bone* right_upper = nullptr;
    const sxr::data_feed::Bone* left_lower = nullptr;
    const sxr::data_feed::Bone* right_lower = nullptr;
    for (const auto* bone : *update->bones())
    {
        switch (bone->body_part())
        {
        case sxr::datatypes::BodyPart::WAIST:
            waist = bone;
            break;
        case sxr::datatypes::BodyPart::LEFT_UPPER_ARM:
            left_upper = bone;
            break;
        case sxr::datatypes::BodyPart::RIGHT_UPPER_ARM:
            right_upper = bone;
            break;
        case sxr::datatypes::BodyPart::LEFT_LOWER_ARM:
            left_lower = bone;
            break;
        case sxr::datatypes::BodyPart::RIGHT_LOWER_ARM:
            right_lower = bone;
            break;
        default:
            break;
        }
    }

    core::ImuPostureOutputT out;
    out.waist = std::make_shared<core::ImuBodyPose>(make_part(waist ? waist->head_position_g() : nullptr,
                                                              waist ? waist->rotation_g() : nullptr,
                                                              waist != nullptr && waist_tracker_ok));
    out.left_elbow = std::make_shared<core::ImuBodyPose>(
        make_part(left_lower ? left_lower->head_position_g() : nullptr, left_upper ? left_upper->rotation_g() : nullptr,
                  left_lower != nullptr && left_upper != nullptr && left_tracker_ok));
    out.right_elbow = std::make_shared<core::ImuBodyPose>(make_part(
        right_lower ? right_lower->head_position_g() : nullptr, right_upper ? right_upper->rotation_g() : nullptr,
        right_lower != nullptr && right_upper != nullptr && right_tracker_ok));

    const auto sample_time_ns = core::os_monotonic_now_ns();

    flatbuffers::FlatBufferBuilder builder(kMaxFlatbufferSize);
    auto offset = core::ImuPostureOutput::Pack(builder, &out);
    builder.Finish(offset);
    pusher_->push_buffer(builder.GetBufferPointer(), builder.GetSize(), sample_time_ns, sample_time_ns);
}

} // namespace imu_posture
} // namespace plugins
