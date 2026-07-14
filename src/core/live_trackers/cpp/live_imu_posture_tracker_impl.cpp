// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "live_imu_posture_tracker_impl.hpp"

#include <mcap/recording_traits.hpp>
#include <schema/imu_posture_bfbs_generated.h>

namespace core
{

namespace
{

SchemaTrackerConfig make_imu_posture_tensor_config(const ImuPostureTracker* tracker)
{
    SchemaTrackerConfig cfg;
    cfg.collection_id = tracker->collection_id();
    cfg.max_flatbuffer_size = tracker->max_flatbuffer_size();
    cfg.tensor_identifier = "imu_posture";
    cfg.localized_name = "ImuPostureTracker";
    return cfg;
}

} // namespace

std::unique_ptr<ImuPostureMcapChannels> LiveImuPostureTrackerImpl::create_mcap_channels(mcap::McapWriter& writer,
                                                                                        std::string_view base_name)
{
    return std::make_unique<ImuPostureMcapChannels>(
        writer, base_name, ImuPostureRecordingTraits::schema_name,
        std::vector<std::string>(ImuPostureRecordingTraits::recording_channels.begin(),
                                 ImuPostureRecordingTraits::recording_channels.end()));
}

LiveImuPostureTrackerImpl::LiveImuPostureTrackerImpl(const OpenXRSessionHandles& handles,
                                                     const ImuPostureTracker* tracker,
                                                     std::unique_ptr<ImuPostureMcapChannels> mcap_channels)
    : mcap_channels_(std::move(mcap_channels)),
      m_schema_reader(handles,
                      make_imu_posture_tensor_config(tracker),
                      mcap_channels_.get(),
                      /*mcap_channel_index=*/0,
                      /*mcap_channel_tracked_index=*/1)
{
}

void LiveImuPostureTrackerImpl::update(int64_t /*monotonic_time_ns*/)
{
    m_schema_reader.update(m_tracked.data);
}

const ImuPostureOutputTrackedT& LiveImuPostureTrackerImpl::get_data() const
{
    return m_tracked;
}

} // namespace core
