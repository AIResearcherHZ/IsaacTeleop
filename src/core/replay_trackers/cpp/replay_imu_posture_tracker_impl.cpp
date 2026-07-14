// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "replay_imu_posture_tracker_impl.hpp"

#include <mcap/recording_traits.hpp>
#include <schema/imu_posture_bfbs_generated.h>
#include <schema/timestamp_generated.h>

#include <iostream>

namespace core
{

ReplayImuPostureTrackerImpl::ReplayImuPostureTrackerImpl(std::unique_ptr<mcap::McapReader> reader,
                                                         std::string_view base_name)
    : mcap_viewers_(std::make_unique<ImuPostureMcapViewers>(
          std::move(reader),
          base_name,
          std::vector<std::string>(
              ImuPostureRecordingTraits::replay_channels.begin(), ImuPostureRecordingTraits::replay_channels.end())))
{
}

const ImuPostureOutputTrackedT& ReplayImuPostureTrackerImpl::get_data() const
{
    return tracked_;
}

void ReplayImuPostureTrackerImpl::update(int64_t /*monotonic_time_ns*/)
{
    auto record = mcap_viewers_->read(0);
    if (record)
    {
        tracked_.data = std::move(record->data);
    }
    else
    {
        std::cerr << "ReplayImuPostureTrackerImpl: imu posture data not found" << std::endl;
        tracked_.data.reset();
    }
}

} // namespace core
