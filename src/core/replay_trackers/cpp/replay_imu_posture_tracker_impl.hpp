// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <deviceio_base/imu_posture_tracker_base.hpp>
#include <mcap/tracker_channels.hpp>
#include <schema/imu_posture_generated.h>

#include <cstdint>
#include <memory>
#include <string_view>

namespace core
{

using ImuPostureMcapViewers = McapTrackerViewers<ImuPostureOutputRecord>;

class ReplayImuPostureTrackerImpl : public IImuPostureTrackerImpl
{
public:
    ReplayImuPostureTrackerImpl(std::unique_ptr<mcap::McapReader> reader, std::string_view base_name);

    ReplayImuPostureTrackerImpl(const ReplayImuPostureTrackerImpl&) = delete;
    ReplayImuPostureTrackerImpl& operator=(const ReplayImuPostureTrackerImpl&) = delete;
    ReplayImuPostureTrackerImpl(ReplayImuPostureTrackerImpl&&) = delete;
    ReplayImuPostureTrackerImpl& operator=(ReplayImuPostureTrackerImpl&&) = delete;

    void update(int64_t monotonic_time_ns) override;
    const ImuPostureOutputTrackedT& get_data() const override;

private:
    ImuPostureOutputTrackedT tracked_;
    std::unique_ptr<ImuPostureMcapViewers> mcap_viewers_;
};

} // namespace core
