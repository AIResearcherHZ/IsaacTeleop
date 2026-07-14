// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "inc/live_trackers/schema_tracker.hpp"

#include <deviceio_trackers/imu_posture_tracker.hpp>
#include <oxr_utils/oxr_session_handles.hpp>
#include <schema/imu_posture_generated.h>

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace core
{

using ImuPostureMcapChannels = McapTrackerChannels<ImuPostureOutputRecord, ImuPostureOutput>;
using ImuPostureSchemaTracker = SchemaTracker<ImuPostureOutputRecord, ImuPostureOutput>;

class LiveImuPostureTrackerImpl : public IImuPostureTrackerImpl
{
public:
    static std::vector<std::string> required_extensions()
    {
        return SchemaTrackerBase::get_required_extensions();
    }
    static std::unique_ptr<ImuPostureMcapChannels> create_mcap_channels(mcap::McapWriter& writer,
                                                                        std::string_view base_name);

    LiveImuPostureTrackerImpl(const OpenXRSessionHandles& handles,
                              const ImuPostureTracker* tracker,
                              std::unique_ptr<ImuPostureMcapChannels> mcap_channels);

    LiveImuPostureTrackerImpl(const LiveImuPostureTrackerImpl&) = delete;
    LiveImuPostureTrackerImpl& operator=(const LiveImuPostureTrackerImpl&) = delete;
    LiveImuPostureTrackerImpl(LiveImuPostureTrackerImpl&&) = delete;
    LiveImuPostureTrackerImpl& operator=(LiveImuPostureTrackerImpl&&) = delete;

    void update(int64_t monotonic_time_ns) override;
    const ImuPostureOutputTrackedT& get_data() const override;

private:
    std::unique_ptr<ImuPostureMcapChannels> mcap_channels_;
    ImuPostureSchemaTracker m_schema_reader;
    ImuPostureOutputTrackedT m_tracked;
};

} // namespace core
