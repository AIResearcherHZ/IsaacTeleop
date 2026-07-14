// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <deviceio_base/imu_posture_tracker_base.hpp>
#include <schema/imu_posture_generated.h>

#include <cstddef>
#include <string>

namespace core
{

class ImuPostureTracker : public ITracker
{
public:
    static constexpr size_t DEFAULT_MAX_FLATBUFFER_SIZE = 256;

    explicit ImuPostureTracker(const std::string& collection_id,
                               size_t max_flatbuffer_size = DEFAULT_MAX_FLATBUFFER_SIZE);

    std::string_view get_name() const override
    {
        return TRACKER_NAME;
    }

    const ImuPostureOutputTrackedT& get_data(const ITrackerSession& session) const;

    const std::string& collection_id() const
    {
        return collection_id_;
    }

    size_t max_flatbuffer_size() const
    {
        return max_flatbuffer_size_;
    }

private:
    static constexpr const char* TRACKER_NAME = "ImuPostureTracker";

    std::string collection_id_;
    size_t max_flatbuffer_size_;
};

} // namespace core
