// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "tracker.hpp"

namespace core
{

struct ImuPostureOutputTrackedT;

class IImuPostureTrackerImpl : public ITrackerImpl
{
public:
    virtual const ImuPostureOutputTrackedT& get_data() const = 0;
};

} // namespace core
