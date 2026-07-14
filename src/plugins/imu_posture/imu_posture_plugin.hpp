// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ws_client.hpp"

#include <pusherio/schema_pusher.hpp>

#include <cstdint>
#include <memory>
#include <string>

namespace core
{
class OpenXRSession;
}

namespace plugins
{
namespace imu_posture
{

class ImuPosturePlugin
{
public:
    ImuPosturePlugin(const std::string& solarxr_host, uint16_t solarxr_port, const std::string& collection_id);

    void update();

private:
    bool ensure_connected();
    void handle_feed_update(const std::vector<uint8_t>& buffer);

    std::string solarxr_host_;
    uint16_t solarxr_port_;
    std::string collection_id_;
    int64_t last_connect_attempt_ns_ = 0;

    std::shared_ptr<core::OpenXRSession> session_;
    std::unique_ptr<core::SchemaPusher> pusher_;
    WsClient ws_;
};

} // namespace imu_posture
} // namespace plugins
