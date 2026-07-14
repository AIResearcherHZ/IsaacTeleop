// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace plugins
{
namespace imu_posture
{

class WsClient
{
public:
    WsClient() = default;
    ~WsClient();

    WsClient(const WsClient&) = delete;
    WsClient& operator=(const WsClient&) = delete;
    WsClient(WsClient&&) = delete;
    WsClient& operator=(WsClient&&) = delete;

    bool connect(const std::string& host, uint16_t port, const std::string& path);
    bool is_connected() const
    {
        return fd_ >= 0;
    }
    void close();

    bool send_binary(const uint8_t* data, size_t size);

    int poll_binary(std::vector<uint8_t>& out, int timeout_ms);

private:
    bool read_exact(uint8_t* buf, size_t size);
    bool send_all(const uint8_t* data, size_t size);
    bool send_frame(uint8_t opcode, const uint8_t* payload, size_t size);
    int read_frame(uint8_t& opcode, bool& fin, std::vector<uint8_t>& payload);

    int fd_ = -1;
    std::vector<uint8_t> fragment_buffer_;
    uint8_t fragment_opcode_ = 0;
};

} // namespace imu_posture
} // namespace plugins
