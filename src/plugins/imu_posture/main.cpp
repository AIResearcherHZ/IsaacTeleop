// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "imu_posture_plugin.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <thread>

using namespace plugins::imu_posture;

int main(int argc, char** argv)
try
{
    const std::string host = (argc > 1) ? argv[1] : "127.0.0.1";
    const uint16_t port = (argc > 2) ? static_cast<uint16_t>(std::stoi(argv[2])) : 21110;
    const std::string collection_id = (argc > 3) ? argv[3] : "imu_posture";

    std::cout << "IMU Posture Plugin (SolarXR: " << host << ":" << port << ", collection: " << collection_id << ")"
              << std::endl;

    ImuPosturePlugin plugin(host, port, collection_id);

    const auto frame_duration = std::chrono::nanoseconds(1000000000 / 200);
    const auto program_start = std::chrono::steady_clock::now();
    std::size_t frame_count = 0;

    while (true)
    {
        plugin.update();
        frame_count++;
        std::this_thread::sleep_until(program_start + frame_duration * frame_count);
    }

    return 0;
}
catch (const std::exception& e)
{
    std::cerr << argv[0] << ": " << e.what() << std::endl;
    return 1;
}
catch (...)
{
    std::cerr << argv[0] << ": Unknown error" << std::endl;
    return 1;
}
