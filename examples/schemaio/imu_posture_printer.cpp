// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <deviceio_session/deviceio_session.hpp>
#include <deviceio_trackers/imu_posture_tracker.hpp>
#include <oxr/oxr_session.hpp>
#include <schema/imu_posture_generated.h>

#include <chrono>
#include <iomanip>
#include <iostream>
#include <thread>
#include <vector>

namespace
{

constexpr const char* COLLECTION_ID = "imu_posture";

void print_part(const char* label, const std::shared_ptr<core::ImuBodyPose>& part)
{
    if (!part)
    {
        std::cout << " " << label << "=missing";
        return;
    }
    const auto& pose = part->pose();
    std::cout << " " << label << "=[pos=(" << pose.position().x() << "," << pose.position().y() << ","
              << pose.position().z() << ") quat=(" << pose.orientation().x() << "," << pose.orientation().y() << ","
              << pose.orientation().z() << "," << pose.orientation().w() << ") valid=" << (part->is_valid() ? 1 : 0)
              << "]";
}

} // namespace

int main(int argc, char** argv)
try
{
    const size_t max_samples = (argc > 1) ? static_cast<size_t>(std::stoul(argv[1])) : 100;

    std::cout << "IMU Posture Printer (collection: " << COLLECTION_ID << ")" << std::endl;

    auto tracker = std::make_shared<core::ImuPostureTracker>(COLLECTION_ID);

    std::vector<std::shared_ptr<core::ITracker>> trackers = { tracker };
    auto required_extensions = core::DeviceIOSession::get_required_extensions(trackers);
    auto oxr_session = std::make_shared<core::OpenXRSession>("ImuPosturePrinter", required_extensions);

    auto session = core::DeviceIOSession::run(trackers, oxr_session->get_handles());

    std::cout << std::fixed << std::setprecision(6);

    size_t received_count = 0;
    bool last_was_null = false;
    while (received_count < max_samples)
    {
        session->update();

        const auto& tracked = tracker->get_data(*session);
        if (tracked.data)
        {
            std::cout << "sample " << received_count++;
            print_part("waist", tracked.data->waist);
            print_part("left_elbow", tracked.data->left_elbow);
            print_part("right_elbow", tracked.data->right_elbow);
            std::cout << std::endl;
            last_was_null = false;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        else
        {
            if (!last_was_null)
            {
                std::cout << "tracked.data=null" << std::endl;
                last_was_null = true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }

    std::cout << "Done. Received " << received_count << " samples." << std::endl;
    return 0;
}
catch (const std::exception& e)
{
    std::cerr << argv[0] << ": " << e.what() << std::endl;
    return 1;
}
catch (...)
{
    std::cerr << argv[0] << ": Unknown error occurred" << std::endl;
    return 1;
}
