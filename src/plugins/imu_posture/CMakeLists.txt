# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(STATUS "Skipping imu_posture plugin (Linux only)")
    add_custom_target(imu_posture_plugin
        COMMAND ${CMAKE_COMMAND} -E echo "Skipping imu_posture: Linux only")
    return()
endif()

add_executable(imu_posture_plugin
    main.cpp
    imu_posture_plugin.cpp
    ws_client.cpp
)

target_link_libraries(imu_posture_plugin PRIVATE
    pusherio::pusherio
    oxr::oxr_core
    isaacteleop_schema
)

install(TARGETS imu_posture_plugin RUNTIME DESTINATION plugins/imu_posture)
install(FILES plugin.yaml README.md DESTINATION plugins/imu_posture)
