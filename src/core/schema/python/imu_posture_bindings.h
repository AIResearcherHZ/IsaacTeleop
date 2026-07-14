// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <pybind11/pybind11.h>
#include <schema/imu_posture_generated.h>
#include <schema/timestamp_generated.h>

#include <memory>

namespace py = pybind11;

namespace core
{

inline void bind_imu_posture(py::module& m)
{
    py::class_<ImuBodyPose>(m, "ImuBodyPose")
        .def(py::init<>())
        .def(py::init<const Pose&, bool>(), py::arg("pose"), py::arg("is_valid") = false)
        .def_property_readonly("pose", &ImuBodyPose::pose, py::return_value_policy::reference_internal)
        .def_property_readonly("is_valid", &ImuBodyPose::is_valid)
        .def("__repr__",
             [](const ImuBodyPose& self)
             {
                 return "ImuBodyPose(pos=(" + std::to_string(self.pose().position().x()) + ", " +
                        std::to_string(self.pose().position().y()) + ", " + std::to_string(self.pose().position().z()) +
                        "), quat=(" + std::to_string(self.pose().orientation().x()) + ", " +
                        std::to_string(self.pose().orientation().y()) + ", " +
                        std::to_string(self.pose().orientation().z()) + ", " +
                        std::to_string(self.pose().orientation().w()) +
                        "), is_valid=" + (self.is_valid() ? "True" : "False") + ")";
             });

    py::class_<ImuPostureOutputT, std::shared_ptr<ImuPostureOutputT>>(m, "ImuPostureOutput")
        .def(py::init([]() { return std::make_shared<ImuPostureOutputT>(); }))
        .def(py::init(
                 [](const ImuBodyPose& waist, const ImuBodyPose& left_elbow, const ImuBodyPose& right_elbow)
                 {
                     auto obj = std::make_shared<ImuPostureOutputT>();
                     obj->waist = std::make_shared<ImuBodyPose>(waist);
                     obj->left_elbow = std::make_shared<ImuBodyPose>(left_elbow);
                     obj->right_elbow = std::make_shared<ImuBodyPose>(right_elbow);
                     return obj;
                 }),
             py::arg("waist"), py::arg("left_elbow"), py::arg("right_elbow"))
        .def_property_readonly(
            "waist", [](const ImuPostureOutputT& self) -> const ImuBodyPose* { return self.waist.get(); },
            py::return_value_policy::reference_internal)
        .def_property_readonly(
            "left_elbow", [](const ImuPostureOutputT& self) -> const ImuBodyPose* { return self.left_elbow.get(); },
            py::return_value_policy::reference_internal)
        .def_property_readonly(
            "right_elbow", [](const ImuPostureOutputT& self) -> const ImuBodyPose* { return self.right_elbow.get(); },
            py::return_value_policy::reference_internal)
        .def("__repr__",
             [](const ImuPostureOutputT& self)
             {
                 auto part = [](const std::shared_ptr<ImuBodyPose>& p)
                 { return p ? (p->is_valid() ? std::string("valid") : std::string("invalid")) : std::string("None"); };
                 return "ImuPostureOutput(waist=" + part(self.waist) + ", left_elbow=" + part(self.left_elbow) +
                        ", right_elbow=" + part(self.right_elbow) + ")";
             });

    py::class_<ImuPostureOutputRecordT, std::shared_ptr<ImuPostureOutputRecordT>>(m, "ImuPostureOutputRecord")
        .def(py::init<>())
        .def(py::init(
                 [](const ImuPostureOutputT& data, const DeviceDataTimestamp& timestamp)
                 {
                     auto obj = std::make_shared<ImuPostureOutputRecordT>();
                     obj->data = std::make_shared<ImuPostureOutputT>(data);
                     obj->timestamp = std::make_shared<core::DeviceDataTimestamp>(timestamp);
                     return obj;
                 }),
             py::arg("data"), py::arg("timestamp"))
        .def_property_readonly(
            "data", [](const ImuPostureOutputRecordT& self) -> std::shared_ptr<ImuPostureOutputT> { return self.data; })
        .def_readonly("timestamp", &ImuPostureOutputRecordT::timestamp)
        .def("__repr__", [](const ImuPostureOutputRecordT& self)
             { return "ImuPostureOutputRecord(data=" + std::string(self.data ? "ImuPostureOutput(...)" : "None") + ")"; });

    py::class_<ImuPostureOutputTrackedT, std::shared_ptr<ImuPostureOutputTrackedT>>(m, "ImuPostureOutputTrackedT")
        .def(py::init<>())
        .def(py::init(
                 [](const ImuPostureOutputT& data)
                 {
                     auto obj = std::make_shared<ImuPostureOutputTrackedT>();
                     obj->data = std::make_shared<ImuPostureOutputT>(data);
                     return obj;
                 }),
             py::arg("data"))
        .def_property_readonly(
            "data", [](const ImuPostureOutputTrackedT& self) -> std::shared_ptr<ImuPostureOutputT> { return self.data; })
        .def("__repr__",
             [](const ImuPostureOutputTrackedT& self) {
                 return std::string("ImuPostureOutputTrackedT(data=") + (self.data ? "ImuPostureOutput(...)" : "None") +
                        ")";
             });
}

} // namespace core
