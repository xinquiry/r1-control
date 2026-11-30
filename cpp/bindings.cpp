#include "r1_bus.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(_native, m) {
    m.doc() = "pybind11 bindings for Unitree R1-7A + Dex1-1 official motor_controller SDK";

    py::class_<r1::MotorCmd>(m, "MotorCmd")
        .def(py::init<>())
        .def(py::init([](float q, float dq, float tau, float kp, float kd, uint8_t mode, bool timeout) {
                 r1::MotorCmd c;
                 c.q = q;
                 c.dq = dq;
                 c.tau = tau;
                 c.kp = kp;
                 c.kd = kd;
                 c.mode = mode;
                 c.timeout = timeout;
                 return c;
             }),
             py::arg("q") = 0.0f,
             py::arg("dq") = 0.0f,
             py::arg("tau") = 0.0f,
             py::arg("kp") = 0.0f,
             py::arg("kd") = 0.0f,
             py::arg("mode") = 0,
             py::arg("timeout") = true)
        .def_readwrite("q", &r1::MotorCmd::q)
        .def_readwrite("dq", &r1::MotorCmd::dq)
        .def_readwrite("tau", &r1::MotorCmd::tau)
        .def_readwrite("kp", &r1::MotorCmd::kp)
        .def_readwrite("kd", &r1::MotorCmd::kd)
        .def_readwrite("mode", &r1::MotorCmd::mode)
        .def_readwrite("timeout", &r1::MotorCmd::timeout);

    py::class_<r1::MotorState>(m, "MotorState")
        .def(py::init<>())
        .def_readonly("motor_id", &r1::MotorState::motor_id)
        .def_readonly("q", &r1::MotorState::q)
        .def_readonly("dq", &r1::MotorState::dq)
        .def_readonly("tau", &r1::MotorState::tau)
        .def_readonly("mode", &r1::MotorState::mode)
        .def_readonly("timeout", &r1::MotorState::timeout)
        .def_readonly("temp_driver", &r1::MotorState::temp_driver)
        .def_readonly("temp_winding", &r1::MotorState::temp_winding)
        .def_readonly("voltage", &r1::MotorState::voltage)
        .def_readonly("error_code", &r1::MotorState::error_code)
        .def_readonly("warning_code", &r1::MotorState::warning_code)
        .def_readonly("ready", &r1::MotorState::ready)
        .def_readonly("stamp_ns", &r1::MotorState::stamp_ns);

    py::class_<r1::NativeArmBus>(m, "NativeArmBus")
        .def(py::init<>())
        .def("configure_gripper", &r1::NativeArmBus::configureGripper,
             py::arg("enabled") = true,
             py::arg("motor_id") = 7,
             py::arg("gear_ratio") = 25.0)
        .def("open", &r1::NativeArmBus::open,
             py::arg("port"),
             py::arg("calib_path"),
             py::arg("baudrate") = r1::kDefaultBaudrate,
             py::call_guard<py::gil_scoped_release>())
        .def("close", &r1::NativeArmBus::close,
             py::call_guard<py::gil_scoped_release>())
        .def("is_open", &r1::NativeArmBus::isOpen)
        .def("step", &r1::NativeArmBus::step,
             py::arg("arm_cmds"),
             py::arg("gripper_cmd") = std::nullopt,
             py::call_guard<py::gil_scoped_release>())
        .def("stop_arm", &r1::NativeArmBus::stopArm,
             py::call_guard<py::gil_scoped_release>())
        .def("stop_gripper", &r1::NativeArmBus::stopGripper,
             py::call_guard<py::gil_scoped_release>())
        .def("stop_all", &r1::NativeArmBus::stopAll,
             py::call_guard<py::gil_scoped_release>())
        .def("clear_faults", &r1::NativeArmBus::clearFaults,
             py::arg("include_gripper") = true,
             py::call_guard<py::gil_scoped_release>())
        .def("arm_states", &r1::NativeArmBus::armStates)
        .def("gripper_state", &r1::NativeArmBus::gripperState)
        .def("all_arm_ready", &r1::NativeArmBus::allArmReady)
        .def("gripper_ready", &r1::NativeArmBus::gripperReady)
        .def_static("motor_gear_ratio", &r1::NativeArmBus::motorGearRatio)
        .def_static("error_description", &r1::NativeArmBus::errorDescription);
}
