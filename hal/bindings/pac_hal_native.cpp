// C++ HAL(hal/cpp) 을 Python 제어 루프(control/control_layer)에서 쓰기 위한 pybind11 바인딩.
//
// 제어 계층의 실기 경로는 원래 "C++ 빠른 경로 + C++ HAL" 이지만(control/docs/CPP_FAST_PATH.md), 그 둘을 잇는
// 실행기는 아직 없다. 그래서 검증된 Python 기준 구현(rt_loop.py)에 C++ HAL 을 그대로 붙인다:
// HAL 의 I/O 스레드(ThreadedHal), IK, 준비 자세 이동, 관절 스텝 제한, 펜 신호는 전부 C++ 원본 그대로다.
// read_state/send_target 은 최신값 슬롯을 읽고 쓰기만 하므로 GIL 을 잡은 채 호출해도 막히지 않는다.
//
//   import pac_hal_native as n
//   hal = n.PiperHal(bus="sim" | "can", caps={...piper.json...}, params={...}, can_if="can0")
//   hal.start()            # 연결 + 준비 자세로 천천히 이동 (블로킹)
//   t, p, q, ok, note = hal.read_state(now_ns)
//   hal.send_target(now_ns, p, q, eef)
//   hal.stop()
//
// 빌드: hal/bindings/build.sh
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <stdexcept>
#include <string>

#include "piper_can_bus.hpp"
#include "piper_hal.hpp"
#include "so_arm_hal.hpp"

namespace py = pybind11;

namespace {

ctl::RobotCapabilities caps_from_dict(const py::dict& d)
{
    ctl::RobotCapabilities c;
    auto get = [&](const char* k, double def) { return d.contains(k) ? d[k].cast<double>() : def; };
    if (d.contains("name")) {
        const std::string n = d["name"].cast<std::string>();
        std::strncpy(c.name, n.c_str(), sizeof(c.name) - 1);
    }
    c.dof = d.contains("dof") ? d["dof"].cast<int>() : 0;
    c.supports_force = d.contains("supports_force") ? d["supports_force"].cast<bool>() : false;
    const std::string o = d.contains("orientation") ? d["orientation"].cast<std::string>() : "full";
    c.orientation = o == "yaw_only" ? ctl::Orientation::YawOnly
                  : o == "position_only" ? ctl::Orientation::PositionOnly : ctl::Orientation::Full;
    c.v_max = get("v_max", c.v_max);
    c.a_max = get("a_max", c.a_max);
    c.w_max = get("w_max", c.w_max);
    c.alpha_max = get("alpha_max", c.alpha_max);
    if (d.contains("workspace_min")) {
        auto v = d["workspace_min"].cast<std::vector<double>>();
        c.workspace_min = {v.at(0), v.at(1), v.at(2)};
    }
    if (d.contains("workspace_max")) {
        auto v = d["workspace_max"].cast<std::vector<double>>();
        c.workspace_max = {v.at(0), v.at(1), v.at(2)};
    }
    if (d.contains("control_period_ns")) c.control_period_ns = d["control_period_ns"].cast<std::int64_t>();
    return c;
}

// json 의 ready_point / gripper / 속도 값을 HAL 파라미터에 반영한다 (없으면 C++ 기본값)
void apply_params(halarm::ArmHalParams& p, const py::dict& d)
{
    auto vec3 = [&](const char* k, ctl::Vec3& out) {
        if (d.contains(k)) {
            auto v = d[k].cast<std::vector<double>>();
            out = {v.at(0), v.at(1), v.at(2)};
        }
    };
    vec3("base_in_world", p.base_in_world);
    vec3("ready_point", p.ready_point);
    if (d.contains("move_to_ready")) p.move_to_ready = d["move_to_ready"].cast<bool>();
    if (d.contains("ready_yaw")) p.ready_yaw = d["ready_yaw"].cast<double>();
    if (d.contains("ready_joint_speed")) p.ready_joint_speed = d["ready_joint_speed"].cast<double>();
    if (d.contains("max_joint_speed")) p.max_joint_speed = d["max_joint_speed"].cast<double>();
    if (d.contains("gripper_open_m")) p.gripper_open = d["gripper_open_m"].cast<double>();
    if (d.contains("gripper_closed_m")) p.gripper_closed = d["gripper_closed_m"].cast<double>();
    if (d.contains("gripper_open")) p.gripper_open = d["gripper_open"].cast<double>();
    if (d.contains("gripper_closed")) p.gripper_closed = d["gripper_closed"].cast<double>();
}

py::tuple state_tuple(const ctl::RobotState& s)
{
    return py::make_tuple(s.t_ns, py::make_tuple(s.pose.p[0], s.pose.p[1], s.pose.p[2]),
                          py::make_tuple(s.pose.q[0], s.pose.q[1], s.pose.q[2], s.pose.q[3]), s.ok, std::string(s.note));
}

ctl::Pose to_pose(const std::vector<double>& p, const std::vector<double>& q)
{
    if (p.size() != 3 || q.size() != 4) throw std::invalid_argument("p(3), q(4) 필요");
    ctl::Pose out;
    out.p = {p[0], p[1], p[2]};
    out.q = {q[0], q[1], q[2], q[3]};
    return out;
}

// ---------------------------------------------------------------- Piper
class PyPiperHal {
public:
    PyPiperHal(const std::string& bus, const py::dict& caps, const py::dict& params, const std::string& can_if)
    {
        piper::PiperHalParams hp;
        apply_params(hp, params);
        if (bus == "can") {
            port_ = std::make_unique<piper::SocketCanPort>(can_if);
            bus_ = std::make_unique<piper::PiperCanBus>(*port_);
        } else if (bus == "sim") {
            bus_ = std::make_unique<piper::SimJointBus>();
        } else {
            throw std::invalid_argument("bus 는 'can' 또는 'sim'");
        }
        hal_ = std::make_unique<piper::PiperHal>(caps_from_dict(caps), *bus_, hp);
    }
    ~PyPiperHal() { stop(); }

    void start()
    {
        std::string err;
        bool ok;
        {
            py::gil_scoped_release nogil;  // 준비 자세 이동은 수 초 걸린다
            ok = hal_->start(err);
        }
        if (!ok) throw std::runtime_error("Piper HAL start 실패: " + err);
    }
    void stop()
    {
        if (hal_) {
            py::gil_scoped_release nogil;
            hal_->stop();
        }
    }
    py::tuple read_state(std::int64_t now_ns) { return state_tuple(hal_->read_state(now_ns)); }
    void send_target(std::int64_t now_ns, const std::vector<double>& p, const std::vector<double>& q, int eef)
    {
        hal_->send_target(now_ns, to_pose(p, q), eef);
    }
    py::dict stats() const
    {
        py::dict d;
        d["io_cycles"] = hal_->io_cycles();
        d["io_errors"] = hal_->io_errors();
        return d;
    }

private:
    std::unique_ptr<piper::SocketCanPort> port_;
    std::unique_ptr<halarm::JointBus<piper::kNumJoints>> bus_;
    std::unique_ptr<piper::PiperHal> hal_;
};

// ---------------------------------------------------------------- SO-arm (실기 버스는 아직 없음 -> sim 만)
class PySoArmHal {
public:
    PySoArmHal(const py::dict& caps, const py::dict& params)
    {
        so_arm::SoArmHalParams hp;
        apply_params(hp, params);
        bus_ = std::make_unique<so_arm::SimJointBus>();
        hal_ = std::make_unique<so_arm::SoArmHal>(caps_from_dict(caps), *bus_, hp);
    }
    ~PySoArmHal() { stop(); }
    void start()
    {
        std::string err;
        bool ok;
        {
            py::gil_scoped_release nogil;
            ok = hal_->start(err);
        }
        if (!ok) throw std::runtime_error("SO-arm HAL start 실패: " + err);
    }
    void stop()
    {
        if (hal_) {
            py::gil_scoped_release nogil;
            hal_->stop();
        }
    }
    py::tuple read_state(std::int64_t now_ns) { return state_tuple(hal_->read_state(now_ns)); }
    void send_target(std::int64_t now_ns, const std::vector<double>& p, const std::vector<double>& q, int eef)
    {
        hal_->send_target(now_ns, to_pose(p, q), eef);
    }

private:
    std::unique_ptr<so_arm::SimJointBus> bus_;
    std::unique_ptr<so_arm::SoArmHal> hal_;
};

}  // namespace

PYBIND11_MODULE(pac_hal_native, m)
{
    m.doc() = "PAC2026 C++ HAL (hal/cpp) bindings";
    py::class_<PyPiperHal>(m, "PiperHal")
        .def(py::init<const std::string&, const py::dict&, const py::dict&, const std::string&>(), py::arg("bus") = "sim",
             py::arg("caps"), py::arg("params") = py::dict(), py::arg("can_if") = "can0")
        .def("start", &PyPiperHal::start)
        .def("stop", &PyPiperHal::stop)
        .def("read_state", &PyPiperHal::read_state)
        .def("send_target", &PyPiperHal::send_target)
        .def("stats", &PyPiperHal::stats);
    py::class_<PySoArmHal>(m, "SoArmHal")
        .def(py::init<const py::dict&, const py::dict&>(), py::arg("caps"), py::arg("params") = py::dict())
        .def("start", &PySoArmHal::start)
        .def("stop", &PySoArmHal::stop)
        .def("read_state", &PySoArmHal::read_state)
        .def("send_target", &PySoArmHal::send_target);
}
