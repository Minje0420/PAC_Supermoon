// Piper HAL C++ 검증 — 로봇 없이 돌아간다.
//
//   [1] FK 가 placo(파이썬) 기준값과 같은가
//   [2] IK — 종이 위 선 그리기 (그리기 자세 + yaw) + 기울어진 자세
//   [3] HAL 을 실제로 돌려 1 kHz 루프 + CAN 200 Hz 가 맞물리는가
//   [4] 제어 계층 FastLoop 을 붙여: 접힌 자세 기동 -> 닿지 않는 목표로 FAULT -> resume
//   [5] 같은 상위 명령으로 SO-arm 과 Piper 를 동시에 (이종 로봇 HAL)
//   [6] CAN 프로토콜 — 바이트 인코딩, 활성 절차, 피드백 해석, 비상정지 감지 (가짜 Piper 상대)
//
// 빌드/실행은 build.sh 참고.
#include "piper_can_bus.hpp"
#include "piper_hal.hpp"
#include "so_arm_hal.hpp"

#include "ctl/loop/fast_loop.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

static double percentile(std::vector<double> v, double p)
{
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[static_cast<std::size_t>(p * (v.size() - 1))];
}

static std::int64_t now_ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

static double dist(const ctl::Vec3& a, const ctl::Vec3& b)
{
    return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));
}

static std::array<double, 4> yaw_quat(double yaw) { return {0.0, 0.0, std::sin(yaw / 2), std::cos(yaw / 2)}; }

static ctl::RobotCapabilities piper_caps()
{
    ctl::RobotCapabilities c;
    std::strncpy(c.name, "piper", sizeof(c.name) - 1);
    c.dof = 6;
    c.orientation = ctl::Orientation::YawOnly;
    c.v_max = 0.05;
    c.a_max = 0.5;
    c.w_max = 0.15;
    c.alpha_max = 1.0;
    c.workspace_min = {0.25, -0.20, -0.015};
    c.workspace_max = {0.50, 0.20, 0.03};
    c.control_period_ns = 5'000'000;  // 200 Hz
    return c;
}

template <typename F>
static void run_loop(ctl::FastLoop& loop, int ticks, F on_tick, const ctl::TrackPlan* first_plan = nullptr)
{
    std::int64_t next = now_ns();
    for (int k = 0; k < ticks; ++k) {
        const ctl::TickResult r = loop.tick(now_ns(), k == 0 ? first_plan : nullptr);
        if (on_tick(k, r)) return;
        next += 1'000'000;
        while (now_ns() < next) std::this_thread::yield();
    }
}

// --------------------------------------------------------------------------
static bool test_fk_golden(const std::string& path)
{
    std::printf("\n[1] FK 검증 — placo(파이썬) 기준값과 대조\n");
    std::ifstream f(path);
    if (!f) {
        std::printf("  기준값 파일 없음: %s  (python tests/gen_golden_fk_piper.py 먼저 실행)\n", path.c_str());
        return false;
    }
    double max_p = 0.0, max_r = 0.0;
    int n = 0;
    piper::Joints q{};
    double T[12];
    while (f >> q[0] >> q[1] >> q[2] >> q[3] >> q[4] >> q[5]) {
        for (double& v : T) f >> v;
        const halkin::Frame fr = piper::forward_kinematics(q);
        const double dp = std::sqrt(std::pow(fr.p[0] - T[3], 2) + std::pow(fr.p[1] - T[7], 2) +
                                    std::pow(fr.p[2] - T[11], 2));
        const halkin::Mat3 Rg{T[0], T[1], T[2], T[4], T[5], T[6], T[8], T[9], T[10]};
        const halkin::Vec3 rv = halkin::rotvec_from_matrix(halkin::mat_mul(Rg, halkin::mat_transpose(fr.R)));
        max_p = std::max(max_p, dp);
        max_r = std::max(max_r, halkin::norm3(rv));
        ++n;
    }
    std::printf("  %d 개 비교 — 위치 최대 차이 %.3g mm, 자세 최대 차이 %.3g 도\n", n, max_p * 1e3, max_r * 180.0 / M_PI);
    const halkin::Frame f0 = piper::forward_kinematics(piper::ready_seed());
    const double rot0 = halkin::norm3(halkin::rotvec_from_matrix(f0.R)) * 180.0 / M_PI;
    std::printf("  준비 자세 펜촉 (%.3f, %.3f, %.3f), 단위 자세와의 차이 %.2f 도 — 쿼터니언 (0,0,0,1) = 그리기 자세\n",
                f0.p[0], f0.p[1], f0.p[2], rot0);
    const bool ok = n == 200 && max_p < 1e-6 && max_r < 1e-6 && rot0 < 0.5;
    std::printf("  판정: %s\n", ok ? "통과 (C++ FK = placo FK)" : "실패");
    return ok;
}

// --------------------------------------------------------------------------
static bool test_ik()
{
    std::printf("\n[2] IK — 종이 위 선 그리기 (x 0.28 -> 0.48 m, 1 mm 간격, z = -0.008 종이 면) + 기울인 자세\n");
    piper::Joints q = piper::ready_seed();
    halkin::IkConfig warm;
    warm.max_iter = 300;
    piper::IkResult r = piper::solve_pose({0.28, 0.0, -0.008}, yaw_quat(0.0), q, warm);
    if (!r.ok) {
        std::printf("  시작점 수렴 실패 (%s)\n", piper::ik_status_note(r.status));
        return false;
    }
    q = r.q;
    std::vector<double> pos_err, rot_err, us;
    int fails = 0;
    for (int i = 0; i <= 200; ++i) {
        const double x = 0.28 + 0.001 * i;
        const double y = 0.03 * std::sin(i / 200.0 * 2 * M_PI);
        const double yaw = 20.0 * M_PI / 180.0 * std::sin(i / 200.0 * 2 * M_PI);
        const std::int64_t t0 = now_ns();
        r = piper::solve_yaw_only({x, y, -0.008}, yaw, q);
        us.push_back(static_cast<double>(now_ns() - t0) / 1e3);
        q = r.q;
        pos_err.push_back(r.pos_err);
        rot_err.push_back(r.rot_err);
        fails += r.ok ? 0 : 1;
    }
    std::printf("  점 %zu 개 중 실패 %d 개, 위치 오차 최대 %.3f mm, 자세 오차 최대 %.4f 도\n", us.size(), fails,
                percentile(pos_err, 1.0) * 1e3, percentile(rot_err, 1.0) * 180.0 / M_PI);
    std::printf("  IK 시간 us : 중간 %.1f   95%% %.1f   최대 %.1f\n", percentile(us, 0.5), percentile(us, 0.95),
                percentile(us, 1.0));

    // 6축이라 자세 전체도 풀린다 (HAL 은 yaw_only 로 쓰지만): 그리기 자세에서 y 축으로 10 도 더 기울이기
    const double tilt = 10.0 * M_PI / 180.0;
    const std::array<double, 4> qt{0.0, std::sin(tilt / 2), 0.0, std::cos(tilt / 2)};
    const piper::IkResult rt = piper::solve_pose({0.35, 0.0, -0.008}, qt, q, warm);
    const halkin::Frame ft = piper::forward_kinematics(rt.q);
    const double got_tilt = std::acos(std::min(1.0, ft.R[8]));
    std::printf("  10 도 더 기울인 목표 -> ok=%d, 기울기 %.2f 도\n", rt.ok, got_tilt * 180.0 / M_PI);
    // 닿지 않는 점
    const piper::IkResult rf = piper::solve_yaw_only({0.75, 0.0, -0.008}, 0.0, q);
    std::printf("  닿지 않는 점 (0.75, 0, -0.008) -> ok=%d note=\"%s\"\n", rf.ok, piper::ik_status_note(rf.status));
    const bool ok = fails == 0 && rt.ok && std::fabs(got_tilt - tilt) < 0.01 && !rf.ok;
    std::printf("  판정: %s\n", ok ? "통과" : "실패");
    return ok;
}

// --------------------------------------------------------------------------
static bool test_hal_loop()
{
    std::printf("\n[3] HAL 구동 — 상위 1 kHz 루프 + 버스 200 Hz (접힌 자세에서 기동)\n");
    piper::SimJointBus bus;  // 모든 관절 0 (전원 켰을 때 자세)
    piper::PiperHalParams hp;
    hp.ready_joint_speed = 1.5;
    piper::PiperHal hal(piper_caps(), bus, hp);
    std::string err;
    const std::int64_t t0 = now_ns();
    if (!hal.start(err)) {
        std::printf("  start 실패: %s\n", err.c_str());
        return false;
    }
    const ctl::RobotState s0 = hal.read_state(now_ns());
    std::printf("  준비 자세까지 %.2f s, 시작 EEF (%.3f, %.3f, %.3f)\n", static_cast<double>(now_ns() - t0) * 1e-9,
                s0.pose.p[0], s0.pose.p[1], s0.pose.p[2]);

    std::vector<double> read_us, write_us;
    double max_err = 0.0;
    int bad = 0;
    ctl::Pose target = s0.pose;
    std::int64_t next = now_ns();
    for (int k = 0; k < 2000; ++k) {
        std::int64_t t = now_ns();
        const ctl::RobotState st = hal.read_state(t);
        read_us.push_back(static_cast<double>(now_ns() - t) / 1e3);
        bad += st.ok ? 0 : 1;
        // 0.05 m/s 로 +x, yaw 는 8 도 진폭 6 초 주기 (최대 0.15 rad/s, 선언한 w_max 안)
        const double ts = k / 1000.0;
        target.p = {s0.pose.p[0] + 0.05 * ts, s0.pose.p[1], s0.pose.p[2]};
        const auto qy = yaw_quat(8.0 * M_PI / 180.0 * std::sin(2 * M_PI * ts / 6.0));
        target.q = {qy[0], qy[1], qy[2], qy[3]};
        t = now_ns();
        hal.send_target(t, target, (k / 250) % 2);
        write_us.push_back(static_cast<double>(now_ns() - t) / 1e3);
        if (k > 200) max_err = std::max(max_err, dist(st.pose.p, target.p));
        next += 1'000'000;
        while (now_ns() < next) std::this_thread::yield();
    }
    std::printf("  read_state us : 최대 %.2f, send_target us : 최대 %.2f\n", percentile(read_us, 1.0),
                percentile(write_us, 1.0));
    std::printf("  버스 사이클 %llu 회 (2 초, 200 Hz 목표 = 400 회), I/O 오류 %llu 회, ok=false 틱 %d\n",
                static_cast<unsigned long long>(hal.io_cycles()), static_cast<unsigned long long>(hal.io_errors()), bad);
    std::printf("  추종 오차 최대 %.2f mm (버스 5 ms 주기 + 서보 추종 때문), 그리퍼 %.3f m\n", max_err * 1e3, bus.gripper());
    hal.stop();
    const bool ok = percentile(read_us, 1.0) < 50.0 && percentile(write_us, 1.0) < 50.0 && bad == 0 &&
                    hal.io_errors() == 0 && max_err < 0.01;
    std::printf("  판정: %s\n", ok ? "통과" : "실패");
    return ok;
}

// --------------------------------------------------------------------------
static bool test_fastloop_fault_resume()
{
    std::printf("\n[4] FastLoop + Piper HAL — 접힌 자세 기동 -> 닿지 않는 목표 -> FAULT -> resume\n");
    piper::SimJointBus bus;
    piper::PiperHalParams hp;
    hp.ready_joint_speed = 1.5;
    piper::PiperHal hal(piper_caps(), bus, hp);
    std::string err;
    if (!hal.start(err)) {
        std::printf("  start 실패: %s\n", err.c_str());
        return false;
    }
    ctl::FastConfig cfg;
    ctl::apply_capabilities(cfg, hal.capabilities());
    ctl::FastLoop loop(hal, cfg);
    loop.setup(now_ns());
    int early_fault = 0;
    run_loop(loop, 300, [&](int, const ctl::TickResult& r) {
        early_fault += r.mode == ctl::ControlMode::Fault;
        return false;
    });

    // 작업공간 검증(느린 경로)을 거치지 않은 궤적을 직접 넣어 팔 길이 밖으로 보낸다
    const ctl::RobotState s0 = hal.read_state(now_ns());
    ctl::TrackPlan plan;
    const std::int64_t t0 = now_ns();
    plan.n = 60;
    plan.dt_ns = 200'000'000;  // 12 s -> 0.0375 m/s, 선언한 v_max(0.05) 안 (넘으면 리미터가 못 따라가 대기 시간 초과로 FAULT)
    plan.anchor_time_ns = t0;
    plan.switch_time_ns = t0;
    for (std::uint32_t i = 0; i <= plan.n; ++i) {
        plan.pos[i][0] = s0.pose.p[0] + 0.45 * double(i) / plan.n;  // x 0.30 -> 0.75
        plan.pos[i][1] = s0.pose.p[1];
        plan.pos[i][2] = s0.pose.p[2];
        plan.quat[i][3] = 1.0;
        plan.eef[i] = 1;
    }
    std::string note;
    double fault_x = 0.0;
    run_loop(loop, 14000, [&](int, const ctl::TickResult& r) {
        // FAULT 뒤에는 제어 계층이 닿는 지점에 멈춰 HAL 이 곧 회복하므로, 사유는 도는 동안 처음 나온 것을 남긴다
        const ctl::RobotState st = hal.read_state(now_ns());
        if (!st.ok && note.empty()) note = st.note;
        if (r.mode != ctl::ControlMode::Fault) return false;
        fault_x = r.target.p[0];
        return true;
    }, &plan);
    const bool faulted = loop.mode().mode == ctl::ControlMode::Fault;
    std::printf("  기동 직후 FAULT 틱 %d, 궤적 중 FAULT: %s (x=%.3f, note=\"%s\"), 그리퍼 %.3f m (펜 멈춤 = 열림)\n",
                early_fault, faulted ? "예" : "아니오", fault_x, note.c_str(), bus.gripper());
    bool resumed = false;
    run_loop(loop, 1000, [&](int, const ctl::TickResult&) { return resumed = loop.resume(now_ns()); });
    bool stable = true;
    run_loop(loop, 300, [&](int, const ctl::TickResult& r) {
        stable = stable && r.mode != ctl::ControlMode::Fault;
        return false;
    });
    std::printf("  resume: %s, 복귀 뒤 300 ms 유지: %s\n", resumed ? "성공" : "실패", stable ? "정상" : "다시 FAULT");
    hal.stop();
    const bool ok = early_fault == 0 && faulted && !note.empty() && bus.gripper() == hp.gripper_open && resumed && stable;
    std::printf("  판정: %s\n", ok ? "통과" : "실패");
    return ok;
}

// --------------------------------------------------------------------------
// 같은 상위 명령(월드 EEF pose + eef) 을 두 로봇에 동시에 보낸다. 상위 코드에는 로봇 이름이 없다.
static bool test_same_command_two_robots()
{
    std::printf("\n[5] 같은 상위 명령으로 SO-arm 과 Piper 동시에 — 월드 z=0 종이 위 선 (x 0.16 -> 0.24, yaw ±8 도)\n");
    std::printf("  받침 높이·위치 차이는 HAL 의 base_in_world 가 흡수: SO-arm (0, 0, 0.06), Piper (-0.10, 0, 0.008)\n");
    so_arm::SimJointBus so_bus;
    so_arm::SoArmHalParams so_p;
    so_p.base_in_world = {0.0, 0.0, 0.06};  // SO-arm 은 종이보다 6 cm 높은 받침 위
    so_p.ready_point = {0.16, 0.0, 0.0};
    so_p.ready_joint_speed = 1.5;
    ctl::RobotCapabilities so_caps;
    so_caps.orientation = ctl::Orientation::YawOnly;
    so_caps.control_period_ns = 2'000'000;
    so_arm::SoArmHal so_hal(so_caps, so_bus, so_p);

    piper::SimJointBus pp_bus;
    piper::PiperHalParams pp_p;
    pp_p.base_in_world = {-0.10, 0.0, 0.008};  // Piper 는 0.8 cm 받침, 10 cm 뒤
    pp_p.ready_point = {0.16, 0.0, 0.0};
    pp_p.ready_joint_speed = 1.5;
    piper::PiperHal pp_hal(piper_caps(), pp_bus, pp_p);

    std::string err;
    if (!so_hal.start(err) || !pp_hal.start(err)) {
        std::printf("  start 실패: %s\n", err.c_str());
        return false;
    }
    ctl::HalClient* robots[2] = {&so_hal, &pp_hal};  // 상위 코드는 이 인터페이스만 안다
    const char* names[2] = {"SO-arm", "Piper"};
    double max_err[2] = {0.0, 0.0}, max_tilt[2] = {0.0, 0.0};
    int bad[2] = {0, 0};
    std::int64_t next = now_ns();
    for (int k = 0; k < 3000; ++k) {
        const double ts = k / 1000.0;
        ctl::Pose target;
        target.p = {0.16 + 0.08 * std::min(ts / 2.5, 1.0), 0.0, 0.0};  // 월드 z=0 = 종이 면
        const auto qy = yaw_quat(8.0 * M_PI / 180.0 * std::sin(2 * M_PI * ts / 6.0));
        target.q = {qy[0], qy[1], qy[2], qy[3]};
        const int eef = ts > 0.5 ? 1 : 0;
        for (int r = 0; r < 2; ++r) {
            const ctl::RobotState st = robots[r]->read_state(now_ns());
            robots[r]->send_target(now_ns(), target, eef);
            bad[r] += st.ok ? 0 : 1;
            if (k > 300) {
                max_err[r] = std::max(max_err[r], dist(st.pose.p, target.p));
                const halkin::Mat3 R = halkin::matrix_from_quat({st.pose.q[0], st.pose.q[1], st.pose.q[2], st.pose.q[3]});
                max_tilt[r] = std::max(max_tilt[r], std::acos(std::min(1.0, R[8])) * 180.0 / M_PI);
            }
        }
        next += 1'000'000;
        while (now_ns() < next) std::this_thread::yield();
    }
    bool ok = true;
    for (int r = 0; r < 2; ++r) {
        std::printf("  %-6s : ok=false 틱 %d, 위치 추종 오차 최대 %.2f mm, 툴 기울기 최대 %.2f 도\n", names[r], bad[r],
                    max_err[r] * 1e3, max_tilt[r]);
        ok = ok && bad[r] == 0 && max_err[r] < 0.01 && max_tilt[r] < 1.0;
    }
    std::printf("  펜(그리퍼): SO-arm %.3f rad, Piper %.3f m (둘 다 '쥠')\n", so_bus.gripper(), pp_bus.gripper());
    ok = ok && so_bus.gripper() == so_p.gripper_closed && pp_bus.gripper() == pp_p.gripper_closed;
    so_hal.stop();
    pp_hal.stop();
    std::printf("  판정: %s\n", ok ? "통과 (같은 명령, 다른 로봇)" : "실패");
    return ok;
}

// --------------------------------------------------------------------------
// 가짜 Piper: 받은 명령으로 관절을 움직이고, 200 Hz 로 피드백 프레임을 낸다.
class FakePiperPort : public piper::CanPort {
public:
    piper::Joints q{};          // 실제 관절
    piper::Joints target{};
    double gripper = 0.0;
    bool enabled = false;
    bool ctrl_mode_can = false;
    std::uint8_t arm_status = 0;
    int enable_requests = 0;
    std::vector<piper::can_proto::Frame> sent;

    bool open(std::string&) override
    {
        last_ = std::chrono::steady_clock::now();
        return true;
    }
    bool send(const piper::can_proto::Frame& f) override
    {
        using namespace piper::can_proto;
        if (sent.size() < 64) sent.push_back(f);
        if (f.id == kMotorEnable && f.data[0] == 7 && f.data[1] == 0x02) {
            if (++enable_requests >= 3) enabled = true;  // 몇 번 요청해야 켜지는 것까지 흉내
        } else if (f.id == kMotionCtrl2) {
            ctrl_mode_can = f.data[0] == 0x01 && f.data[1] == 0x01;
        } else if (f.id >= kJointCtrl12 && f.id <= kJointCtrl56) {
            const std::size_t k = (f.id - kJointCtrl12) * 2;
            target[k] = mdeg_to_rad(get_i32(f.data));
            target[k + 1] = mdeg_to_rad(get_i32(f.data + 4));
        } else if (f.id == kGripperCtrl) {
            gripper = get_i32(f.data) * 1e-6;
        }
        return true;
    }
    bool recv(piper::can_proto::Frame& f) override
    {
        using namespace piper::can_proto;
        const auto now = std::chrono::steady_clock::now();
        if (queue_.empty() && now - last_ >= std::chrono::milliseconds(5)) {
            const double dt = std::chrono::duration<double>(now - last_).count();
            last_ = now;
            if (enabled && ctrl_mode_can)
                for (std::size_t i = 0; i < 6; ++i) q[i] += std::clamp(target[i] - q[i], -3.0 * dt, 3.0 * dt);
            for (std::uint32_t id : {kJointFb12, kJointFb34, kJointFb56}) {
                Frame j;
                j.id = id;
                const std::size_t k = (id - kJointFb12) * 2;
                put_i32(j.data, rad_to_mdeg(q[k]));
                put_i32(j.data + 4, rad_to_mdeg(q[k + 1]));
                queue_.push_back(j);
            }
            Frame s;
            s.id = kStatusFb;
            s.data[0] = ctrl_mode_can ? 0x01 : 0x00;
            s.data[1] = arm_status;
            queue_.push_back(s);
            for (std::uint32_t m = 0; m < 6; ++m) {
                Frame l;
                l.id = kLowSpdFb1 + m;
                l.data[5] = enabled ? 0x40 : 0x00;
                queue_.push_back(l);
            }
            Frame g;
            g.id = kGripperFb;
            put_i32(g.data, static_cast<std::int32_t>(std::lround(gripper * 1e6)));
            queue_.push_back(g);
        }
        if (queue_.empty()) return false;
        f = queue_.front();
        queue_.pop_front();
        return true;
    }

private:
    std::deque<piper::can_proto::Frame> queue_;
    std::chrono::steady_clock::time_point last_{};
};

static bool test_can_protocol()
{
    std::printf("\n[6] CAN 프로토콜 — piper_sdk protocol_v2 와 같은 바이트, 활성 절차, 피드백, 비상정지\n");
    using namespace piper::can_proto;
    bool ok = true;

    // 바이트: 0.2 rad = 11459 (0.001 도) = 00 00 2C C3,  -0.5 rad = -28648 = FF FF 90 18 (빅엔디언)
    const Frame j = joint_ctrl(kJointCtrl12, 0.2, -0.5);
    const std::uint8_t want_j[8] = {0x00, 0x00, 0x2C, 0xC3, 0xFF, 0xFF, 0x90, 0x18};
    const bool j_ok = std::memcmp(j.data, want_j, 8) == 0 && j.id == 0x155;
    // 그리퍼 35 mm = 35000 = 00 00 88 B8, 힘 1000 = 03 E8, 활성 01
    const Frame g = gripper_ctrl(0.035, 1000, true);
    const std::uint8_t want_g[8] = {0x00, 0x00, 0x88, 0xB8, 0x03, 0xE8, 0x01, 0x00};
    const bool g_ok = std::memcmp(g.data, want_g, 8) == 0 && g.id == 0x159;
    const Frame m = motion_ctrl_move_j(100);
    const bool m_ok = m.id == 0x151 && m.data[0] == 0x01 && m.data[1] == 0x01 && m.data[2] == 100 && m.data[3] == 0x00;
    const Frame e = motor_enable_all();
    const bool e_ok = e.id == 0x471 && e.data[0] == 7 && e.data[1] == 0x02;
    std::printf("  인코딩 관절 %s, 그리퍼 %s, 제어모드 %s, 활성 %s\n", j_ok ? "OK" : "틀림", g_ok ? "OK" : "틀림",
                m_ok ? "OK" : "틀림", e_ok ? "OK" : "틀림");
    ok = ok && j_ok && g_ok && m_ok && e_ok;

    // 활성 절차: 활성 전에 '현재 각도' 를 목표로 먼저 보내야 켜지는 순간 튀지 않는다
    FakePiperPort port;
    port.q = {0.3, 0.5, -0.4, 0.1, 0.2, -0.3};
    port.target = port.q;
    piper::PiperCanBus bus(port);
    std::string err;
    const bool opened = bus.open(err);
    std::size_t first_enable = port.sent.size(), first_joint = port.sent.size();
    for (std::size_t i = 0; i < port.sent.size(); ++i) {
        if (port.sent[i].id == kMotorEnable && first_enable == port.sent.size()) first_enable = i;
        if (port.sent[i].id == kJointCtrl12 && first_joint == port.sent.size()) first_joint = i;
    }
    double jump = 0.0;
    for (std::size_t i = 0; i < 6; ++i) jump = std::max(jump, std::fabs(port.target[i] - port.q[i]));
    std::printf("  open: %s (%s), 활성 요청 %d 회, 관절 목표가 활성보다 먼저: %s, 활성 직후 목표-현재 차이 %.4f rad\n",
                opened ? "성공" : "실패", err.c_str(), port.enable_requests, first_joint < first_enable ? "예" : "아니오",
                jump);
    ok = ok && opened && first_joint < first_enable && jump < 1e-3;

    piper::Joints q{};
    std::int64_t t = 0;
    const bool rd = bus.read(q, t);
    double dq = 0.0;
    for (std::size_t i = 0; i < 6; ++i) dq = std::max(dq, std::fabs(q[i] - port.q[i]));
    std::printf("  피드백 해석: %s, 최대 차이 %.6f rad (0.001 도 양자화), 이상=%s\n", rd ? "OK" : "실패", dq,
                bus.fault() ? bus.fault() : "없음");
    ok = ok && rd && dq < 2e-5 && bus.fault() == nullptr;

    port.arm_status = 0x01;  // 비상정지
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    bus.read(q, t);
    std::printf("  비상정지 상태 -> fault=\"%s\"\n", bus.fault() ? bus.fault() : "");
    ok = ok && bus.fault() && std::string(bus.fault()) == "piper_estop";
    port.arm_status = 0x00;

    // HAL 전체를 가짜 Piper 위에서: 준비 자세로 가고, 명령을 따르고, 펜 신호가 그리퍼로 나가는가
    FakePiperPort port2;  // 모든 관절 0
    piper::PiperCanBus bus2(port2);
    piper::PiperHalParams hp;
    hp.ready_joint_speed = 1.5;
    piper::PiperHal hal(piper_caps(), bus2, hp);
    if (!hal.start(err)) {
        std::printf("  HAL start 실패: %s\n", err.c_str());
        return false;
    }
    const ctl::RobotState s0 = hal.read_state(now_ns());
    ctl::Pose tgt = s0.pose;
    tgt.p[1] += 0.02;
    for (int k = 0; k < 400; ++k) {
        ctl::Pose step = s0.pose;
        step.p[1] = s0.pose.p[1] + 0.02 * std::min(1.0, k / 300.0);
        hal.send_target(now_ns(), step, 1);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const ctl::RobotState s1 = hal.read_state(now_ns());
    const double err_mm = dist(s1.pose.p, tgt.p) * 1e3;
    std::printf("  HAL on 가짜 Piper: 준비 자세 (%.3f, %.3f, %.3f) -> y +2 cm 이동 오차 %.2f mm, ok=%d, 그리퍼 %.3f m\n",
                s0.pose.p[0], s0.pose.p[1], s0.pose.p[2], err_mm, s1.ok, port2.gripper);
    hal.stop();
    ok = ok && err_mm < 1.0 && s1.ok && std::fabs(port2.gripper - hp.gripper_closed) < 1e-6;
    std::printf("  판정: %s\n", ok ? "통과" : "실패");
    return ok;
}

// --------------------------------------------------------------------------
int main(int argc, char** argv)
{
    const std::string golden = argc > 1 ? argv[1] : "golden_fk_piper.txt";
    std::printf("================================================================\n");
    std::printf("Piper HAL (C++) 검증\n");
    std::printf("================================================================\n");
    bool ok = true;
    ok &= test_fk_golden(golden);
    ok &= test_ik();
    ok &= test_hal_loop();
    ok &= test_fastloop_fault_resume();
    ok &= test_same_command_two_robots();
    ok &= test_can_protocol();
    std::printf("\n전체 판정: %s\n", ok ? "통과" : "실패");
    return ok ? 0 : 1;
}
