// SO-arm HAL C++ 검증 — 로봇 없이 돌아간다.
//
//   [1] FK 가 placo(파이썬) 기준값과 같은가
//   [2] yaw_only IK 정확도와 시간
//   [3] HAL 을 실제로 돌려 1 kHz 루프 + 느린 버스가 맞물리는가
//
// 빌드/실행은 build.sh 참고.
#include "so_arm_hal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace so_arm;

static double percentile(std::vector<double> v, double p)
{
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t i = static_cast<std::size_t>(p * (v.size() - 1));
    return v[i];
}

static std::int64_t now_ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// --------------------------------------------------------------------------
static bool test_fk_golden(const std::string& path)
{
    std::printf("\n[1] FK 검증 — placo(파이썬) 기준값과 대조\n");
    std::ifstream f(path);
    if (!f) {
        std::printf("  기준값 파일 없음: %s  (python tests/gen_golden_fk.py 먼저 실행)\n", path.c_str());
        return false;
    }
    double max_p = 0.0, max_r = 0.0;
    int n = 0;
    Joints q{};
    double T[12];
    while (f >> q[0] >> q[1] >> q[2] >> q[3] >> q[4]) {
        for (double& v : T) f >> v;
        const Frame fr = forward_kinematics(q);
        const double dp = std::sqrt(std::pow(fr.p[0] - T[3], 2) + std::pow(fr.p[1] - T[7], 2) +
                                    std::pow(fr.p[2] - T[11], 2));
        double dr = 0.0;
        const Mat3 Rg{T[0], T[1], T[2], T[4], T[5], T[6], T[8], T[9], T[10]};
        const Vec3 rv = rotvec_from_matrix(mat_mul(Rg, mat_transpose(fr.R)));
        dr = std::sqrt(rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]);
        max_p = std::max(max_p, dp);
        max_r = std::max(max_r, dr);
        ++n;
    }
    std::printf("  %d 개 비교 — 위치 최대 차이 %.3g mm, 자세 최대 차이 %.3g 도\n",
                n, max_p * 1e3, max_r * 180.0 / M_PI);
    const bool ok = max_p < 1e-6 && max_r < 1e-6;
    std::printf("  판정: %s\n", ok ? "통과 (C++ FK = placo FK)" : "실패");
    return ok;
}

// --------------------------------------------------------------------------
static bool test_ik_seam()
{
    std::printf("\n[2] yaw_only IK — 용접선 따라가기 (x 0.15 -> 0.25 m, 1 mm 간격, z = -0.06)\n");
    Joints q{0.0, -0.6, 0.9, 1.0, 0.0};
    // 시작점으로 한 번 수렴시킨다 (기동 시 한 번 하는 일)
    IkConfig warmup;
    warmup.max_iter = 300;
    IkResult r = solve_yaw_only({0.15, 0.0, -0.06}, 0.0, q, warmup);
    if (!r.ok) {
        std::printf("  시작점 수렴 실패 (%s)\n", ik_status_note(r.status));
        return false;
    }
    q = r.q;

    std::vector<double> pos_err, rot_err, us;
    int fails = 0;
    for (int i = 0; i <= 100; ++i) {
        const double x = 0.15 + 0.001 * i;
        const double yaw = 10.0 * M_PI / 180.0 * std::sin((x - 0.15) / 0.1 * 2 * M_PI);
        const std::int64_t t0 = now_ns();
        r = solve_yaw_only({x, 0.0, -0.06}, yaw, q);
        us.push_back(static_cast<double>(now_ns() - t0) / 1e3);
        q = r.q;
        pos_err.push_back(r.pos_err);
        rot_err.push_back(r.rot_err);
        fails += r.ok ? 0 : 1;
    }
    std::printf("  점 %zu 개 중 실패 %d 개\n", us.size(), fails);
    std::printf("  위치 오차 mm : 중간 %.3f   최대 %.3f\n",
                percentile(pos_err, 0.5) * 1e3, percentile(pos_err, 1.0) * 1e3);
    std::printf("  자세 오차 도 : 최대 %.4f\n", percentile(rot_err, 1.0) * 180.0 / M_PI);
    std::printf("  IK 시간   us : 중간 %.1f   95%% %.1f   최대 %.1f\n",
                percentile(us, 0.5), percentile(us, 0.95), percentile(us, 1.0));
    return fails == 0;
}

// --------------------------------------------------------------------------
// 1 kHz 상위 루프 흉내 (제어 계층 자리). HAL 호출이 루프를 막지 않는지 본다.
static bool test_hal_loop()
{
    std::printf("\n[3] HAL 구동 — 상위 1 kHz 루프 + 버스 500 Hz\n");

    ctl::RobotCapabilities caps;
    std::strncpy(caps.name, "so-arm-sim", sizeof(caps.name) - 1);
    caps.dof = 5;
    caps.supports_force = false;
    caps.orientation = ctl::Orientation::YawOnly;
    caps.v_max = 0.05;
    caps.workspace_min = {0.14, -0.14, -0.08};
    caps.workspace_max = {0.26, 0.14, 0.00};
    caps.control_period_ns = 2'000'000;  // 500 Hz

    SimBusParams bp;
    bp.initial = {0.0, -0.6, 0.9, 1.0, 0.0};
    SimJointBus bus(bp);
    SoArmHal hal(caps, bus);

    std::string err;
    if (!hal.start(err)) {
        std::printf("  start 실패: %s\n", err.c_str());
        return false;
    }

    // 시작 자세를 먼저 잡아 준다 (제어 계층이 하는 일: 현재 위치에서 출발)
    ctl::RobotState s0 = hal.read_state(now_ns());
    std::printf("  시작 EEF pose : (%.3f, %.3f, %.3f)\n", s0.pose.p[0], s0.pose.p[1], s0.pose.p[2]);

    const int hz = 1000;
    const int ticks = 2000;  // 2 초
    std::vector<double> read_us, write_us, tick_us;
    double max_track_err = 0.0;
    int fault_ticks = 0;

    const std::int64_t period = 1'000'000'000LL / hz;
    std::int64_t next = now_ns();
    ctl::Pose target;
    target.p = {0.15, 0.0, -0.06};
    target.q = {0.0, 0.0, 0.0, 1.0};  // 툴 수직 아래, yaw 0

    for (int k = 0; k < ticks; ++k) {
        const std::int64_t t_tick = now_ns();

        const std::int64_t t0 = now_ns();
        const ctl::RobotState st = hal.read_state(t0);
        read_us.push_back(static_cast<double>(now_ns() - t0) / 1e3);
        if (!st.ok) ++fault_ticks;

        // 0.02 m/s 로 +x 방향 이동, yaw 는 10도 진폭으로 흔들기
        const double t = static_cast<double>(k) / hz;
        target.p = {0.15 + 0.02 * t, 0.0, -0.06};
        const double yaw = 10.0 * M_PI / 180.0 * std::sin(2 * M_PI * t / 2.0);
        target.q = {0.0, 0.0, std::sin(yaw * 0.5), std::cos(yaw * 0.5)};

        const std::int64_t t1 = now_ns();
        hal.send_target(t1, target, k % 500 < 250 ? 1 : 0);
        write_us.push_back(static_cast<double>(now_ns() - t1) / 1e3);

        if (k > 200) {  // 초기 수렴 구간 제외
            const double dx = st.pose.p[0] - target.p[0];
            const double dy = st.pose.p[1] - target.p[1];
            const double dz = st.pose.p[2] - target.p[2];
            max_track_err = std::max(max_track_err, std::sqrt(dx * dx + dy * dy + dz * dz));
        }

        tick_us.push_back(static_cast<double>(now_ns() - t_tick) / 1e3);
        next += period;
        while (now_ns() < next) std::this_thread::yield();
    }

    const ctl::RobotState last = hal.read_state(now_ns());
    std::printf("  read_state  us : 중간 %.2f   최대 %.2f   <- 1 kHz 루프를 막지 않아야 한다\n",
                percentile(read_us, 0.5), percentile(read_us, 1.0));
    std::printf("  send_target us : 중간 %.2f   최대 %.2f\n",
                percentile(write_us, 0.5), percentile(write_us, 1.0));
    std::printf("  버스 사이클 %llu 회 (2 초, 500 Hz 목표 = 1000 회), I/O 오류 %llu 회\n",
                static_cast<unsigned long long>(hal.io_cycles()),
                static_cast<unsigned long long>(hal.io_errors()));
    std::printf("  ok=false 였던 틱 : %d / %d\n", fault_ticks, ticks);
    std::printf("  추종 오차 최대 : %.2f mm (서보 속도 한계 + 버스 지연 때문에 생긴다)\n", max_track_err * 1e3);
    std::printf("  마지막 pose : (%.3f, %.3f, %.3f), note=\"%s\"\n",
                last.pose.p[0], last.pose.p[1], last.pose.p[2], last.note);

    hal.stop();
    const bool ok = percentile(read_us, 1.0) < 50.0 && percentile(write_us, 1.0) < 50.0 && fault_ticks == 0;
    std::printf("  판정: %s\n", ok ? "통과 (HAL 호출이 루프를 막지 않음)" : "실패");
    return ok;
}

// --------------------------------------------------------------------------
// 닿지 않는 목표를 주면 HAL 이 조용히 넘기지 않고 알리는지
static bool test_fault_path()
{
    std::printf("\n[4] 이상 보고 — 닿지 않는 목표를 줬을 때\n");
    ctl::RobotCapabilities caps;
    caps.dof = 5;
    caps.orientation = ctl::Orientation::YawOnly;
    caps.control_period_ns = 2'000'000;
    SimJointBus bus;
    SoArmHal hal(caps, bus);
    std::string err;
    if (!hal.start(err)) return false;

    ctl::Pose far_target;
    far_target.p = {0.60, 0.0, -0.06};  // 팔 길이 밖
    far_target.q = {0.0, 0.0, 0.0, 1.0};
    hal.send_target(now_ns(), far_target, 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    const ctl::RobotState s = hal.read_state(now_ns());
    std::printf("  목표 (0.60, 0, -0.06) -> ok=%s, note=\"%s\"\n", s.ok ? "true" : "false", s.note);
    const bool ok = !s.ok && s.note[0] != '\0';
    std::printf("  판정: %s\n", ok ? "통과 (제어 계층이 FAULT 로 멈출 수 있다)" : "실패 (조용히 넘어갔다)");
    hal.stop();
    return ok;
}

// --------------------------------------------------------------------------
int main(int argc, char** argv)
{
    const std::string golden = argc > 1 ? argv[1] : "golden_fk.txt";
    std::printf("================================================================\n");
    std::printf("SO-arm HAL (C++) 검증\n");
    std::printf("================================================================\n");
    bool ok = true;
    ok &= test_fk_golden(golden);
    ok &= test_ik_seam();
    ok &= test_hal_loop();
    ok &= test_fault_path();
    std::printf("\n전체 판정: %s\n", ok ? "통과" : "실패");
    return ok ? 0 : 1;
}
