// 골든 테스트로는 원인을 짚기 어려운 것들을 따로 확인한다.
#include "ctl/geometry/se3.hpp"
#include "ctl/hal/threaded_hal.hpp"
#include "ctl/loop/fast_loop.hpp"
#include "ctl/trajectory/track.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <thread>

using namespace ctl;

// Python int(round(x)) 는 짝수 반올림. std::llround 를 쓰면 play_t 가 1 ns 씩 어긋난다.
TEST(Rounding, NearbyintMatchesPythonRound)
{
    EXPECT_EQ(std::nearbyint(0.5), 0.0);
    EXPECT_EQ(std::nearbyint(1.5), 2.0);
    EXPECT_EQ(std::nearbyint(2.5), 2.0);
    EXPECT_EQ(std::nearbyint(-0.5), -0.0);
    EXPECT_NE(std::llround(2.5), 2);  // 이걸 쓰면 틀린다
}

TEST(Se3, ExpLogRoundTrip)
{
    const Vec3 w{0.3, -0.2, 0.9};
    const Vec3 back = log_so3(exp_so3(w));
    for (int i = 0; i < 3; ++i) EXPECT_NEAR(back[i], w[i], 1e-12);
}

TEST(Se3, QuaternionOrderIsXYZW)
{
    // z 축 90도
    const Quat q = exp_so3({0.0, 0.0, M_PI / 2});
    EXPECT_NEAR(q[2], std::sin(M_PI / 4), 1e-12);
    EXPECT_NEAR(q[3], std::cos(M_PI / 4), 1e-12);
}

TEST(Se3, PoseMinusInvertsApplyDelta)
{
    const Pose a{{0.1, 0.2, 0.3}, exp_so3({0.1, 0.2, -0.3})};
    const Pose b{{-0.1, 0.0, 0.05}, exp_so3({-0.4, 0.1, 0.2})};
    const PoseDelta d = pose_minus(a, b);
    const Pose r = apply_delta_world(b, d.dp, d.dw);
    for (int i = 0; i < 3; ++i) EXPECT_NEAR(r.p[i], a.p[i], 1e-12);
    for (int i = 0; i < 4; ++i) EXPECT_NEAR(r.q[i], a.q[i], 1e-12);
}

namespace {
TrackPlan line_plan(int n, double step_x, std::int64_t anchor_ns, std::int64_t dt_ns)
{
    TrackPlan p;
    p.n = n;
    p.anchor_time_ns = anchor_ns;
    p.switch_time_ns = anchor_ns;
    p.dt_ns = dt_ns;
    for (int k = 0; k <= n; ++k) {
        p.pos[k][0] = step_x * k;
        p.quat[k][3] = 1.0;
        p.eef[k] = k == 0 ? 0 : 1;
    }
    return p;
}
}  // namespace

TEST(Track, SampleHitsKnotsAndStopsAtEnd)
{
    Track t;
    t.assign(line_plan(10, 0.005, 1'000'000'000, 50'000'000));
    EXPECT_NEAR(t.sample(1'000'000'000 + 3 * 50'000'000).pose.p[0], 0.015, 1e-15);
    const TrackSample end = t.sample(1'000'000'000 + 11 * 50'000'000);
    EXPECT_NEAR(end.pose.p[0], 0.05, 1e-15);
    EXPECT_EQ(end.lin_vel[0], 0.0);  // 외삽하지 않는다
    // 한가운데 속도 = 5 mm / 50 ms = 0.1 m/s
    EXPECT_NEAR(t.sample(1'000'000'000 + 5 * 50'000'000 + 25'000'000).lin_vel[0], 0.1, 1e-12);
}

TEST(Track, EefUsesStepInProgress)
{
    Track t;
    t.assign(line_plan(4, 0.001, 0, 10'000'000));
    EXPECT_EQ(t.sample(0).eef, 0);          // knot 0 = anchor
    EXPECT_EQ(t.sample(1).eef, 1);          // 스텝 1 진행 중
}

// 사용자 예시를 C++ 만으로: 전환 순간 명령이 점프하지 않고 (3,3) cm 로 수렴
TEST(Player, UserExampleConvergesWithoutJump)
{
    OffsetBlender blender(0.15, BlendMode::OffsetDecay, 0.25);
    RateScaler rate(0.15, 0.001, 0.05);
    rate.reset(1.0);
    SequencePlayer player(blender, rate);
    player.hold_pose(Pose{});

    constexpr std::int64_t kStep = 50'000'000, kMs = 1'000'000;
    player.schedule(line_plan(10, 0.005, 0, kStep));
    std::int64_t now = 0;
    PlayOutput out;
    while (true) {
        now += kMs;
        out = player.tick(now, 0.001, false);
        if (out.pose.p[0] >= 0.03) break;
    }
    const Pose obs = out.pose;
    const std::int64_t t_obs = now;
    for (int i = 0; i < 100; ++i) out = player.tick(now += kMs, 0.001, false);  // 추론 100 ms

    TrackPlan b;
    b.n = 10;
    b.anchor_time_ns = t_obs;
    b.switch_time_ns = now;
    b.dt_ns = kStep;
    for (int k = 0; k <= 10; ++k) {
        b.pos[k][0] = obs.p[0];
        b.pos[k][1] = 0.003 * k;
        b.quat[k][3] = 1.0;
    }
    player.schedule(b);
    const Pose before = out.pose;
    out = player.tick(now += kMs, 0.001, false);
    EXPECT_LT(norm(out.pose.p - before.p), 0.0002);  // 1 ms 동안 0.2 mm 미만 (점프 없음)

    for (int i = 0; i < 2000; ++i) out = player.tick(now += kMs, 0.001, false);
    EXPECT_NEAR(out.pose.p[0], obs.p[0], 1e-5);  // x 는 4 cm 에서 3 cm 로 되돌아왔다
    // y 는 궤적 끝 직전에서 멈춘다: 재생 배율이 끝에서 감속하고, 남은 시간이 t_exhausted(5 ms)
    // 아래로 내려가면 소진으로 본다. 끝 속도 0.06 m/s 기준 수십 µm~0.2 mm 모자란 게 정상이다.
    EXPECT_NEAR(out.pose.p[1], 0.03, 3e-4);
    EXPECT_EQ(out.rate, 0.0);
}

// ---------------------------------------------------------------------------
// HAL 뼈대: 느린 I/O(버스) 뒤에서도 1 kHz 쪽은 최신값만 주고받는다
namespace {
class FakeBusHal : public ThreadedHal {
public:
    using ThreadedHal::ThreadedHal;
    std::atomic<int> writes{0};
    std::atomic<bool> fail_write{false};
    std::atomic<double> last_x{0.0};

protected:
    bool connect(std::string&) override { return true; }
    bool poll_once(RobotState& out) override
    {
        out.t_ns = now_ns();
        out.pose.p = {last_x.load(), 0.0, 0.0};
        return true;
    }
    bool write_once(const Pose& target, int) override
    {
        ++writes;
        if (fail_write) return false;
        last_x = target.p[0];
        return true;
    }
};
}  // namespace

TEST(ThreadedHal, LatestValueSlotsAndErrorReport)
{
    RobotCapabilities caps;
    caps.control_period_ns = 2'000'000;  // 500 Hz 버스
    FakeBusHal hal(caps);
    std::string err;
    ASSERT_TRUE(hal.start(err)) << err;

    // 1 kHz 쪽은 기다리지 않고 여러 번 써도 된다 -> I/O 는 최신 것만 보낸다
    for (int i = 1; i <= 20; ++i) hal.send_target(0, Pose{{0.001 * i, 0, 0}, quat_identity()}, 1);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    RobotState s = hal.read_state(0);
    EXPECT_TRUE(s.ok);
    EXPECT_NEAR(s.pose.p[0], 0.020, 1e-12);
    EXPECT_LT(hal.writes.load(), 20);  // 중간 값은 건너뛰었다

    // IK 실패 등으로 쓰기가 실패하면 다음 상태가 ok=false + note 로 알린다
    hal.fail_write = true;
    hal.send_target(0, Pose{{0.5, 0, 0}, quat_identity()}, 1);
    bool saw_fail = false;
    for (int i = 0; i < 50 && !saw_fail; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        s = hal.read_state(0);
        saw_fail = !s.ok && std::string(s.note) == "write_failed";
    }
    EXPECT_TRUE(saw_fail);
    hal.stop();
}

namespace {
// x 가 limit 을 넘는 목표는 IK 실패처럼 사유를 남기고 거부한다
class ReachLimitedHal : public ThreadedHal {
public:
    ReachLimitedHal(const RobotCapabilities& caps, double limit) : ThreadedHal(caps), limit_(limit) {}
    std::atomic<double> x{0.0};
    std::atomic<bool> joint_fault{false};

protected:
    bool connect(std::string&) override { return true; }
    bool poll_once(RobotState& out) override
    {
        out.t_ns = now_ns();
        out.pose.p = {x.load(), 0.0, 0.0};
        if (joint_fault) {
            out.ok = false;
            out.set_note("joint_out_of_range");
        }
        return true;
    }
    bool write_once(const Pose& target, int) override
    {
        if (target.p[0] > limit_ + 1e-9) {
            report_write_error("ik_unreachable");
            return false;
        }
        x = target.p[0];
        return true;
    }

private:
    double limit_;
};

RobotState wait_state(ThreadedHal& hal, int ms = 20)
{
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    return hal.read_state(0);
}
}  // namespace

// 쓰기 실패 사유는 (1) 구체적인 사유 그대로, (2) 명령이 갱신되지 않아도 풀릴 때까지 유지된다
TEST(ThreadedHal, WriteErrorKeepsReasonUntilNextSuccess)
{
    RobotCapabilities caps;
    caps.control_period_ns = 1'000'000;
    ReachLimitedHal hal(caps, 0.05);
    std::string err;
    ASSERT_TRUE(hal.start(err)) << err;

    hal.send_target(0, Pose{{0.10, 0, 0}, quat_identity()}, 0);  // 한 번만 보내고 갱신하지 않는다
    for (int i = 0; i < 3; ++i) {
        const RobotState s = wait_state(hal);
        EXPECT_FALSE(s.ok);
        EXPECT_STREQ(s.note, "ik_unreachable");  // write_failed 로 덮이지 않는다
    }
    // 로봇 쪽 이상(poll_once 의 사유)이 있으면 그쪽을 우선한다
    hal.joint_fault = true;
    EXPECT_STREQ(wait_state(hal).note, "joint_out_of_range");
    hal.joint_fault = false;

    hal.send_target(0, Pose{{0.02, 0, 0}, quat_identity()}, 0);  // 갈 수 있는 목표 -> 풀린다
    const RobotState s = wait_state(hal);
    EXPECT_TRUE(s.ok);
    EXPECT_STREQ(s.note, "");
    hal.stop();
}

// IK 실패로 FAULT 가 나도 resume 으로 복귀할 수 있다 (유지 목표를 측정 pose 로 옮긴 뒤 HAL 이 회복)
TEST(FastLoop, ResumeAfterUnreachableTarget)
{
    RobotCapabilities caps;
    caps.control_period_ns = 1'000'000;
    ReachLimitedHal hal(caps, 0.05);
    std::string err;
    ASSERT_TRUE(hal.start(err)) << err;
    FastConfig cfg;
    cfg.hal_fault_after = 1;
    cfg.hal_stale_after_ms = 0;
    FastLoop loop(hal, cfg);
    loop.setup(0);

    // 갈 수 없는 지점으로 가는 짧은 궤적
    TrackPlan plan;
    plan.n = 2;
    plan.dt_ns = 10'000'000;
    for (int i = 0; i <= 2; ++i) {
        plan.pos[i][0] = 0.1 * i;
        plan.quat[i][3] = 1.0;
    }
    std::int64_t t = 1'000'000;
    loop.tick(t, &plan);
    for (int k = 0; k < 400 && loop.mode().mode != ControlMode::Fault; ++k) {
        t += 1'000'000;
        loop.tick(t, nullptr);
        std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
    ASSERT_EQ(loop.mode().mode, ControlMode::Fault);

    bool resumed = false;
    for (int k = 0; k < 200 && !resumed; ++k) {
        t += 1'000'000;
        resumed = loop.resume(t);
        loop.tick(t, nullptr);
        std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
    EXPECT_TRUE(resumed);
    hal.stop();
}

TEST(Capabilities, AppliedConservatively)
{
    FastConfig cfg;
    cfg.admittance.enabled = true;
    RobotCapabilities slow;
    slow.v_max = 0.15;
    slow.a_max = 9.0;  // 로봇이 더 빠르다고 풀어주지 않는다
    apply_capabilities(cfg, slow);
    EXPECT_EQ(cfg.limiter.v_max, 0.15);
    EXPECT_EQ(cfg.limiter.a_max, 3.0);
    EXPECT_FALSE(cfg.admittance.enabled);  // 힘 추정 없음
}
