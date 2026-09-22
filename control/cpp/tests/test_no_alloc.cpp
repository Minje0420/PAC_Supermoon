// RT 틱 안에서 동적 할당이 0 회인지 확인한다 (docs/CPP_FAST_PATH.md §7).
//
// glibc 의 malloc/calloc/realloc 을 가로채 카운트한다. operator new 도 결국 malloc 을 부른다.
// gtest 는 내부에서 할당을 하므로 쓰지 않는다.
// 틱 계산 시간도 같이 찍는다 (참고값: RT 설정 없이 일반 프로세스에서 잰 것. 합격 기준은 P3 에서).
#include "ctl/loop/fast_loop.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" {
void* __libc_malloc(std::size_t);
void* __libc_calloc(std::size_t, std::size_t);
void* __libc_realloc(void*, std::size_t);
}

namespace {
bool g_counting = false;
long g_allocs = 0;
}  // namespace

extern "C" void* malloc(std::size_t n)
{
    if (g_counting) ++g_allocs;
    return __libc_malloc(n);
}
extern "C" void* calloc(std::size_t a, std::size_t b)
{
    if (g_counting) ++g_allocs;
    return __libc_calloc(a, b);
}
extern "C" void* realloc(void* p, std::size_t n)
{
    if (g_counting) ++g_allocs;
    return __libc_realloc(p, n);
}

using namespace ctl;

namespace {
// 1차 지연으로 따라가는 간단한 로봇 (할당 없음)
class FollowerHal : public HalClient {
public:
    RobotState read_state(std::int64_t now_ns) noexcept override
    {
        actual_ = pose_interp(actual_, target_, 0.05);
        RobotState s;
        s.t_ns = now_ns;
        s.pose = actual_;
        s.wrench[2] = (now_ns / 100'000'000) % 2 ? 4.0 : 0.0;  // 외력 펄스
        return s;
    }
    void send_target(std::int64_t, const Pose& pose, int) noexcept override { target_ = pose; }

private:
    Pose actual_;
    Pose target_;
};

TrackPlan make_plan(std::uint32_t seq, const Pose& from, std::int64_t now)
{
    TrackPlan p;
    p.seq_id = seq;
    p.n = 10;
    p.dt_ns = 33'000'000;
    p.anchor_time_ns = now - 60'000'000;  // 60 ms 늦게 도착 -> 건너뛰기 경로
    p.switch_time_ns = now;
    for (int k = 0; k <= 10; ++k) {
        p.pos[k][0] = from.p[0] + 0.002 * k;
        p.pos[k][1] = from.p[1] + 0.0005 * k;
        const Quat q = quat_mul(exp_so3({0.0, 0.0, 0.01 * k}), from.q);
        for (int i = 0; i < 4; ++i) p.quat[k][i] = q[i];
        if (k < 10)
            for (int i = 0; i < 3; ++i) p.ang[k][i] = i == 2 ? 0.01 / 0.033 : 0.0;
        p.eef[k] = 1;
    }
    return p;
}
}  // namespace

int main()
{
    FollowerHal hal;
    FastConfig cfg;
    cfg.admittance.enabled = true;
    FastLoop loop(hal, cfg);
    std::int64_t now = 1'000'000'000;
    loop.setup(now);

    static TrackPlan plan;  // 느린 경로가 미리 채워 두는 슬롯 (틱 밖에서 준비)
    std::vector<double> us;
    us.reserve(20000);
    long ticks = 0;
    std::uint32_t seq = 0;
    for (int i = 0; i < 20000; ++i) {
        now += 1'000'000;
        const bool deliver = i % 90 == 0 && i < 15000;  // 90 ms 마다 궤적, 15 s 뒤 AI 중단 -> HOLD -> FAULT
        if (deliver) plan = make_plan(++seq, loop.player().cmd_pose(), now);
        if (i == 19000) loop.resume(now);

        const auto t0 = std::chrono::steady_clock::now();
        g_counting = true;
        loop.set_jitter_ms(12.0);
        loop.tick(now, deliver ? &plan : nullptr);
        g_counting = false;
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        ++ticks;
    }

    std::printf("no_alloc: ticks=%ld plans=%lu mode=%d allocations=%ld\n", ticks,
                static_cast<unsigned long>(loop.plans_accepted()), static_cast<int>(loop.mode().mode), g_allocs);
    std::sort(us.begin(), us.end());
    auto pct = [&](double q) { return us[static_cast<std::size_t>(q * (us.size() - 1))]; };
    std::printf("tick compute [us]: p50=%.2f p95=%.2f p99=%.2f p99.9=%.2f max=%.2f  (RT 설정 없음, 참고값)\n", pct(0.5),
                pct(0.95), pct(0.99), pct(0.999), us.back());
    if (g_allocs != 0) {
        std::printf("FAIL: tick() allocated memory\n");
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
