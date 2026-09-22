// 골든 테스트: Python ControlLoop 가 기록한 입력을 FastLoop 에 그대로 넣고 출력을 비교한다.
//
// 골든 데이터 생성:  (control/) ./.venv/bin/python tools/export_golden.py
// 기준 (docs/CPP_FAST_PATH.md §6): 위치·자세·블렌더 상태 1e-9, 모드·epoch·eef·play_t·클램프 횟수는 완전 일치.
#include "ctl/loop/fast_loop.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using json = nlohmann::json;
using namespace ctl;

namespace {

constexpr double kTol = 1e-9;

// 기록된 측정 상태를 순서대로 돌려주는 HAL
class ReplayHal : public HalClient {
public:
    std::vector<RobotState> queue;
    std::size_t idx = 0;
    Pose sent;
    int sent_eef = 0;
    int n_sent = 0;

    void load(const json& reads)
    {
        queue.clear();
        idx = 0;
        for (const auto& r : reads) {
            RobotState s;
            s.t_ns = r["t"].get<std::int64_t>();
            const auto& p = r["pose"];
            s.pose.p = {p[0], p[1], p[2]};
            s.pose.q = {p[3], p[4], p[5], p[6]};
            for (int i = 0; i < 6; ++i) s.wrench[i] = r["wrench"][i];
            s.ok = r["ok"];
            queue.push_back(s);
        }
    }

    RobotState read_state(std::int64_t) noexcept override
    {
        if (idx >= queue.size()) {
            ++idx;  // 호출 횟수가 기록보다 많다 -> 비교에서 잡힌다
            return RobotState{};
        }
        return queue[idx++];
    }

    void send_target(std::int64_t, const Pose& pose, int eef) noexcept override
    {
        sent = pose;
        sent_eef = eef;
        ++n_sent;
    }
};

FastConfig make_config(const json& c)
{
    FastConfig f;
    f.period_ns = c["period_ns"];
    f.mode.t_low_s = c["mode"]["t_low_s"];
    f.mode.t_hold_timeout_s = c["mode"]["t_hold_timeout_s"];
    f.mode.resume_rate = c["mode"]["resume_rate"];
    f.mode.t_exhausted_s = c["mode"]["t_exhausted_s"];
    f.rate_t_low_s = c["rate"]["t_low_s"];
    f.rate_ramp_up_s = c["rate"]["ramp_up_s"];
    f.rate_ramp_down_s = c["rate"]["ramp_down_s"];
    f.rate_t_exhausted_s = c["rate"]["t_exhausted_s"];
    f.filter_enabled = c["filter_enabled"];
    f.filter.min_cutoff_pos = c["filter"]["min_cutoff_pos"];
    f.filter.beta_pos = c["filter"]["beta_pos"];
    f.filter.min_cutoff_rot = c["filter"]["min_cutoff_rot"];
    f.filter.beta_rot = c["filter"]["beta_rot"];
    f.filter.d_cutoff = c["filter"]["d_cutoff"];
    const auto& a = c["admittance"];
    f.admittance.enabled = a["enabled"];
    for (int i = 0; i < 6; ++i) {
        f.admittance.M[i] = a["M"][i];
        f.admittance.D[i] = a["D"][i];
        f.admittance.K[i] = a["K"][i];
        f.admittance.deadband[i] = a["deadband"][i];
    }
    f.admittance.max_offset_p = a["max_offset_p"];
    f.admittance.max_offset_w = a["max_offset_w"];
    f.limiter.v_max = c["limiter"]["v_max"];
    f.limiter.a_max = c["limiter"]["a_max"];
    f.limiter.w_max = c["limiter"]["w_max"];
    f.limiter.alpha_max = c["limiter"]["alpha_max"];
    f.hal_fault_after = c["hal_fault_after"];
    f.hal_stale_after_ms = c["hal_stale_after_ms"];
    f.blend_mode = static_cast<BlendMode>(c["blend_mode"].get<int>());
    f.blend_tau_s = c["blend_tau"];
    f.max_corr_speed = c["max_corr_speed"];
    f.max_corr_ang_speed = c["max_corr_ang_speed"];
    f.safe_eef = c["safe_eef"];
    return f;
}

void make_plan(const json& j, TrackPlan& p)
{
    p = TrackPlan{};
    p.seq_id = j["seq_id"];
    p.snap_id = j["snap_id"];
    p.policy_id = j["policy_id"];
    p.epoch = j["epoch"];
    p.t_obs_ns = j["t_obs"];
    p.t_recv_ns = j["t_recv"];
    p.anchor_time_ns = j["anchor_time"];
    p.dt_ns = j["dt"];
    p.switch_time_ns = j["switch_time"];
    p.n = j["n"];
    for (std::uint32_t k = 0; k <= p.n; ++k) {
        for (int i = 0; i < 3; ++i) p.pos[k][i] = j["pos"][k * 3 + i];
        for (int i = 0; i < 4; ++i) p.quat[k][i] = j["quat"][k * 4 + i];
        p.eef[k] = j["eef"][k].get<int>();
    }
    for (std::uint32_t k = 0; k < p.n; ++k)
        for (int i = 0; i < 3; ++i) p.ang[k][i] = j["ang"][k * 3 + i];
    p.blend_mode = static_cast<BlendMode>(j["blend_mode"].get<int>());
    p.tau_s = j["tau"];
    p.max_corr_speed = j["max_corr_speed"];
    p.max_corr_ang_speed = j["max_corr_ang_speed"];
    p.safe_eef = j["safe_eef"].get<int>();
}

// 비교 결과 누적
struct Diff {
    double pos = 0, quat = 0, blend = 0, rate = 0;
    long ticks = 0;
    long first_fail = -1;
    std::string first_msg;

    void fail(long tick, const std::string& msg)
    {
        if (first_fail < 0) {
            first_fail = tick;
            first_msg = msg;
        }
    }
};

double max_abs(const double* a, const json& b, int n, int off = 0)
{
    double m = 0;
    for (int i = 0; i < n; ++i) m = std::fmax(m, std::fabs(a[i] - b[off + i].get<double>()));
    return m;
}

Diff run_scenario(const std::string& path)
{
    std::ifstream in(path);
    Diff d;
    if (!in) {
        d.fail(-1, "cannot open " + path);
        return d;
    }

    ReplayHal hal;
    std::unique_ptr<FastLoop> loop;
    TrackPlan plan;
    std::string line;
    long tick = 0;
    long trace_from = -1, trace_to = -1;
    if (const char* tr = std::getenv("CTL_GOLDEN_TRACE")) std::sscanf(tr, "%ld,%ld", &trace_from, &trace_to);
    while (std::getline(in, line)) {
        const json e = json::parse(line);
        const std::string ev = e["ev"];
        if (ev == "config") {
            loop = std::make_unique<FastLoop>(hal, make_config(e));
            continue;
        }
        hal.load(e["reads"]);
        const std::int64_t t = e["t"];

        if (ev == "setup") {
            loop->setup(t);
        } else if (ev == "resume") {
            const bool ok = loop->resume(t);
            if (ok != e["ret"].get<bool>()) d.fail(tick, "resume() return differs");
        } else if (ev == "tick") {
            loop->set_jitter_ms(e["jitter"]);
            const TrackPlan* pp = nullptr;
            if (!e["plan"].is_null()) {
                make_plan(e["plan"], plan);
                pp = &plan;
            }
            const TickResult r = loop->tick(t, pp);
            const json& o = e["out"];
            ++d.ticks;

            const double dp = max_abs(r.target.p.data(), o["target"], 3, 0);
            const double dq = max_abs(r.target.q.data(), o["target"], 4, 3);
            const BlendState& b = loop->blender().state;
            const double db = std::fmax(std::fmax(max_abs(b.e_p.data(), o["e_p"], 3), max_abs(b.de_p.data(), o["de_p"], 3)),
                                        std::fmax(max_abs(b.e_w.data(), o["e_w"], 3), max_abs(b.de_w.data(), o["de_w"], 3)));
            const double dr = std::fabs(loop->rate_scaler().rate - o["rate"].get<double>());
            d.pos = std::fmax(d.pos, dp);
            d.quat = std::fmax(d.quat, dq);
            d.blend = std::fmax(d.blend, db);
            d.rate = std::fmax(d.rate, dr);

            // CTL_GOLDEN_TRACE=시작틱,끝틱 이면 그 구간의 항목별 차이를 찍는다 (원인 추적용)
            if (trace_from >= 0 && tick >= trace_from && tick <= trace_to) {
                std::printf("    tick %ld plan=%d sw=%d mode=%d | dpos %.1e dq %.1e | e_p %.1e de_p %.1e e_w %.1e de_w %.1e\n",
                            tick, pp != nullptr, r.play.switched, int(r.mode), dp, dq, max_abs(b.e_p.data(), o["e_p"], 3),
                            max_abs(b.de_p.data(), o["de_p"], 3), max_abs(b.e_w.data(), o["e_w"], 3),
                            max_abs(b.de_w.data(), o["de_w"], 3));
                if (o.contains("play"))
                    std::printf("           play dq %.1e  filt dq %.1e  clamped %lu/%lu\n",
                                max_abs(r.play.pose.q.data(), o["play"], 4, 3), max_abs(r.filtered.q.data(), o["filt"], 4, 3),
                                (unsigned long)loop->limiter().n_clamped, (unsigned long)o["clamped"].get<std::uint64_t>());
            }

            std::ostringstream msg;
            if (dp > kTol || dq > kTol) msg << "target pose off by " << dp << " m / " << dq << " (quat)";
            else if (db > kTol) msg << "blender state off by " << db;
            else if (dr > kTol) msg << "rate off by " << dr;
            else if (r.eef != o["eef"].get<int>()) msg << "eef " << r.eef << " != " << o["eef"];
            else if (static_cast<int>(r.mode) != o["mode"].get<int>()) msg << "mode " << int(r.mode) << " != " << o["mode"];
            else if (r.epoch != o["epoch"].get<std::uint32_t>()) msg << "epoch " << r.epoch << " != " << o["epoch"];
            else if (loop->player().play_t_ns() != o["play_t"].get<std::int64_t>())
                msg << "play_t " << loop->player().play_t_ns() << " != " << o["play_t"];
            else if (loop->limiter().n_clamped != o["clamped"].get<std::uint64_t>())
                msg << "clamped " << loop->limiter().n_clamped << " != " << o["clamped"];
            else if (loop->player().n_switch() != o["n_switch"].get<std::uint64_t>())
                msg << "n_switch " << loop->player().n_switch() << " != " << o["n_switch"];
            if (!msg.str().empty()) d.fail(tick, msg.str());
            ++tick;
        }
        if (hal.idx != hal.queue.size()) d.fail(tick, "HAL read count differs in '" + ev + "'");
    }
    return d;
}

class Golden : public ::testing::TestWithParam<std::string> {};

TEST_P(Golden, MatchesPythonReference)
{
    const std::string path = std::string(CTL_GOLDEN_DIR) + "/" + GetParam() + ".jsonl";
    if (!std::ifstream(path)) GTEST_SKIP() << "golden 없음: control/ 에서 tools/export_golden.py 실행";
    const Diff d = run_scenario(path);
    std::printf("  %-20s ticks=%-5ld max|Δpos|=%.2e m  max|Δquat|=%.2e  max|Δblend|=%.2e  max|Δrate|=%.2e\n",
                GetParam().c_str(), d.ticks, d.pos, d.quat, d.blend, d.rate);
    EXPECT_EQ(d.first_fail, -1) << "tick " << d.first_fail << ": " << d.first_msg;
}

INSTANTIATE_TEST_SUITE_P(Scenarios, Golden,
                         ::testing::Values("user_example", "curve_tracking", "ai_stop_fault", "hal_fault_resume",
                                           "limiter_saturation", "relative_restart"),
                         [](const auto& info) { return info.param; });

}  // namespace
