// HAL 구현 뼈대 (C++). control_layer/hal_client/template_hal.py 대응.
//
// 새 로봇을 붙일 때 이 클래스를 상속해 **3 개**만 채운다.
//   connect()     : 기동 시 1 회 (비RT). 포트 열기, 서보 확인, 캘리브레이션 로드
//   poll_once()   : I/O 스레드. 로봇에서 읽어 FK + base→world 변환. t_ns = **실제로 읽은 시각**
//   write_once()  : I/O 스레드. world→base 변환 + IK + 명령 전송 + eef 출력
//
// 1 kHz 루프는 read_state / send_target 으로 **최신값 슬롯만** 읽고 쓴다. 버스가 느려도(예: Feetech
// 약 800 Hz) 제어 루프는 기다리지 않는다. I/O 스레드 주기는 capabilities().control_period_ns.
//
// HAL 이 맡는 것 (docs/CPP_FAST_PATH.md §9 결정 2·3, HAL_INTERFACE.md §6)
//   - 관절 공간 보호: 관절 한계, 측정 과속 정지, 서보 이상 → ok=false + note
//   - HAL 안의 리미터는 capabilities() 에 선언한 값보다 **넉넉하게** 둔다 (EE 속도 한계는 제어 계층이 정한다)
//   - Orientation::YawOnly 면 목표 자세에서 yaw 만 따르고 툴 축은 수직으로 유지한다
#pragma once

#include "ctl/hal/hal.hpp"

#include <atomic>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <type_traits>

namespace ctl {

// 단일 writer / 단일 reader 최신값 슬롯 (seqlock). 읽기·쓰기 모두 대기 없이 끝난다.
template <typename T>
class LatestSlot {
    static_assert(std::is_trivially_copyable_v<T>, "LatestSlot 은 memcpy 가능한 타입만");

public:
    void write(const T& v) noexcept
    {
        const std::uint64_t s = seq_.load(std::memory_order_relaxed);
        seq_.store(s + 1, std::memory_order_relaxed);  // 홀수 = 쓰는 중
        std::atomic_thread_fence(std::memory_order_release);
        std::memcpy(&data_, &v, sizeof(T));
        std::atomic_thread_fence(std::memory_order_release);
        seq_.store(s + 2, std::memory_order_release);
    }

    // 성공하면 true. 쓰는 도중이라 max_retries 안에 못 읽으면 false (이번엔 이전 값을 쓴다).
    bool read(T& out, int max_retries = 4) const noexcept
    {
        for (int i = 0; i < max_retries; ++i) {
            const std::uint64_t s1 = seq_.load(std::memory_order_acquire);
            if (s1 & 1u) continue;
            std::memcpy(&out, &data_, sizeof(T));
            std::atomic_thread_fence(std::memory_order_acquire);
            if (seq_.load(std::memory_order_relaxed) == s1) return true;
        }
        return false;
    }

    std::uint64_t version() const noexcept { return seq_.load(std::memory_order_acquire) / 2; }

private:
    std::atomic<std::uint64_t> seq_{0};
    T data_{};
};

class ThreadedHal : public HalClient {
public:
    explicit ThreadedHal(const RobotCapabilities& caps) : caps_(caps) {}
    ~ThreadedHal() override { stop(); }

    RobotCapabilities capabilities() const override { return caps_; }

    // 비RT: 연결 + I/O 스레드 기동. 제어 루프 시작 전에 부른다.
    bool start(std::string& err)
    {
        if (!connect(err)) return false;
        RobotState first;
        if (!poll_once(first)) {
            err = "first read failed";
            return false;
        }
        state_.write(first);
        running_.store(true);
        io_ = std::thread([this] { io_loop(); });
        return true;
    }

    void stop()
    {
        if (running_.exchange(false) && io_.joinable()) io_.join();
    }

    // ---- 1 kHz 루프에서 호출 (슬롯만 만진다) ----
    RobotState read_state(std::int64_t) noexcept override
    {
        state_.read(last_state_);  // 실패하면 직전 값 (t_ns 가 안 바뀌어 오래되면 제어 계층이 FAULT)
        return last_state_;
    }

    void send_target(std::int64_t now_ns, const Pose& pose, int eef) noexcept override
    {
        cmd_.write(Command{now_ns, pose, eef});
    }

    std::uint64_t io_cycles() const noexcept { return io_cycles_.load(std::memory_order_relaxed); }
    std::uint64_t io_errors() const noexcept { return io_errors_.load(std::memory_order_relaxed); }

protected:
    // ===== TODO: 로봇마다 채울 3 개 ============================================
    // 비RT. 실패하면 err 에 사유.
    virtual bool connect(std::string& err) = 0;
    // I/O 스레드. out.t_ns 는 실제로 읽은 시각, out.pose 는 월드 EEF pose.
    // 서보 에러·통신 실패면 false 를 돌려주거나 out.ok=false + note.
    virtual bool poll_once(RobotState& out) = 0;
    // I/O 스레드. IK 해가 없으면 조용히 넘기지 말고 false (다음 read_state 가 ok=false 로 알린다).
    // 사유를 알리려면 false 를 돌려주기 전에 report_write_error("ik_unreachable") 처럼 부른다.
    virtual bool write_once(const Pose& target, int eef) = 0;
    // ========================================================================

    // write_once 안에서만 부른다 (I/O 스레드). 부르지 않고 false 만 돌려주면 사유는 "write_failed".
    // 사유는 **다음 쓰기가 성공할 때까지** 매 상태에 ok=false 로 실린다.
    void report_write_error(const char* note) noexcept
    {
        std::strncpy(write_err_, note, sizeof(write_err_) - 1);
        write_err_[sizeof(write_err_) - 1] = '\0';
        write_reported_ = true;
    }

    static std::int64_t now_ns() noexcept
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    RobotCapabilities caps_;

private:
    struct Command {
        std::int64_t t_ns;
        Pose pose;
        int eef;
    };

    void io_loop()
    {
        const auto period = std::chrono::nanoseconds(caps_.control_period_ns > 0 ? caps_.control_period_ns : 1'000'000);
        auto next = std::chrono::steady_clock::now();
        std::uint64_t last_cmd = 0;
        while (running_.load(std::memory_order_relaxed)) {
            // 1) 최신 명령이 있으면 보낸다
            Command c;
            const std::uint64_t v = cmd_.version();
            if (v != last_cmd && cmd_.read(c)) {
                last_cmd = v;
                write_reported_ = false;
                if (write_once(c.pose, c.eef)) {
                    write_err_[0] = '\0';  // 쓰기가 성공해야 이상 상태가 풀린다
                } else {
                    io_errors_.fetch_add(1, std::memory_order_relaxed);
                    if (!write_reported_) report_write_error("write_failed");
                }
            }
            // 2) 상태를 읽어 슬롯에 둔다
            RobotState s;
            if (poll_once(s)) {
                // 쓰기 실패는 한 사이클만이 아니라 풀릴 때까지 알린다 (명령이 갱신되지 않아도 유지).
                // poll_once 가 이미 사유를 넣었다면 (관절 한계 등 로봇 쪽 이상) 그쪽을 우선한다.
                if (write_err_[0] != '\0') {
                    if (s.ok || s.note[0] == '\0') s.set_note(write_err_);
                    s.ok = false;
                }
                state_.write(s);
            } else {
                io_errors_.fetch_add(1, std::memory_order_relaxed);
                RobotState stale;  // 측정 시각은 그대로 둔다 -> 계속 실패하면 stale 판정도 같이 걸린다
                state_.read(stale);
                stale.ok = false;
                stale.set_note("read_failed");
                state_.write(stale);
            }
            io_cycles_.fetch_add(1, std::memory_order_relaxed);
            next += period;
            const auto now = std::chrono::steady_clock::now();
            if (next < now) next = now;  // 느린 트랜잭션 뒤에 밀린 주기를 몰아서 돌지 않는다
            std::this_thread::sleep_until(next);
        }
    }

    LatestSlot<RobotState> state_;
    LatestSlot<Command> cmd_;
    char write_err_[48] = "";      // I/O 스레드 전용. 비어 있지 않으면 쓰기 이상 상태
    bool write_reported_ = false;  // 이번 write_once 가 사유를 남겼는가
    RobotState last_state_;  // RT 스레드 전용
    std::atomic<bool> running_{false};
    std::atomic<std::uint64_t> io_cycles_{0};
    std::atomic<std::uint64_t> io_errors_{0};
    std::thread io_;
};

}  // namespace ctl
