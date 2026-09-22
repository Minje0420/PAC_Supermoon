// 측정 pose 이력 링버퍼. control_layer/state/pose_history.py 의 기록 부분.
//
// 빠른 경로는 기록만 한다. t_obs 시점 pose 조회(sample)는 느린 경로가 이 버퍼를 읽어서 한다
// (P2 에서 공유메모리로 옮긴다). 명령값이 아니라 측정값을 넣는다.
#pragma once

#include "ctl/geometry/se3.hpp"

#include <array>
#include <cstdint>

namespace ctl {

template <int Capacity = 2000>  // 1 kHz * 2 s
class PoseHistory {
public:
    struct Entry {
        std::int64_t t_ns;
        double pose[7];  // px, py, pz, qx, qy, qz, qw
    };

    void push(std::int64_t t_ns, const Pose& pose) noexcept
    {
        Entry& e = buf_[head_];
        e.t_ns = t_ns;
        e.pose[0] = pose.p[0];
        e.pose[1] = pose.p[1];
        e.pose[2] = pose.p[2];
        e.pose[3] = pose.q[0];
        e.pose[4] = pose.q[1];
        e.pose[5] = pose.q[2];
        e.pose[6] = pose.q[3];
        head_ = (head_ + 1) % Capacity;
        ++count_;
    }

    std::uint64_t count() const noexcept { return count_; }  // 누적 기록 수 (reader 가 겹침을 판정)
    int size() const noexcept { return count_ < Capacity ? static_cast<int>(count_) : Capacity; }
    static constexpr int capacity() noexcept { return Capacity; }

    // 가장 최근 것부터 i 번째 (0 = 최신)
    const Entry& recent(int i) const noexcept { return buf_[(head_ - 1 - i + 2 * Capacity) % Capacity]; }

private:
    std::array<Entry, Capacity> buf_{};
    int head_ = 0;  // 다음에 쓸 위치
    std::uint64_t count_ = 0;
};

}  // namespace ctl
