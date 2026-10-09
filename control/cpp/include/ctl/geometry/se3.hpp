// SE(3) / SO(3) 기본 연산. control_layer/geometry/se3.py 의 1:1 포팅.
//
// 규약 (Python 과 동일)
//   - 쿼터니언은 (x, y, z, w) 순서, double.
//   - 회전 delta 는 회전 벡터 (axis-angle, rad).
//   - 회전 delta 의 적용은 월드 기준 왼쪽 곱: R_k = Exp(omega_k) * R_{k-1}
//
// Eigen::Quaterniond 는 쓰지 않는다. 생성자가 (w,x,y,z) 순서라 규약과 헷갈리기 쉽고,
// Python 과 연산 순서를 맞춰야 골든 테스트가 1e-9 안에 들어온다.
// 모든 타입은 고정 크기라 RT 경로에서 할당이 없다.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>

namespace ctl {

using Vec3 = std::array<double, 3>;
using Quat = std::array<double, 4>;  // x, y, z, w

inline constexpr double kEps = 1e-12;
inline constexpr double kSmallAngle = 1e-8;

// --------------------------------------------------------------------------
// Vec3
// --------------------------------------------------------------------------
inline Vec3 operator+(const Vec3& a, const Vec3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline Vec3 operator-(const Vec3& a, const Vec3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline Vec3 operator-(const Vec3& a) { return {-a[0], -a[1], -a[2]}; }
inline Vec3 operator*(const Vec3& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
inline Vec3 operator*(double s, const Vec3& a) { return {s * a[0], s * a[1], s * a[2]}; }
inline Vec3 operator/(const Vec3& a, double s) { return {a[0] / s, a[1] / s, a[2] / s}; }
inline Vec3 zeros3() { return {0.0, 0.0, 0.0}; }

inline double norm(const Vec3& v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }

// --------------------------------------------------------------------------
// quaternion
// --------------------------------------------------------------------------
inline Quat quat_identity() { return {0.0, 0.0, 0.0, 1.0}; }

inline double norm(const Quat& q) { return std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]); }

inline Quat quat_normalize(const Quat& q)
{
    const double n = norm(q);
    if (n < kEps) return quat_identity();
    return {q[0] / n, q[1] / n, q[2] / n, q[3] / n};
}

// a * b (b 를 먼저, a 를 나중에 적용)
inline Quat quat_mul(const Quat& a, const Quat& b)
{
    const double ax = a[0], ay = a[1], az = a[2], aw = a[3];
    const double bx = b[0], by = b[1], bz = b[2], bw = b[3];
    return {
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    };
}

inline Quat quat_conj(const Quat& q) { return {-q[0], -q[1], -q[2], q[3]}; }

// 회전 벡터 -> 쿼터니언
inline Quat exp_so3(const Vec3& omega)
{
    const double theta = norm(omega);
    if (theta < kSmallAngle) {
        return quat_normalize({omega[0] * 0.5, omega[1] * 0.5, omega[2] * 0.5, 1.0});
    }
    const Vec3 axis = omega / theta;
    const double s = std::sin(theta * 0.5);
    return {axis[0] * s, axis[1] * s, axis[2] * s, std::cos(theta * 0.5)};
}

// 쿼터니언 -> 회전 벡터 (|theta| <= pi 인 최단 회전)
inline Vec3 log_so3(const Quat& q_in)
{
    Quat q = quat_normalize(q_in);
    if (q[3] < 0.0) q = {-q[0], -q[1], -q[2], -q[3]};
    const Vec3 v{q[0], q[1], q[2]};
    const double nv = norm(v);
    if (nv < kSmallAngle) return 2.0 * v;
    const double theta = 2.0 * std::atan2(nv, q[3]);
    return v / nv * theta;
}

inline Quat slerp(const Quat& q0_in, const Quat& q1_in, double t)
{
    const Quat q0 = quat_normalize(q0_in);
    Quat q1 = quat_normalize(q1_in);
    double dot = q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3];
    if (dot < 0.0) {
        q1 = {-q1[0], -q1[1], -q1[2], -q1[3]};
        dot = -dot;
    }
    if (dot > 0.9995) {
        return quat_normalize({q0[0] + t * (q1[0] - q0[0]), q0[1] + t * (q1[1] - q0[1]),
                               q0[2] + t * (q1[2] - q0[2]), q0[3] + t * (q1[3] - q0[3])});
    }
    const double theta0 = std::acos(std::clamp(dot, -1.0, 1.0));
    const double sin0 = std::sin(theta0);
    const double s0 = std::sin((1.0 - t) * theta0) / sin0;
    const double s1 = std::sin(t * theta0) / sin0;
    return quat_normalize({s0 * q0[0] + s1 * q1[0], s0 * q0[1] + s1 * q1[1], s0 * q0[2] + s1 * q1[2],
                           s0 * q0[3] + s1 * q1[3]});
}

// --------------------------------------------------------------------------
// pose
// --------------------------------------------------------------------------
struct Pose {
    Vec3 p{0.0, 0.0, 0.0};
    Quat q{0.0, 0.0, 0.0, 1.0};

    bool is_finite() const
    {
        for (double v : p)
            if (!std::isfinite(v)) return false;
        for (double v : q)
            if (!std::isfinite(v)) return false;
        return true;
    }
};

// p' = p + dp,  R' = Exp(domega) * R
inline Pose apply_delta_world(const Pose& pose, const Vec3& dp, const Vec3& domega)
{
    return {pose.p + dp, quat_normalize(quat_mul(exp_so3(domega), pose.q))};
}

// a ⊖ b : b 에서 a 로 가는 월드 기준 delta
struct PoseDelta {
    Vec3 dp;
    Vec3 dw;
};

inline PoseDelta pose_minus(const Pose& a, const Pose& b)
{
    return {a.p - b.p, log_so3(quat_mul(a.q, quat_conj(b.q)))};
}

inline Pose pose_interp(const Pose& a, const Pose& b, double t)
{
    return {a.p + (b.p - a.p) * t, slerp(a.q, b.q, t)};
}

}  // namespace ctl
