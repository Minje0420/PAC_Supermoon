// SO-arm 기구학 + yaw_only IK (C++). Python 쪽 so_arm/yaw_only_ik.py 의 1:1 포팅.
//
// 규약
//   - 관절 순서: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll (rad)
//   - 툴이 수직 아래를 향하는 자세 = 쿼터니언 (0,0,0,1). 거기에 월드 z 회전(yaw)만 얹는다.
//   - 외부 라이브러리 없음 (제어 계층 cpp 와 같은 방침). 고정 크기 배열만 쓴다 -> RT 경로에서 할당 없음.
//
// 기구 사슬 상수는 so_arm_model.hpp 에 있다 (URDF 에서 자동 생성).
#pragma once

#include "so_arm_model.hpp"

#include <array>
#include <cmath>
#include <cstddef>

namespace so_arm {

using Vec3 = std::array<double, 3>;
using Mat3 = std::array<double, 9>;  // 행 우선: R[3*r + c]
using Joints = std::array<double, kNumJoints>;

// URDF 원본 관절 한계 [rad] (ik_solver_v7.py 와 같은 값)
inline constexpr double kLimitLo[kNumJoints] = {-1.91986, -1.74533, -1.69, -1.65806, -2.74385};
inline constexpr double kLimitHi[kNumJoints] = {1.91986, 1.74533, 1.69, 1.65806, 2.84121};
inline constexpr double kLimitMargin = 0.90;  // 물리 한계의 90% 만 쓴다

// --------------------------------------------------------------------------
// 작은 선형대수
// --------------------------------------------------------------------------
// Vec3 연산 (제어 계층 ctl:: 쪽에도 같은 것이 있지만 네임스페이스가 다르다)
inline Vec3 operator+(const Vec3& a, const Vec3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline Vec3 operator-(const Vec3& a, const Vec3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline Vec3 operator*(const Vec3& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
inline Vec3 operator/(const Vec3& a, double s) { return {a[0] / s, a[1] / s, a[2] / s}; }
inline double norm3(const Vec3& v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }

inline Mat3 mat_identity() { return {1, 0, 0, 0, 1, 0, 0, 0, 1}; }

inline Mat3 mat_mul(const Mat3& a, const Mat3& b)
{
    Mat3 c{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) s += a[3 * i + k] * b[3 * k + j];
            c[3 * i + j] = s;
        }
    return c;
}

inline Vec3 mat_apply(const Mat3& R, const Vec3& v)
{
    return {R[0] * v[0] + R[1] * v[1] + R[2] * v[2],
            R[3] * v[0] + R[4] * v[1] + R[5] * v[2],
            R[6] * v[0] + R[7] * v[1] + R[8] * v[2]};
}

inline Mat3 mat_transpose(const Mat3& a)
{
    return {a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]};
}

// URDF 규약: R = Rz(yaw) * Ry(pitch) * Rx(roll)
inline Mat3 mat_from_rpy(double r, double p, double y)
{
    const double cr = std::cos(r), sr = std::sin(r);
    const double cp = std::cos(p), sp = std::sin(p);
    const double cy = std::cos(y), sy = std::sin(y);
    return {cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
            sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
            -sp,     cp * sr,                cp * cr};
}

// 축 회전 (Rodrigues). 축은 단위벡터로 들어온다고 본다.
inline Mat3 mat_from_axis_angle(const double axis[3], double th)
{
    const double c = std::cos(th), s = std::sin(th), t = 1.0 - c;
    const double x = axis[0], y = axis[1], z = axis[2];
    return {t * x * x + c,     t * x * y - s * z, t * x * z + s * y,
            t * x * y + s * z, t * y * y + c,     t * y * z - s * x,
            t * x * z - s * y, t * y * z + s * x, t * z * z + c};
}

inline Mat3 mat_rot_z(double yaw)
{
    const double c = std::cos(yaw), s = std::sin(yaw);
    return {c, -s, 0, s, c, 0, 0, 0, 1};
}

// 회전행렬 -> 회전벡터 (axis * angle)
inline Vec3 rotvec_from_matrix(const Mat3& R)
{
    const double tr = R[0] + R[4] + R[8];
    double c = (tr - 1.0) * 0.5;
    c = c > 1.0 ? 1.0 : (c < -1.0 ? -1.0 : c);
    const double th = std::acos(c);
    const Vec3 v{R[7] - R[5], R[2] - R[6], R[3] - R[1]};
    if (th < 1e-8) return {v[0] * 0.5, v[1] * 0.5, v[2] * 0.5};
    if (th > 3.14149) {  // 180도 근처
        Vec3 a{std::sqrt(std::fmax(R[0] * 0.5 + 0.5, 0.0)),
               std::sqrt(std::fmax(R[4] * 0.5 + 0.5, 0.0)),
               std::sqrt(std::fmax(R[8] * 0.5 + 0.5, 0.0))};
        int k = (a[0] >= a[1] && a[0] >= a[2]) ? 0 : (a[1] >= a[2] ? 1 : 2);
        const double sign = v[k] < 0.0 ? -1.0 : 1.0;
        const double n = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        return {a[0] / n * th * sign, a[1] / n * th * sign, a[2] / n * th * sign};
    }
    const double k = th / (2.0 * std::sin(th));
    return {v[0] * k, v[1] * k, v[2] * k};
}

// 회전행렬 -> 쿼터니언 (x, y, z, w) — 제어 계층 규약과 같은 순서
inline std::array<double, 4> quat_from_matrix(const Mat3& R)
{
    const double tr = R[0] + R[4] + R[8];
    if (tr > 0.0) {
        const double s = std::sqrt(tr + 1.0) * 2.0;
        return {(R[7] - R[5]) / s, (R[2] - R[6]) / s, (R[3] - R[1]) / s, 0.25 * s};
    }
    const int i = (R[0] >= R[4] && R[0] >= R[8]) ? 0 : (R[4] >= R[8] ? 1 : 2);
    const int j = (i + 1) % 3, k = (i + 2) % 3;
    const double s = std::sqrt(1.0 + R[4 * i] - R[4 * j] - R[4 * k]) * 2.0;
    std::array<double, 4> q{};
    q[i] = 0.25 * s;
    q[j] = (R[3 * j + i] + R[3 * i + j]) / s;
    q[k] = (R[3 * k + i] + R[3 * i + k]) / s;
    q[3] = (R[3 * k + j] - R[3 * j + k]) / s;
    return q;
}

// 쿼터니언 (x,y,z,w) 에서 수직축 회전(yaw)만 뽑는다. 기울기 성분은 버린다.
inline double yaw_from_quat(const std::array<double, 4>& q)
{
    const double x = q[0], y = q[1], z = q[2], w = q[3];
    const double ax = 1.0 - 2.0 * (y * y + z * z);  // 툴 x 축을 월드에서 본 것
    const double ay = 2.0 * (x * y + z * w);
    return std::atan2(ay, ax);
}

// --------------------------------------------------------------------------
// FK
// --------------------------------------------------------------------------
struct Frame {
    Mat3 R = mat_identity();
    Vec3 p{0.0, 0.0, 0.0};
};

// 관절값 -> TCP frame (로봇 base 기준)
inline Frame forward_kinematics(const Joints& q)
{
    Frame f;
    for (const Segment& s : kChain) {
        const Mat3 Rf = mat_from_rpy(s.rpy[0], s.rpy[1], s.rpy[2]);
        const Vec3 t{s.xyz[0], s.xyz[1], s.xyz[2]};
        f.p = f.p + mat_apply(f.R, t);
        f.R = mat_mul(f.R, Rf);
        if (s.joint_index >= 0) {
            f.R = mat_mul(f.R, mat_from_axis_angle(s.axis, q[static_cast<std::size_t>(s.joint_index)]));
        }
    }
    return f;
}

// 툴이 향하는 단위벡터 (수직 아래면 {0,0,-1})
inline Vec3 tool_direction(const Joints& q)
{
    const Frame f = forward_kinematics(q);
    return {-f.R[2], -f.R[5], -f.R[8]};
}

// --------------------------------------------------------------------------
// yaw_only IK
// --------------------------------------------------------------------------
enum class IkStatus : int {
    Ok = 0,
    Unreachable = 1,     // 팔이 닿지 않는다
    YawOutOfRange = 2,   // wrist_roll 한계 -> 그 yaw 를 만들 수 없다
    JointLimit = 3,      // 다른 관절이 한계에 걸렸다
};

inline const char* ik_status_note(IkStatus s)
{
    switch (s) {
        case IkStatus::Ok: return "";
        case IkStatus::Unreachable: return "ik_unreachable";
        case IkStatus::YawOutOfRange: return "yaw_out_of_range";
        case IkStatus::JointLimit: return "ik_joint_limit";
    }
    return "ik_failed";
}

struct IkResult {
    Joints q{};
    bool ok = false;
    double pos_err = 0.0;  // [m]
    double rot_err = 0.0;  // [rad]
    int iterations = 0;
    IkStatus status = IkStatus::Ok;
};

struct IkConfig {
    double damping = 0.05;
    double rot_weight = 0.5;   // 1 rad 과 1 m 를 같은 크기로 보지 않게
    double pos_tol = 3e-4;     // 0.3 mm
    double rot_tol = 5e-3;     // 0.3 도
    double max_step = 0.15;    // 한 반복의 관절 변화 상한 [rad]
    int max_iter = 60;
};

inline double joint_lo(std::size_t i)
{
    const double c = (kLimitLo[i] + kLimitHi[i]) * 0.5;
    return c - (kLimitHi[i] - kLimitLo[i]) * 0.5 * kLimitMargin;
}
inline double joint_hi(std::size_t i)
{
    const double c = (kLimitLo[i] + kLimitHi[i]) * 0.5;
    return c + (kLimitHi[i] - kLimitLo[i]) * 0.5 * kLimitMargin;
}

inline Joints clamp_joints(const Joints& q)
{
    Joints out = q;
    for (std::size_t i = 0; i < kNumJoints; ++i) {
        const double lo = joint_lo(i), hi = joint_hi(i);
        out[i] = out[i] < lo ? lo : (out[i] > hi ? hi : out[i]);
    }
    return out;
}

inline bool at_limit(const Joints& q, std::size_t i, double eps = 1e-3)
{
    return q[i] <= joint_lo(i) + eps || q[i] >= joint_hi(i) - eps;
}

// 6x6 선형계 A x = b (부분 피벗 가우스 소거). 실패하면 false.
inline bool solve6(double A[6][6], const double b[6], double x[6])
{
    double M[6][7];
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) M[i][j] = A[i][j];
        M[i][6] = b[i];
    }
    for (int c = 0; c < 6; ++c) {
        int piv = c;
        for (int r = c + 1; r < 6; ++r)
            if (std::fabs(M[r][c]) > std::fabs(M[piv][c])) piv = r;
        if (std::fabs(M[piv][c]) < 1e-15) return false;
        if (piv != c)
            for (int j = c; j < 7; ++j) std::swap(M[c][j], M[piv][j]);
        for (int r = c + 1; r < 6; ++r) {
            const double f = M[r][c] / M[c][c];
            for (int j = c; j < 7; ++j) M[r][j] -= f * M[c][j];
        }
    }
    for (int i = 5; i >= 0; --i) {
        double s = M[i][6];
        for (int j = i + 1; j < 6; ++j) s -= M[i][j] * x[j];
        x[i] = s / M[i][i];
    }
    return true;
}

// 위치 + yaw 를 만족하는 관절값. q_init 은 반드시 **직전 해**를 넣는다.
inline IkResult solve_yaw_only(const Vec3& p_target, double yaw, const Joints& q_init,
                               const IkConfig& cfg = IkConfig{})
{
    IkResult res;
    Joints q = clamp_joints(q_init);
    const Mat3 R_goal = mat_rot_z(yaw);
    const double w = cfg.rot_weight;

    double J[6][kNumJoints];
    const double eps = 1e-5;

    for (res.iterations = 1; res.iterations <= cfg.max_iter; ++res.iterations) {
        const Frame f = forward_kinematics(q);
        const Vec3 e_pos = p_target - f.p;
        const Vec3 e_rot = rotvec_from_matrix(mat_mul(R_goal, mat_transpose(f.R)));
        const double np = std::sqrt(e_pos[0] * e_pos[0] + e_pos[1] * e_pos[1] + e_pos[2] * e_pos[2]);
        const double nr = std::sqrt(e_rot[0] * e_rot[0] + e_rot[1] * e_rot[1] + e_rot[2] * e_rot[2]);
        if (np < cfg.pos_tol && nr < cfg.rot_tol) break;

        // 수치 야코비안 (FK 를 관절 수만큼 더 부른다)
        for (std::size_t i = 0; i < kNumJoints; ++i) {
            Joints qp = q;
            qp[i] += eps;
            const Frame fp = forward_kinematics(qp);
            const Vec3 dp = (fp.p - f.p) / eps;
            const Vec3 dr = rotvec_from_matrix(mat_mul(fp.R, mat_transpose(f.R))) / eps;
            J[0][i] = dp[0];        J[1][i] = dp[1];        J[2][i] = dp[2];
            J[3][i] = dr[0] * w;    J[4][i] = dr[1] * w;    J[5][i] = dr[2] * w;
        }

        const double lam = cfg.damping + 0.05 * np;
        double A[6][6];
        for (int r = 0; r < 6; ++r)
            for (int c = 0; c < 6; ++c) {
                double s = 0.0;
                for (std::size_t k = 0; k < kNumJoints; ++k) s += J[r][k] * J[c][k];
                A[r][c] = s + (r == c ? lam * lam : 0.0);
            }
        const double b[6] = {e_pos[0], e_pos[1], e_pos[2], e_rot[0] * w, e_rot[1] * w, e_rot[2] * w};
        double y[6];
        if (!solve6(A, b, y)) break;

        Joints dq{};
        double n2 = 0.0;
        for (std::size_t i = 0; i < kNumJoints; ++i) {
            double s = 0.0;
            for (int r = 0; r < 6; ++r) s += J[r][i] * y[r];
            dq[i] = s;
            n2 += s * s;
        }
        const double n = std::sqrt(n2);
        if (n > cfg.max_step)
            for (std::size_t i = 0; i < kNumJoints; ++i) dq[i] *= cfg.max_step / n;
        for (std::size_t i = 0; i < kNumJoints; ++i) q[i] += dq[i];
        q = clamp_joints(q);
    }

    const Frame f = forward_kinematics(q);
    const Vec3 ep = p_target - f.p;
    const Vec3 er = rotvec_from_matrix(mat_mul(R_goal, mat_transpose(f.R)));
    res.q = q;
    res.pos_err = std::sqrt(ep[0] * ep[0] + ep[1] * ep[1] + ep[2] * ep[2]);
    res.rot_err = std::sqrt(er[0] * er[0] + er[1] * er[1] + er[2] * er[2]);
    res.ok = res.pos_err < cfg.pos_tol * 3.0 && res.rot_err < cfg.rot_tol * 3.0;
    if (!res.ok) {
        if (at_limit(q, 4)) res.status = IkStatus::YawOutOfRange;
        else {
            bool other = false;
            for (std::size_t i = 0; i < 4; ++i) other = other || at_limit(q, i);
            res.status = other ? IkStatus::JointLimit : IkStatus::Unreachable;
        }
    }
    return res;
}

}  // namespace so_arm
