#include "Entity/Face.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

#include "Entity/MeiCamera.hpp"

namespace {

// ==================== 基础向量操作 ====================

/** @brief 三维向量模长 */
inline float vecNorm(const cv::Point3f& p) {
    return std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
}

/** @brief 三维向量归一化；零向量返回零向量 */
inline cv::Point3f vecNormalize(const cv::Point3f& p) {
    const float n = vecNorm(p);
    if (n < 1e-9f) return {0.f, 0.f, 0.f};
    return {p.x / n, p.y / n, p.z / n};
}

/** @brief 三维向量点积 */
inline float vecDot(const cv::Point3f& a, const cv::Point3f& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

/** @brief 三维向量叉积 */
inline cv::Point3f vecCross(const cv::Point3f& a, const cv::Point3f& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

// ==================== 深度图取像素 ====================

/**
 * @brief 从深度图中读取一个像素的深度值（统一转换为 mm）
 * @param depth 深度图（CV_16U 或 CV_32F）
 * @param x,y   像素坐标
 * @param out   输出深度值（mm）
 * @return 成功返回 true；越界 / 无效值返回 false
 */
bool getDepthMM(const cv::Mat& depth, int x, int y, float& out) {
    if (x < 0 || y < 0 || x >= depth.cols || y >= depth.rows) return false;
    if (depth.type() == CV_16U) {
        const uint16_t v = depth.at<uint16_t>(y, x);
        if (v == 0) return false;
        out = static_cast<float>(v);
        return true;
    }
    if (depth.type() == CV_32F) {
        const float v = depth.at<float>(y, x);
        if (v <= 0.f) return false;
        // 部分相机输出单位为米，此处统一转成毫米
        out = (v < 10.f) ? v * 1000.f : v;
        return true;
    }
    return false;
}

// ==================== 从 mask 提取有序 4 角点 ====================

/**
 * @brief 提取 mask 的最大外轮廓并近似为四边形
 *        输出顺序固定为：左上、右上、右下、左下
 * @param mask8u 8 位单通道 mask
 * @param out    4 个有序角点（图像坐标）
 */
bool getOrderedQuadCorners(const cv::Mat& mask8u,
                           std::vector<cv::Point2f>& out)
{
    out.clear();
    if (mask8u.empty()) return false;

    // 1. 找所有外轮廓
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask8u, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty()) return false;

    // 2. 取面积最大的那个轮廓
    auto it = std::max_element(
        contours.begin(), contours.end(),
        [](const std::vector<cv::Point>& a, const std::vector<cv::Point>& b) {
            return cv::contourArea(a) < cv::contourArea(b);
        });
    if (it == contours.end() || cv::contourArea(*it) < 100.0) return false;

    // 3. 依次尝试多个 epsilon，寻找最像四边形的近似
    std::vector<cv::Point> approx;
    const double peri = cv::arcLength(*it, true);
    for (double r : {0.02, 0.03, 0.05, 0.08, 0.12}) {
        cv::approxPolyDP(*it, approx, r * peri, true);
        if (approx.size() == 4) break;
    }

    std::vector<cv::Point2f> pts;
    pts.reserve(4);
    if (approx.size() == 4) {
        for (const auto& p : approx)
            pts.emplace_back(static_cast<float>(p.x),
                             static_cast<float>(p.y));
    } else {
        // 退化情况：使用 minAreaRect 的四个角
        cv::RotatedRect rr = cv::minAreaRect(*it);
        cv::Point2f c4[4];
        rr.points(c4);
        for (int i = 0; i < 4; ++i) pts.push_back(c4[i]);
    }

    // 4. 按 x+y / x-y 的极值给 4 个点排序
    std::vector<float> sum(4), diff(4);
    for (int i = 0; i < 4; ++i) {
        sum[i]  = pts[i].x + pts[i].y;
        diff[i] = pts[i].x - pts[i].y;
    }
    out.resize(4);
    out[0] = pts[std::min_element(sum.begin(),  sum.end())  - sum.begin()];  // 左上
    out[2] = pts[std::max_element(sum.begin(),  sum.end())  - sum.begin()];  // 右下
    out[1] = pts[std::max_element(diff.begin(), diff.end()) - diff.begin()]; // 右上
    out[3] = pts[std::min_element(diff.begin(), diff.end()) - diff.begin()]; // 左下
    return true;
}

// ==================== 像素反投影到 3D ====================

/**
 * @brief 把一个图像像素反投影成相机坐标系下的 3D 点
 *        使用 5x5 邻域深度中值抗噪，要求至少 5 个有效深度
 */
bool backprojectPixel(const MeiCamera& cam, const cv::Mat& depth,
                      float u, float v, cv::Point3f& out3d)
{
    const int x = static_cast<int>(std::lround(u));
    const int y = static_cast<int>(std::lround(v));

    std::vector<float> vals;
    vals.reserve(25);
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            float z = 0.f;
            if (getDepthMM(depth, x + dx, y + dy, z))
                vals.push_back(z);
        }
    }
    if (vals.size() < 5) return false;

    // 用中值作为该像素的深度，抑制噪点
    std::nth_element(vals.begin(), vals.begin() + vals.size() / 2, vals.end());
    const float z = vals[vals.size() / 2];
    if (z <= 0.f) return false;

    out3d.x = (u - cam.intr.ppx) * z / cam.intr.fx;
    out3d.y = (v - cam.intr.ppy) * z / cam.intr.fy;
    out3d.z = z;
    return true;
}

// ==================== 用 PnP 解立方体体心 ====================

/**
 * @brief 通过 solvePnP 求解立方体的体心与面中心（相机坐标系）
 *
 * 模型坐标：可见面 z = 0，外法向量指向 +z，体心在 (0, 0, -half)。
 * corners 顺序：左上、右上、右下、左下。
 *
 * @param center_cam       输出的体心（相机坐标系）
 * @param face_center_cam  输出的面中心（即 tvec，相机坐标系）
 */
bool solveCubeCenterByPnPImpl(const MeiCamera& cam,
                              const std::vector<cv::Point2f>& corners,
                              float cubeEdge,
                              cv::Point3f& center_cam,
                              cv::Point3f& face_center_cam)
{
    if (corners.size() != 4) return false;
    if (cam.intr.fx <= 1e-6f || cam.intr.fy <= 1e-6f) return false;

    const double half = static_cast<double>(cubeEdge) * 0.5;

    // 立方体坐标系下的 4 个可见面角点（原点即面中心）
    std::vector<cv::Point3f> objPts = {
        {static_cast<float>(-half), static_cast<float>( half), 0.f},  // 左上
        {static_cast<float>( half), static_cast<float>( half), 0.f},  // 右上
        {static_cast<float>( half), static_cast<float>(-half), 0.f},  // 右下
        {static_cast<float>(-half), static_cast<float>(-half), 0.f},  // 左下
    };

    cv::Mat K = (cv::Mat_<double>(3, 3) <<
        cam.intr.fx, 0.0,         cam.intr.ppx,
        0.0,         cam.intr.fy, cam.intr.ppy,
        0.0,         0.0,         1.0);

    cv::Mat rvec, tvec;
    bool ok = false;
    try {
        ok = cv::solvePnP(objPts, corners, K, cv::noArray(),
                          rvec, tvec, false, cv::SOLVEPNP_IPPE_SQUARE);
    } catch (const cv::Exception&) {
        ok = false;
    }
    if (!ok) {
        ok = cv::solvePnP(objPts, corners, K, cv::noArray(),
                          rvec, tvec, false, cv::SOLVEPNP_ITERATIVE);
    }
    if (!ok) return false;

    cv::Matx33d R;
    cv::Rodrigues(rvec, R);

    const cv::Vec3d t(tvec.at<double>(0),
                      tvec.at<double>(1),
                      tvec.at<double>(2));

    // ---- 面中心 = tvec（objPts 原点即面中心） ----
    if (!std::isfinite(t[0]) || !std::isfinite(t[1]) || !std::isfinite(t[2]))
        return false;
    face_center_cam = cv::Point3f(static_cast<float>(t[0]),
                                  static_cast<float>(t[1]),
                                  static_cast<float>(t[2]));

    // ---- 体心 = R * (0, 0, -half) + t ----
    const cv::Vec3d cobj(0.0, 0.0, -half);
    const cv::Vec3d ccam = R * cobj + t;
    if (!std::isfinite(ccam[0]) ||
        !std::isfinite(ccam[1]) ||
        !std::isfinite(ccam[2]))
        return false;

    center_cam = cv::Point3f(static_cast<float>(ccam[0]),
                             static_cast<float>(ccam[1]),
                             static_cast<float>(ccam[2]));
    return true;
}

} // namespace

// ============================================================
// Face 成员函数实现
// ============================================================

bool Face::fitPCA(const std::vector<cv::Point3f>& pts, int minPoints) {
    // 点数不足直接失败
    if (static_cast<int>(pts.size()) < minPoints) return false;

    // -------- 1. 计算均值 --------
    double mx = 0.0, my = 0.0, mz = 0.0;
    for (const auto& p : pts) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
            return false;
        mx += p.x; my += p.y; mz += p.z;
    }
    const double invN = 1.0 / static_cast<double>(pts.size());
    mx *= invN; my *= invN; mz *= invN;

    // -------- 2. 构造 3x3 协方差矩阵 --------
    double sxx = 0, sxy = 0, sxz = 0, syy = 0, syz = 0, szz = 0;
    for (const auto& p : pts) {
        const double dx = p.x - mx;
        const double dy = p.y - my;
        const double dz = p.z - mz;
        sxx += dx * dx; sxy += dx * dy; sxz += dx * dz;
        syy += dy * dy; syz += dy * dz; szz += dz * dz;
    }
    sxx *= invN; sxy *= invN; sxz *= invN;
    syy *= invN; syz *= invN; szz *= invN;

    cv::Matx33d C(sxx, sxy, sxz,
                  sxy, syy, syz,
                  sxz, syz, szz);

    // -------- 3. 特征分解（特征值从大到小） --------
    cv::Mat eval, evec;
    if (!cv::eigen(cv::Mat(C), eval, evec)) return false;

    // 行 0 = 最大特征值方向（平面内主轴）
    // 行 2 = 最小特征值方向（平面法向量）
    n_cam_ = cv::Point3f(static_cast<float>(evec.at<double>(2, 0)),
                         static_cast<float>(evec.at<double>(2, 1)),
                         static_cast<float>(evec.at<double>(2, 2)));
    e_pca_ = cv::Point3f(static_cast<float>(evec.at<double>(0, 0)),
                         static_cast<float>(evec.at<double>(0, 1)),
                         static_cast<float>(evec.at<double>(0, 2)));

    n_cam_ = vecNormalize(n_cam_);
    e_pca_ = vecNormalize(e_pca_);
    if (vecNorm(n_cam_) < 1e-6f || vecNorm(e_pca_) < 1e-6f) return false;

    // -------- 4. 让法向量朝向相机（相机在原点） --------
    const cv::Point3f centroid(static_cast<float>(mx),
                               static_cast<float>(my),
                               static_cast<float>(mz));
    if (vecDot(n_cam_, centroid) > 0.f) {
        n_cam_ = -n_cam_;
    }

    valid_ = true;
    return true;
}

void Face::transformNormalToRobot(const cv::Mat_<float>& R_c2r) {
    // 相机坐标系法向量 -> 机器人坐标系
    cv::Mat_<float> nv = (cv::Mat_<float>(3, 1)
                          << n_cam_.x, n_cam_.y, n_cam_.z);
    cv::Mat_<float> nr = R_c2r * nv;
    n_r_ = vecNormalize({nr(0), nr(1), nr(2)});

    // up_score 越大说明越接近顶面
    up_score_ = std::abs(n_r_.y);
}

bool Face::extractCorners() {
    has_corners_ = getOrderedQuadCorners(mask8u_, corners_) && corners_.size() == 4;
    return has_corners_;
}

bool Face::solveCubeCenterByPnP(const MeiCamera& cam, float cubeEdge) {
    if (!has_corners_) {
        has_pnp_center_      = false;
        has_pnp_face_center_ = false;
        return false;
    }
    has_pnp_center_ = solveCubeCenterByPnPImpl(cam, corners_, cubeEdge,
                                               pnp_center_cam_,
                                               pnp_face_center_cam_);
    has_pnp_face_center_ = has_pnp_center_;
    return has_pnp_center_;
}

bool Face::deriveCubeCenterFromNormal(float half, cv::Point3f& center_cam) const {
    // 需要 PCA 拟合成功 + PnP 面中心已解出
    if (!valid_ || !has_pnp_face_center_) return false;

    // 体心 = 面中心 - half * n_cam
    // 理由：n_cam 已朝向相机；体心位于面中心背对相机的方向
    center_cam.x = pnp_face_center_cam_.x - half * n_cam_.x;
    center_cam.y = pnp_face_center_cam_.y - half * n_cam_.y;
    center_cam.z = pnp_face_center_cam_.z - half * n_cam_.z;

    if (!std::isfinite(center_cam.x) ||
        !std::isfinite(center_cam.y) ||
        !std::isfinite(center_cam.z))
        return false;
    return true;
}

bool Face::computeInplaneDirFromCorners(const MeiCamera& cam,
                                        const cv::Mat& depth,
                                        cv::Point3f& dir_out) const
{
    if (!has_corners_ || corners_.size() != 4) return false;

    // 把 4 个图像角点反投影到 3D
    std::vector<cv::Point3f> c3d(4);
    for (int i = 0; i < 4; ++i) {
        if (!backprojectPixel(cam, depth, corners_[i].x, corners_[i].y, c3d[i]))
            return false;
    }

    // 上边 + 下边平均，抵消单边噪声
    const cv::Point3f e_top = c3d[1] - c3d[0];   // 左上 -> 右上
    const cv::Point3f e_bot = c3d[2] - c3d[3];   // 左下 -> 右下

    cv::Point3f e = e_top + e_bot;
    if (vecNorm(e) < 1e-6f) return false;

    dir_out = vecNormalize(e);
    return true;
}