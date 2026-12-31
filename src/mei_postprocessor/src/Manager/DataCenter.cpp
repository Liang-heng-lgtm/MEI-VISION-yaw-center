#include "Manager/DataCenter.hpp"
#include "Entity/Face.hpp" 
#include <type_traits>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <limits>

namespace {

// ==================== 常量 ====================
constexpr float kCubeEdgeMM        = 200.0f;  // 立方体边长（mm）
constexpr int   kStride            = 2;       // 点云下采样步长
constexpr int   kMaxPoints         = 4000;    // 点云上限
constexpr float kTopUpThreshold    = 0.5f;    // 顶面判定：up_score 阈值
constexpr float kPerpFaceThreshold = 0.55f;   // 两面近似垂直的 |dot| 阈值

const float kNaN = std::numeric_limits<float>::quiet_NaN();

// ==================== 基础向量操作 ====================
inline float vecNorm(const cv::Point3f& p) {
    return std::sqrt(p.x*p.x + p.y*p.y + p.z*p.z);
}

inline cv::Point3f vecNormalize(const cv::Point3f& p) {
    const float n = vecNorm(p);
    if (n < 1e-9f) return {0.f, 0.f, 0.f};
    return {p.x / n, p.y / n, p.z / n};
}

inline float vecDot(const cv::Point3f& a, const cv::Point3f& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline cv::Point3f vecCross(const cv::Point3f& a, const cv::Point3f& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

// ==================== 相机 -> 机器人旋转 ====================
// 显式转成 CV_32F，避免 MatExpr 提升精度造成的类型混淆
inline cv::Mat_<float> cameraToRobotRotation(const MeiCamera& cam) {
    cv::Mat R = cv::Mat(cam.rollRotateMatrix_) *
                cv::Mat(cam.yawRotateMatrix_)  *
                cv::Mat(cam.pitchRotateMatrix_);
    cv::Mat_<float> Rf;
    R.convertTo(Rf, CV_32F);
    return Rf;
}

// ==================== 深度图取像素 ====================
inline bool getDepthMM(const cv::Mat& depth, int x, int y, float& out) {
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
        out = (v < 10.f) ? v * 1000.f : v;
        return true;
    }
    return false;
}

// ==================== mask -> 相机坐标系点云 ====================
std::vector<cv::Point3f> extractPoints(const Objection& obj,
                                       const cv::Mat& depth,
                                       const MeiCamera& cam)
{
    std::vector<cv::Point3f> pts;
    if (obj.maskRoi_.empty() || depth.empty()) return pts;

    // 把 mask 统一转换成 8U
    cv::Mat mask = obj.maskRoi_;
    if (mask.type() == CV_32F) {
        double mn = 0.0, mx = 0.0;
        cv::minMaxLoc(mask, &mn, &mx);
        if (mx <= 1.0) mask.convertTo(mask, CV_8U, 255.0);
        else           mask.convertTo(mask, CV_8U);
    } else if (mask.type() != CV_8U) {
        mask.convertTo(mask, CV_8U);
    }
    if (mask.rows <= 0 || mask.cols <= 0) return pts;

    // 判断 mask 是不是已经是对齐全图尺寸
    const bool fullSize = (mask.size() == depth.size());

    const cv::Rect2f rect = obj.graphRect();
    const int x0 = fullSize ? 0 : static_cast<int>(std::round(rect.x));
    const int y0 = fullSize ? 0 : static_cast<int>(std::round(rect.y));

    // 非全图 mask：如果尺寸不匹配 ROI，则缩放
    if (!fullSize) {
        const int w = static_cast<int>(std::round(rect.width));
        const int h = static_cast<int>(std::round(rect.height));
        if (w > 0 && h > 0 && (mask.cols != w || mask.rows != h)) {
            cv::Mat resized;
            cv::resize(mask, resized, cv::Size(w, h), 0, 0, cv::INTER_NEAREST);
            mask = resized;
        }
    }

    const auto& intr = cam.intr;
    if (intr.fx <= 1e-6f || intr.fy <= 1e-6f) return pts;

    pts.reserve(kMaxPoints);

    // 逐像素采样并反投影
    for (int v = 0; v < mask.rows; v += kStride) {
        const uchar* mrow = mask.ptr<uchar>(v);
        const int y = y0 + v;
        for (int u = 0; u < mask.cols; u += kStride) {
            if (mrow[u] == 0) continue;
            const int x = x0 + u;
            float z = 0.f;
            if (!getDepthMM(depth, x, y, z)) continue;

            const float X = (x - intr.ppx) * z / intr.fx;
            const float Y = (y - intr.ppy) * z / intr.fy;
            pts.emplace_back(X, Y, z);

            if (static_cast<int>(pts.size()) >= kMaxPoints) return pts;
        }
    }
    return pts;
}

// ==================== 角度工具 ====================

/** @brief 把 yaw 归一到 (-π/4, π/4]，周期 π/2 */
inline float normalizeYaw45(float yaw) {
    if (!std::isfinite(yaw)) return kNaN;
    constexpr float k90 = static_cast<float>(CV_PI) * 0.5f;
    constexpr float k45 = static_cast<float>(CV_PI) * 0.25f;
    yaw = std::fmod(yaw, k90);
    if (yaw >  k45) yaw -= k90;
    if (yaw < -k45) yaw += k90;
    return yaw;
}

/**
 * @brief 周期 π/2 的角度平滑：在 sin(4θ)/cos(4θ) 空间做加权平均
 */
inline float smoothYawPeriodic(float prev, float curr, float alpha) {
    const float s = (1.f - alpha) * std::sin(4.f * prev)
                  +            alpha  * std::sin(4.f * curr);
    const float c = (1.f - alpha) * std::cos(4.f * prev)
                  +            alpha  * std::cos(4.f * curr);
    return std::atan2(s, c) / 4.f;
}

// ==================== mask 预处理：8U + 对齐到全图 ====================
cv::Mat getMask8u(const Objection& obj, const cv::Mat& depth) {
    cv::Mat mask = obj.maskRoi_;
    if (mask.empty()) return {};

    // 统一到 8U
    if (mask.type() == CV_32F) {
        double mn = 0.0, mx = 0.0;
        cv::minMaxLoc(mask, &mn, &mx);
        if (mx <= 1.0) mask.convertTo(mask, CV_8U, 255.0);
        else           mask.convertTo(mask, CV_8U);
    } else if (mask.type() != CV_8U) {
        mask.convertTo(mask, CV_8U);
    }

    // 若不是整图尺寸，则粘贴到整图尺寸的画布上
    if (mask.size() != depth.size()) {
        const cv::Rect2f r = obj.graphRect();
        cv::Rect roi(static_cast<int>(std::lround(r.x)),
                     static_cast<int>(std::lround(r.y)),
                     static_cast<int>(std::lround(r.width)),
                     static_cast<int>(std::lround(r.height)));
        roi &= cv::Rect(0, 0, depth.cols, depth.rows);
        if (roi.empty()) return {};

        cv::Mat resized;
        if (mask.size() != roi.size())
            cv::resize(mask, resized, roi.size(), 0, 0, cv::INTER_NEAREST);
        else
            resized = mask;

        cv::Mat canvas = cv::Mat::zeros(depth.size(), CV_8UC1);
        resized.copyTo(canvas(roi));
        mask = canvas;
    }
    return mask;
}

} // namespace

// ============================================================
// DataCenter 成员函数实现
// ============================================================

void DataCenter::getMostConfidentObjection() {
    float maxConfidence = -1.0f;
    mostConfidentObjection_.reset();
    for (auto &obj : Objections_) {
        if (obj->confidence_ > maxConfidence) {
            maxConfidence = obj->confidence_;
            mostConfidentObjection_ = std::make_unique<Objection>(*obj);
        }
    }
}

void DataCenter::getObjectionPosition(Objection &obj) {
    cv::Point3f camPos;
    if (cameraType_ == "realsense") {
        camPos = camera_->getCameraPosition(obj.graphCenter(), cameraDepthImage_);
    } else if (cameraType_ == "monocular") {
        const std::vector<cv::Point2f> imagePoints = {
            {obj.graphRect().x, obj.graphRect().y},
            {obj.graphRect().x + obj.graphRect().width, obj.graphRect().y},
            {obj.graphRect().x, obj.graphRect().y + obj.graphRect().height},
            {obj.graphRect().x + obj.graphRect().width, obj.graphRect().y + obj.graphRect().height}
        };
        camPos = camera_->getCameraPosition(imagePoints, WorldPoints);
    } else {
        throw std::runtime_error("Unknown camera type");
    }
    obj.setCameraPosition(camPos.x, camPos.y, camPos.z);
    obj.offsetToEncodingDisk(*camera_);
}

void DataCenter::getObjectionsPositions() {
    for (auto &obj : Objections_) {
        getObjectionPosition(*obj);
    }
}

void DataCenter::computeAllTopFaceYaw() {
    topFaceYawRad_.assign(Objections_.size(), kNaN);

    // ---------- 前置条件检查 ----------
    if (!camera_) return;
    if (cameraType_ != "realsense") return;
    if (cameraDepthImage_.empty()) return;
    if (cameraDepthImage_.type() != CV_16UC1 &&
        cameraDepthImage_.type() != CV_32FC1) return;
    if (camera_->intr.fx <= 0.f || camera_->intr.fy <= 0.f) return;

    // ---------- 构建相机 -> 机器人旋转矩阵 ----------
    cv::Mat_<float> R_c2r;
    try {
        R_c2r = cameraToRobotRotation(*camera_);
    } catch (const cv::Exception& e) {
        LOGGER(Logger::WARNING,
               format("[Yaw] build R failed: {}", e.what()), true);
        return;
    }

    // ---------- 每个物体一个 Face 对象 ----------
    std::vector<Face> faces(Objections_.size());

    // ============================================================
    // Step 1：逐面求法向量 + 角点 + PnP 体心
    // ============================================================
    for (size_t i = 0; i < Objections_.size(); ++i) {
        try {
            const Objection& obj = *Objections_[i];

            // 1.1 生成整图尺寸 8U mask
            cv::Mat mask8u = getMask8u(obj, cameraDepthImage_);
            if (mask8u.empty()) continue;

            // 1.2 提取相机坐标系点云
            auto pts = extractPoints(obj, cameraDepthImage_, *camera_);

            // 1.3 用 Face 类做面级计算
            Face& fi = faces[i];
            fi.setMask(mask8u);

            if (!fi.fitPCA(pts)) continue;                 // PCA 拟合
            fi.transformNormalToRobot(R_c2r);              // 法向量转到机器人系
            fi.extractCorners();                           // 提取 4 角点
            if (fi.hasCorners()) {                         // 有角点就尝试 PnP
                fi.solveCubeCenterByPnP(*camera_, kCubeEdgeMM);
            }

            LOGGER(Logger::INFO,
                format("[Yaw] obj {} pts={} up={:.3f} n_r=({:.3f},{:.3f},{:.3f}) pnp={}",
                        i, pts.size(), fi.upScore(),
                        fi.normalRobot().x, fi.normalRobot().y, fi.normalRobot().z,
                        fi.hasPnPCenter() ? "ok" : "fail"), true);

        } catch (const cv::Exception& e) {
            LOGGER(Logger::WARNING,
                   format("[Yaw] obj {} cv::Exception: {}", i, e.what()), true);
        } catch (const std::exception& e) {
            LOGGER(Logger::WARNING,
                   format("[Yaw] obj {} std::exception: {}", i, e.what()), true);
        }
    }

    // ============================================================
    // Step 2：选出 up_score 最大的面作为顶面候选
    // ============================================================
    int   top_idx    = -1;
    float top_score  = -1.0f;
    bool  is_real_top = false;

    for (size_t i = 0; i < faces.size(); ++i) {
        if (!faces[i].valid()) continue;
        if (faces[i].upScore() > top_score) {
            top_score = faces[i].upScore();
            top_idx   = static_cast<int>(i);
        }
    }

    if (top_idx < 0) {
        LOGGER(Logger::INFO, "[Yaw] no valid face found", true);
        return;
    }

    is_real_top = (top_score > kTopUpThreshold);
    if (!is_real_top) {
        LOGGER(Logger::INFO,
               format("[Yaw] no real top face (best up={:.3f}), fallback to method B",
                      top_score), true);
    }

    // ============================================================
    // Step 2.5：解立方体体心
    //   - 侧面：用 PnP 直接解出的体心
    //   - 顶面：用 PnP 面中心 + PCA 法向量 * 半边长 推导体心
    //   然后把所有有效的体心做平均
    // ============================================================
    {
        const float halfEdge = kCubeEdgeMM * 0.5f;   // 半边长

        cv::Point3f sum(0.f, 0.f, 0.f);
        int         cnt = 0;

        for (size_t i = 0; i < faces.size(); ++i) {
            const Face& fi = faces[i];
            if (!fi.valid()) continue;

            cv::Point3f center_cam;
            bool        ok     = false;
            const char* method = "none";

            if (fi.upScore() > kTopUpThreshold) {
                // ---------- 顶面：面中心 + 法向量 * half ----------
                if (fi.deriveCubeCenterFromNormal(halfEdge, center_cam)) {
                    ok     = true;
                    method = "top_normal";
                }
            } else {
                // ---------- 侧面：直接用 PnP 体心 ----------
                if (fi.hasPnPCenter()) {
                    center_cam = fi.pnpCenterCam();
                    ok     = true;
                    method = "side_pnp";
                }
            }

            if (!ok) continue;

            // 相机坐标系体心 -> 机器人坐标系
            cv::Mat_<float> pv = (cv::Mat_<float>(3, 1)
                                << center_cam.x, center_cam.y, center_cam.z);
            cv::Mat_<float> pr = R_c2r * pv;
            cv::Point3f c_r(pr(0), pr(1), pr(2));

            sum += c_r;
            ++cnt;

            LOGGER(Logger::INFO,
                format("[Cube] face {} up={:.3f} method={} "
                       "center_cam=({:.1f},{:.1f},{:.1f}) "
                       "-> center_r=({:.1f},{:.1f},{:.1f})",
                       i, fi.upScore(), method,
                       center_cam.x, center_cam.y, center_cam.z,
                       c_r.x, c_r.y, c_r.z), true);
        }

        if (cnt > 0) {
            cubeCenterR_ = sum * (1.f / static_cast<float>(cnt));
            LOGGER(Logger::INFO,
                format("[Cube] cube center (robot) = ({:.1f},{:.1f},{:.1f}) "
                       "from {} face(s)",
                       cubeCenterR_.x, cubeCenterR_.y, cubeCenterR_.z, cnt), true);
        } else {
            cubeCenterR_ = cv::Point3f(kNaN, kNaN, kNaN);
            LOGGER(Logger::INFO,
                   "[Cube] no valid face for center, cube center = NaN", true);
        }
    }

    // ============================================================
    // Step 3：求顶面平面内方向
    //   方法 A（首选）：与另一个面法向量叉乘 —— 得到两面交线
    //   方法 B：从 mask 角点求
    //   方法 C：退回 PCA 主轴
    // ============================================================
    const Face& top = faces[top_idx];
    cv::Point3f edge_cam;
    bool got_edge = false;
    const char* source = "none";

    // -------- 方法 A --------
    if (is_real_top) {
        float best_perp = 1.0f;
        for (size_t i = 0; i < faces.size(); ++i) {
            if (static_cast<int>(i) == top_idx) continue;
            if (!faces[i].valid()) continue;

            const float d = std::abs(vecDot(top.normalCam(), faces[i].normalCam()));
            if (d > kPerpFaceThreshold) continue;   // 不够垂直，跳过

            cv::Point3f e = vecCross(top.normalCam(), faces[i].normalCam());
            if (vecNorm(e) < 1e-6f) continue;

            // 选与顶面最垂直（|dot| 最小）的那个面的交线
            if (d < best_perp) {
                best_perp = d;
                edge_cam  = vecNormalize(e);
                got_edge  = true;
                source    = "plane_intersection";
            }
        }
    }

    // -------- 方法 B --------
    if (!got_edge) {
        if (top.computeInplaneDirFromCorners(*camera_, cameraDepthImage_, edge_cam)) {
            got_edge = true;
            source   = "corners";
        }
    }

    // -------- 方法 C --------
    if (!got_edge) {
        edge_cam = top.inplanePCA();
        got_edge = true;
        source   = "pca_fallback";
    }

    if (!got_edge || vecNorm(edge_cam) < 1e-6f) {
        LOGGER(Logger::INFO,
               format("[Yaw] top idx={} but no edge dir", top_idx), true);
        return;
    }

    // ============================================================
    // Step 4：转到机器人坐标系，投影到 XZ 平面求 yaw
    // ============================================================
    cv::Mat_<float> ev = (cv::Mat_<float>(3, 1)
                          << edge_cam.x, edge_cam.y, edge_cam.z);
    cv::Mat_<float> er = R_c2r * ev;
    cv::Point3f e_h(er(0), 0.f, er(2));
    if (vecNorm(e_h) < 1e-3f) {
        LOGGER(Logger::INFO,
               format("[Yaw] top idx={} edge parallel to Y", top_idx), true);
        return;
    }
    e_h = vecNormalize(e_h);
    const float yaw_raw = std::atan2(e_h.z, e_h.x);

    // ============================================================
    // Step 5：归一化 + 时间平滑
    // ============================================================
    float yaw = normalizeYaw45(yaw_raw);

    if (smoothedYawRad_.size() <= static_cast<size_t>(top_idx))
        smoothedYawRad_.resize(top_idx + 1, kNaN);

    float& prev = smoothedYawRad_[top_idx];
    if (std::isfinite(prev))
        yaw = smoothYawPeriodic(prev, yaw, 0.35f);
    prev = yaw;

    topFaceYawRad_[top_idx] = yaw;

    LOGGER(Logger::INFO,
           format("[Yaw] TOP idx={} up={:.3f} src={} yaw={:.2f}deg",
                  top_idx, top_score, source,
                  yaw * 180.f / static_cast<float>(CV_PI)), true);
}

void DataCenter::processData() {
    getObjectionsPositions();
    computeAllTopFaceYaw();
}

void DataCenter::printData() {
    LOGGER(Logger::DEBUG,
           format("=================Objection Data (count={})=================",
                  Objections_.size()), true);

    for (size_t i = 0; i < Objections_.size(); ++i) {
        Objection& obj = *Objections_[i];

        LOGGER(Logger::DEBUG,
               format("id: {}, ", static_cast<int>(i)) + obj.toString(), true);

        if (i < topFaceYawRad_.size()) {
            const float yaw = topFaceYawRad_[i];
            if (std::isnan(yaw)) {
                LOGGER(Logger::DEBUG, "    yaw: NaN", true);
            } else {
                LOGGER(Logger::DEBUG,
                       format("    yaw: {:.2f} deg ({:.4f} rad) [TOP]",
                              yaw * 180.f / static_cast<float>(CV_PI), yaw), true);
            }
        }
        LOGGER(Logger::DEBUG,
               "-----------------------------------------------------------", true);
    }

    LOGGER(Logger::DEBUG,
           "===========================================================", true);
}

void DataCenter::clearData() {
    cameraRGBImage_.release();
    cameraDepthImage_.release();
    Objections_.clear();
    mostConfidentObjection_.reset();
    topFaceYawRad_.clear();
    smoothedYawRad_.clear();
}