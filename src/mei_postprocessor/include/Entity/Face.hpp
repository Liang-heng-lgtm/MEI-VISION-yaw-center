#pragma once

#include <opencv2/core.hpp>
#include <vector>

class MeiCamera;

/**
 * @brief 单个物体表面（立方体可见面）的信息与算法封装
 *
 * 该类把"面级别"的所有计算都收敛到一处：
 *   - 从点云做 PCA 拟合 -> 法向量 + 平面内主轴
 *   - 把相机坐标系法向量转换到机器人坐标系 -> up_score
 *   - 从 mask 提取有序 4 角点
 *   - 用 PnP 由角点解算立方体体心
 *   - 由角点估算平面内方向（上边 + 下边平均）
 */
class Face {
public:
    Face() = default;

    // ==================== 数据读取接口 ====================

    /** @brief 是否完成了 PCA 拟合（后续步骤可用） */
    bool valid() const { return valid_; }

    /** @brief 相机坐标系下的法向量 */
    const cv::Point3f& normalCam() const { return n_cam_; }

    /** @brief 相机坐标系下的平面内主轴（PCA 最大特征值方向） */
    const cv::Point3f& inplanePCA() const { return e_pca_; }

    /** @brief 机器人坐标系下的法向量 */
    const cv::Point3f& normalRobot() const { return n_r_; }

    /** @brief |n_r.y|，越大越接近"顶面" */
    float upScore() const { return up_score_; }

    /** @brief 对齐到整图尺寸的 8U mask */
    const cv::Mat& mask8u() const { return mask8u_; }

    /** @brief 是否已成功提取有序 4 角点 */
    bool hasCorners() const { return has_corners_; }

    /** @brief 有序 4 角点：左上、右上、右下、左下 */
    const std::vector<cv::Point2f>& corners() const { return corners_; }

    /** @brief 是否已解出 PnP 体心 */
    bool hasPnPCenter() const { return has_pnp_center_; }

    /** @brief PnP 解出的体心（相机坐标系） */
    const cv::Point3f& pnpCenterCam() const { return pnp_center_cam_; }

    /** @brief 是否已解出 PnP 面中心 */
    bool hasPnPFaceCenter() const { return has_pnp_face_center_; }

    /** @brief PnP 解出的面中心（相机坐标系，模型原点即面中心） */
    const cv::Point3f& pnpFaceCenterCam() const { return pnp_face_center_cam_; }

    // ==================== 数据写入接口 ====================

    /** @brief 设置与该面绑定的整图 8U mask */
    void setMask(const cv::Mat& mask8u) { mask8u_ = mask8u; }

    // ==================== 计算接口 ====================

    /**
     * @brief 用 PCA 拟合平面：得到法向量和平面内主轴
     * @param pts       相机坐标系点云
     * @param minPoints 需要的最少点数（默认 40）
     * @return 成功返回 true，并设置 valid_ = true
     */
    bool fitPCA(const std::vector<cv::Point3f>& pts, int minPoints = 40);

    /**
     * @brief 把相机坐标系法向量转到机器人坐标系，并计算 up_score
     * @param R_c2r 相机 -> 机器人的 3x3 旋转矩阵（CV_32F）
     */
    void transformNormalToRobot(const cv::Mat_<float>& R_c2r);

    /**
     * @brief 从 mask8u_ 中提取有序的 4 个角点
     * @return 成功返回 true
     */
    bool extractCorners();

    /**
     * @brief 用 PnP 根据 4 个角点解算立方体体心（相机坐标系）
     * @param cam      相机（提供内参）
     * @param cubeEdge 立方体边长（mm）
     * @return 成功返回 true，并设置 has_pnp_center_
     */
    bool solveCubeCenterByPnP(const MeiCamera& cam, float cubeEdge);

    /**
     * @brief 从角点估算平面内方向（相机坐标系），取上边 + 下边平均
     * @param cam      相机（提供内参）
     * @param depth    深度图
     * @param dir_out  输出的单位方向向量
     */
    bool computeInplaneDirFromCorners(const MeiCamera& cam,
                                      const cv::Mat& depth,
                                      cv::Point3f& dir_out) const;

    /**
     * @brief 用面中心 + 法向量 * 半边长 推导立方体体心（相机坐标系）
     *        体心 = 面中心 - half * n_cam （n_cam 朝相机）
     * @param half        立方体半边长（mm）
     * @param center_cam  输出体心
     * @return 成功返回 true
     */
    bool deriveCubeCenterFromNormal(float half, cv::Point3f& center_cam) const;

private:
    bool        valid_          = false;              // 是否完成 PCA 拟合
    cv::Point3f n_cam_{0.f, 0.f, 0.f};                // 相机坐标系法向量
    cv::Point3f e_pca_{0.f, 0.f, 0.f};                // 相机坐标系 PCA 主轴
    cv::Point3f n_r_{0.f, 0.f, 0.f};                  // 机器人坐标系法向量
    float       up_score_       = 0.f;                // |n_r.y|
    cv::Mat     mask8u_;                              // 对齐到整图的 mask
    bool        has_corners_    = false;              // 是否提取到角点
    std::vector<cv::Point2f> corners_;                // 有序角点
    bool        has_pnp_center_ = false;              // 是否解出 PnP 体心
    cv::Point3f pnp_center_cam_{0.f, 0.f, 0.f};       // PnP 体心（相机系）
    bool        has_pnp_face_center_  = false;        // 是否解出面中心
    cv::Point3f pnp_face_center_cam_{0.f, 0.f, 0.f};  // PnP 面中心（相机系）
};