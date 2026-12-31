#pragma once

#include "Entity/MeiCamera.hpp"
#include "Entity/Objection.hpp"
#include <chrono>
#include <vector>

/**
 * @brief 数据中心, 负责主逻辑的数据存储和数据处理
*/
class DataCenter {
  public:
    // 立方体体心，机器人坐标系；无效时三个分量为 NaN
    cv::Point3f cubeCenterR_{0.0, 0.0, 0.0};

    // ==================== 顶面 yaw（弧度） ====================
    // 每个物体对应一个 yaw，无效为 NaN
    std::vector<float> topFaceYawRad_;
    const std::vector<float>& topFaceYawRad() const { return topFaceYawRad_; }

    // 时间平滑后的 yaw（保留用于外部查询）
    std::vector<float> smoothedYawRad_;

    /** @brief 计算所有物体的顶面 yaw（弧度） */
    void computeAllTopFaceYaw();

    cv::Mat     cameraRGBImage_;        // RGB图像
    cv::Mat     cameraDepthImage_;      // 深度图像
    bool        visualizeDebug_  ;      // 是否可视化调试信息
    std::string visualizeWindowsName_;  // 可视化窗口名称
    std::string cameraType_;            // 相机类型
    
    std::vector<std::unique_ptr<Objection>> Objections_;              // 检测到的物体
    std::unique_ptr<Objection>              mostConfidentObjection_;  // 置信度最高的物体
    std::unique_ptr<MeiCamera>              camera_;                  // 相机

    std::chrono::steady_clock::time_point lastTick_ = std::chrono::steady_clock::now();   // 上一次的时间戳, 用于计算帧率
    double fpsSmoothed_ = 0.0; // 帧率平滑值

    /**
     * @brief 获取最可信的物体
    */
    void getMostConfidentObjection();

    /**
     * @brief 数据处理
    */
    void processData();

    /**
     * @brief 获取物体的位置(多个)
    */
    void getObjectionsPositions();

    /**
     * @brief 获取物体的位置(单个)
    */
    void getObjectionPosition(Objection &obj);

    /**
     * @brief 打印数据, 用于调试
    */
    void printData();

    /**
     * @brief 清空数据
    */
    void clearData();
};