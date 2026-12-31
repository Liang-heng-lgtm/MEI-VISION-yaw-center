#pragma once

#include "librealsense2/rs.hpp"
#include "Util/Logger.hpp"
#include "Parameters.hpp"
#include "define.hpp"

/**
 * @brief 相机类, 用于存储相机参数，执行测距等操作
*/
class MeiCamera {
  public:
  
    Parameters      cameraPose_;        // 相机相对于机器人某点的位姿
    int             imageWidth_;        // 相机图像宽度
	  int             imageHeight_;       // 相机图像高度  
    cv::Mat_<float> pitchRotateMatrix_; // 俯仰角旋转矩阵
	  cv::Mat_<float> yawRotateMatrix_;   // 偏航角旋转矩阵
    cv::Mat_<float> rollRotateMatrix_;  // 横滚角旋转矩阵
    cv::Mat_<float> cameraMatrix_;      // 相机内参矩阵
    cv::Mat_<float> distCoeffs_;        // 相机畸变系数
    rs2_intrinsics  intr;               // 相机内参(realsense用)

    /**
     * @brief 构造函数
     * @param XOffsetToDisk 相机相对于机器人某点的X偏移
     * @param YOffsetToDisk 相机相对于机器人某点的Y偏移
     * @param ZOffsetToDisk 相机相对于机器人某点的Z偏移
     * @param pitchAngle 相机相对于机器人某点的俯仰角
     * @param yawAngle 相机相对于机器人某点的偏航角
     * @param rollAngle 相机相对于机器人某点的横滚角
     * @param imageWidth 相机图像宽度
     * @param imageHeight 相机图像高度
     * @param cameraMatrix 相机内参矩阵
     * @param distCoeffs 相机畸变系数
     * @param changeRate 变化率：来自MEI23, 用于矫正 realsense X方向的误差
    */
    MeiCamera(float XOffsetToDisk, float YOffsetToDisk, float ZOffsetToDisk, 
              float pitchAngle,    float yawAngle,      float rollAngle,
              int imageWidth,      int imageHeight,     
              cv::Mat_<float> cameraMatrix,
              cv::Mat_<float> distCoeffs,
              float changeRate = 1.0f);

    /**
     * @brief 计算物体位置(深度图逻辑)
     * @param graphCenter 物体检测框中心点
     * @param depthFrame 深度图
     * @return 物体未进行对齐的坐标, 单位mm
     */
    cv::Point3f getCameraPosition(const cv::Point2f &graphCenter, const cv::Mat &depthFrame);

    /**
     * @brief 计算物体位置(单目PnP逻辑)
     * @param imagePoints 物体图像坐标系 二维点
     * @param objectPoints 物体世界坐标系 三维点
     * @return 物体未进行对齐的坐标, 单位mm
     */
    cv::Point3f getCameraPosition(const std::vector<cv::Point2f> imagePoints, const std::vector<cv::Point3f> objectPoints);
};