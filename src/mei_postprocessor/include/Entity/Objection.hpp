#pragma once

#include "ObjectionPosition.hpp"
#include "MeiCamera.hpp"
#include <string>

/**
 * @brief 通用物体类别
*/
class Objection {
  public:

    int               labelNum_;    // 物体类别标签
    float             confidence_;  // 物体置信度
    ObjectionPosition position_;    // 物体位置
    bool              hasMask_;     // 识别结果是否包含mask(分割模型)
    cv::Mat           maskRoi_;     // mask区域

    /**
     * @brief 构造函数
     * @param labelNum 物体类别标签
     * @param confidence 物体置信度
     * @param centerX 物体中心点x坐标
     * @param centerY 物体中心点y坐标
     * @param width 识别框宽度
     * @param height 识别框高度
     * @param hasMask 识别结果是否包含mask(分割模型)
    */
    Objection(  int labelNum, float confidence, 
              float centerX,  float centerY, 
              float width,    float height,
              bool hasMask);

    /**
     * @brief 拷贝构造函数
     * @param other 被拷贝的物体
    */
    Objection(const Objection& other);

    /**
     * @brief 设置物体在相机坐标系下的位置
     * @param x 物体在相机坐标系下的x坐标
     * @param y 物体在相机坐标系下的y坐标
     * @param z 物体在相机坐标系下的z坐标
    */
    void setCameraPosition(float x, float y, float z);

    /**
     * @brief 将物体位置对齐到机器人上某一点
     * @param camera 相机类
    */
    void offsetToEncodingDisk(MeiCamera &camera);

    /**
     * @brief 设置mask区域
     * @param maskRoi mask区域
    */
    void setMaskRoi(const cv::Mat &maskRoi);

    /**
     * @brief 获取物体在相机坐标系下的位置
     * @return 物体在相机坐标系下的位置
    */
    cv::Point3f cameraPosition() const;

    /**
     * @brief 获取物体在图像坐标系下的检测框, cv::Rect2f类型
     * @return 物体在图像坐标系下的检测框
    */
    cv::Rect2f graphRect() const;

    /**
     * @brief 获取物体在图像坐标系下的中心点, cv::Point2f类型
     * @return 物体在图像坐标系下的中心点
    */
	  cv::Point2f graphCenter() const;

    /**
     * @brief 获取mask区域
     * @return mask区域
    */
    cv::Mat getMaskRoi() const;

    /**
     * @brief 将物体信息转换为字符串, 用于调试打印
     * @return 物体信息字符串
    */
    std::string toString() const;

};