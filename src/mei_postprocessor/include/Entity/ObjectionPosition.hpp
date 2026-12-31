#pragma once


#include "opencv2/opencv.hpp"
#include "Parameters.hpp"
#include "MeiCamera.hpp"

/**
 * @brief 物体位置类, 用于存储物体所有位置信息, 包括2维和3维
*/
class ObjectionPosition {
  public:

		cv::Rect2f graphRect_;				// 物体检测框
		cv::Point2f graphCenter_;			// 物体中心点
		cv::Point3f cameraPosition_;	// 物体在相机坐标系下的位置

		float distanceXYZ_ = 0.0f;		// 物体距离相机的三维距离
		float distanceXY_  = 0.0f;		// 物体距离相机的平面距离

		/**
		 * @brief 构造函数
		 * @param centerX 物体中心点x坐标
		 * @param centerY 物体中心点y坐标
		 * @param width 物体检测框宽度
		 * @param height 物体检测框高度
		*/
		ObjectionPosition(float centerX, float centerY, float width, float height);

		/**
		 * @brief 拷贝构造函数
		*/
		ObjectionPosition(const ObjectionPosition& other);

		/**
		 * @brief 设置物体位置
		 * @param x 物体x坐标
		 * @param y 物体y坐标
		 * @param z 物体z坐标
		*/
		void setCameraPosition(float x, float y, float z);

		/**
		 * @brief 将物体位置偏移到机器人上某一点
		 * @param camera 相机对象
		*/
		void offsetToEncodingDisk(MeiCamera& camera);
		
		/**
		 * @brief 计算物体距离相机的三维距离
		*/
		void calcDistanceXYZ();
		
		/**
		 * @brief 计算物体距离相机的平面距离
		*/
		void calcDistanceXY();
};