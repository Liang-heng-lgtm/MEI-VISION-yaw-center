#pragma once

/**
 * @brief 相机参数类, 用于存储相机参数
*/
class Parameters {
  public:
		float XOffsetToDisk_;		// 相机相对于机器人上某点的X轴偏移
		float YOffsetToDisk_;		// 相机相对于机器人上某点的Y轴偏移
		float ZOffsetToDisk_;		// 相机相对于机器人上某点的Z轴偏移
		float pitchAngle_;			// 相机相对于机器人上某点的俯仰角
		float yawAngle_;				// 相机相对于机器人上某点的偏航角
		float rollAngle_;				// 相机相对于机器人上某点的滚转角
		float changeRate_;			// 相机变化率：来自MEI23, 用于矫正 realsense X方向的误差

		/**
		 * @brief 构造函数
		 * @param XOffsetToDisk 相机相对于机器人上某点的X轴偏移
		 * @param YOffsetToDisk 相机相对于机器人上某点的Y轴偏移
		 * @param ZOffsetToDisk 相机相对于机器人上某点的Z轴偏移
		 * @param pitchAngle 相机相对于机器人上某点的俯仰角
		 * @param yawAngle 相机相对于机器人上某点的偏航角
		 * @param rollAngle 相机相对于机器人上某点的滚转角
		 * @param changeRate 相机变化率：来自MEI23, 用于矫正 realsense X方向的误差
		*/
		Parameters(float XOffsetToDisk, float YOffsetToDisk, float ZOffsetToDisk, 
							float pitchAngle,    float yawAngle,      float rollAngle, 
							float changeRate = 1.0f);
	};