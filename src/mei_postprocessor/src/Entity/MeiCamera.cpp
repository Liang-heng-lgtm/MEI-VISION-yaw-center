#include "Entity/MeiCamera.hpp"

 MeiCamera::MeiCamera(float XOffsetToDisk, float YOffsetToDisk, float ZOffsetToDisk, 
              float pitchAngle,    float yawAngle,      float rollAngle,
              int imageWidth,      int imageHeight,     
              cv::Mat_<float> cameraMatrix,
              cv::Mat_<float> distCoeffs,
              float changeRate):
    imageWidth_(imageWidth),
    imageHeight_(imageHeight),
    cameraMatrix_(cameraMatrix),
    distCoeffs_(distCoeffs),
    cameraPose_(XOffsetToDisk, YOffsetToDisk, ZOffsetToDisk, pitchAngle, yawAngle, rollAngle, changeRate)
{
	// 俯仰旋转矩阵
	pitchRotateMatrix_ = (cv::Mat_<float>(3, 3) <<
			1, 0, 0,
			0, std::cos(pitchAngle * CV_PI / 180), -std::sin(pitchAngle * CV_PI / 180),
			0, std::sin(pitchAngle * CV_PI / 180), std::cos(pitchAngle * CV_PI / 180));

	// 偏航旋转矩阵
	yawRotateMatrix_ = (cv::Mat_<float>(3, 3) <<
			std::cos(yawAngle * CV_PI / 180), 0, -std::sin(yawAngle * CV_PI / 180), 
			0, 1, 0,
			std::sin(yawAngle * CV_PI / 180), 0, std::cos(yawAngle * CV_PI / 180));

	// 横滚旋转矩阵
	rollRotateMatrix_ = (cv::Mat_<float>(3, 3) <<
			std::cos(rollAngle * CV_PI / 180), -std::sin(rollAngle * CV_PI / 180), 0,
			std::sin(rollAngle * CV_PI / 180), std::cos(rollAngle * CV_PI / 180), 0,
			0, 0, 1);
}

cv::Point3f MeiCamera::getCameraPosition(const cv::Point2f &graphCenter, const cv::Mat &depthFrame) {
   
	float position[3] = {0.f, 0.f, 0.f};  
		
	if(!depthFrame.empty()) {
		// 获取深度图尺寸
		int width = depthFrame.cols;
		int height = depthFrame.rows;
		cv::Rect2i imgRect(0, 0, width, height);
		
		// 邻近采样以避免深度空洞
		for (const auto &offset : PixelOffset) {
				float px = graphCenter.x + offset[0];
				float py = graphCenter.y + offset[1];
				int ix = static_cast<int>(px);
				int iy = static_cast<int>(py);

				if (!imgRect.contains(cv::Point(ix, iy))) 
						continue;

				// 从 cv::Mat 获取原始深度（单位为无符号 16 位）
				uint16_t raw = depthFrame.at<uint16_t>(iy, ix);
				if (raw == 0) continue;
				// 深度尺度（应由外部参数或 camera_info 设置，单位：米/原始单位）
				float depthValue = raw * 0.001;
				// 像素反投影为相机坐标系下的 3D 点
				float pixel[2] = {px, py};

				rs2_deproject_pixel_to_point(position, &intr, pixel, depthValue);

				// 如果成功获取非零坐标，则停止采样
				if (position[0] != 0.f || position[1] != 0.f || position[2] != 0.f)
						break;
		}

		return {position[0] * 1000, position[1] * 1000, position[2] * 1000};
	}

	LOGGER(Logger::WARNING, "Failed to get depthFrame!", true);
	return {0, 0, 0};
}

cv::Point3f MeiCamera::getCameraPosition(
		const std::vector<cv::Point2f> imagePoints,
		const std::vector<cv::Point3f> objectPoints) 
{
	cv::Mat rvec, tvec;
	bool success = cv::solvePnP(objectPoints, imagePoints, cameraMatrix_, distCoeffs_, rvec, tvec, 0, cv::SOLVEPNP_IPPE);
	if (success) {
			return cv::Point3f(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
	} else {
			LOGGER(Logger::WARNING, "Failed to solve PnP!", true);
			return cv::Point3f(0, 0, 0);
	}
}

