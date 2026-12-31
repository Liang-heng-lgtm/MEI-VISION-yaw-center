#pragma once

#include "opencv2/opencv.hpp"
#include "define.hpp"
#include <vector>

/**
 * @brief 推理模型基类, 用于管理所有类别的推理模型
*/ 
class IEngineLoader {
  public:

		// 设置输入图像
		virtual void setInput(cv::Mat &BGRImage, int imageId) = 0;

		// 预处理
		virtual void preProcess() = 0;

		// 推理
		virtual void infer() = 0;

		// 后处理
		virtual void postProcess(std::vector<InferenceResultStruct> & results) = 0;

		// 析构函数
		virtual ~IEngineLoader() = default;
};