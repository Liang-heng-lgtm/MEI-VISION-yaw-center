#pragma once

#include "opencv2/opencv.hpp"
#include "Util/Logger.hpp"

#define RED     cv::Scalar(0, 0, 255)
#define GREEN	  cv::Scalar(0, 255, 0)
#define BLUE    cv::Scalar(255, 0, 0)
#define WHITE   cv::Scalar(255, 255, 255)

// 日志输出
#define LOGGER(infoType, message, io) Logger::getInstance().writeMsg(infoType, message, io)

/**
* @brief 统一推理结果结构体(与MeiInferenceResult.msg对应)
*/ 
struct InferenceResultStruct {
  int   labelNum_    = -1;       // 物体识别类别ID   
  float confidence_  = 0.0f;     // 物体识别置信度
  // box: 原图坐标系
  float centerX_     = 0.0f;     // bbox中心点x坐标
  float centerY_     = 0.0f;     // bbox中心点y坐标
  float bboxWidth_   = 0.0f;     // bbox宽度
  float bboxHeight_  = 0.0f;     // bbox高度
  int roiX_          = 0;        // bbox左上角x坐标
  int roiY_          = 0;        // bbox左上角y坐标
  // 分割相关数据
  bool hasMask_      = false;    // 是否包含mask
  cv::Mat maskRoi_ = cv::Mat();  // 单通道 uint8，roi尺寸
};
