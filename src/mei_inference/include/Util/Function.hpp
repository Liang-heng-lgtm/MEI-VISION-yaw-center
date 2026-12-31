#pragma once

#include <optional>
#include <vector>

#include "define.hpp"
#include "TrtYoloLoader/trtyolo.hpp"

// =====================================================================
// 一些辅助函数
// =====================================================================

/**
 * @brief 针对cv::Mat格式的sigmoid函数
 * @param m 输入矩阵
*/
static inline void sigmoid(cv::Mat &m) {
  cv::Mat neg; cv::exp(-m, neg);
  m = 1.0f / (1.0f + neg);
}

/**
 * @brief 针对int格式的clamp函数，用于限制输入值在指定范围内
 * @param v 输入值
 * @param lo 下界
 * @param hi 上界
 * @return int clamp之后的值 
*/
static inline int clampInt(int v, int lo, int hi) {
  return std::max(lo, std::min(v, hi));
}

/**
 * @brief 针对float格式的clamp函数，用于限制输入值在指定范围内
 * @param v 输入值
 * @param lo 下界
 * @param hi 上界
 * @return float clamp之后的值 
*/
static inline float clampFloat(float v, float lo, float hi) {
    return std::max(lo, std::min(v, hi));
}


/**
 * @brief 将浮点型mask转换为二值型mask
 * @param m32f 输入的浮点型mask
 * @param thr 阈值，默认为0.5
 * @return 二值型mask
*/
static cv::Mat FloatMaskToBinaryU8(const cv::Mat& m32f, float thr = 0.5f) {
  cv::Mat bin;
  cv::compare(m32f, thr, bin, cv::CmpTypes::CMP_GT);
  return bin;
}

/**
 * @brief 将推理结果绘制在图像上
 * @param image 输入图像
 * @param result 推理结果列表
*/
void drawInferenceResults(cv::Mat &image, std::vector<InferenceResultStruct> &result);


#if defined(WITH_TRTYOLO)
/**
 * @brief 将TRTYOLO的Detect结果转换为统一的推理结果结构体
 * @param res 输入TRTYOLO的Detect结果
 * @param results 输出的统一推理结果列表
 * @param imgW 输入图像宽度
 * @param imgH 输入图像高度
 */
void ToInferenceResults(
    const trtyolo::DetectRes& res, 
    std::vector<InferenceResultStruct>& results,
    int imgW, int imgH); 

/**
 * @brief 将TRTYOLO的Segment结果转换为统一的推理结果结构体
 * @param res 输入TRTYOLO的Segment结果
 * @param results 输出的统一推理结果列表
 * @param imgW 输入图像宽度
 * @param imgH 输入图像高度
 * @param maskThr 阈值，默认为0.5
 */
void ToInferenceResults(
  const trtyolo::SegmentRes& res, 
  std::vector<InferenceResultStruct>& results,
  int imgW, int imgH, 
  float maskThr = 0.5f);

#endif