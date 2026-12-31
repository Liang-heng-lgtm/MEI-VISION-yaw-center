#pragma once

#include "opencv2/opencv.hpp"

#define LOGGER(infoType, message, io) Logger::getInstance().writeMsg(infoType, message, io)

#define RED     cv::Scalar(0, 0, 255)
#define GREEN	  cv::Scalar(0, 255, 0)
#define BLUE    cv::Scalar(255, 0, 0)
#define WHITE   cv::Scalar(255, 255, 255)
#define KFSSIZE 350

// 用于规避深度黑洞
const float PixelOffset[17][2] = {
  { 0,  0}, { 0,  3}, { 0, -3}, 
  { 3,  0}, {-3,  0}, { 3,  3}, 
  {-3, -3}, { 3, -3}, {-3,  3}, 
  { 0,  5}, { 0, -5}, { 5,  0}, 
 {-5,  0}, { 5,  5}, {-5, -5},
 { 5, -5}, {-5,  5}
};

// PnP测距中, 预定义的世界坐标系下的三维点
const std::vector<cv::Point3f> WorldPoints = {
  {-KFSSIZE * 0.5, -KFSSIZE * 0.5, 0.0f}, 
  { KFSSIZE * 0.5, -KFSSIZE * 0.5, 0.0f}, 
  {-KFSSIZE * 0.5,  KFSSIZE * 0.5, 0.0f},
  { KFSSIZE * 0.5,  KFSSIZE * 0.5, 0.0f}
};