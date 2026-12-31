#include <cmath>
#include <iomanip>


#include <string>
#include <memory>
#include <dlfcn.h>
#include <cmath>
#include <chrono>

// ROS-JAZZY & RealSense
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/image.hpp>
#include "message_filters/subscriber.h"
#include "message_filters/sync_policies/exact_time.h"
#include "message_filters/synchronizer.h"
#include "cv_bridge/cv_bridge.h"
#include <librealsense2/rs.hpp>

/// 自定义ROS消息
#include "mei_inference_msgs/msg/mei_inference_result.hpp"
#include "mei_inference_msgs/msg/mei_inference_instance.hpp"

#include "Util/Logger.hpp"
#include "Entity/Objection.hpp"
#include "Entity/MeiCamera.hpp"
#include "Manager/DataCenter.hpp"
#include "define.hpp"


using RealsenseSyncPolicy =
    message_filters::sync_policies::ExactTime<
        sensor_msgs::msg::Image,
        sensor_msgs::msg::Image,
        mei_inference_msgs::msg::MeiInferenceResult>;

using MonocularSyncPolicy =
    message_filters::sync_policies::ExactTime<
        sensor_msgs::msg::Image,
        mei_inference_msgs::msg::MeiInferenceResult>;


class MeiPostprocessorNode : public rclcpp::Node {
  public:
    
    MeiPostprocessorNode() : Node("mei_postprocessor_node")
    {

      cameraType_ = this->declare_parameter<std::string>("camera", "monocular");

      inputImageWidth_ = this->declare_parameter<int>("input_width", 640);
      
      inputImageHeight_ = this->declare_parameter<int>("input_height", 480);
      
      rgbImageTopic = this->declare_parameter<std::string>("rgb_topic", "/camera/realsense2_camera/color/image_raw");
    
      depthImageTopic = this->declare_parameter<std::string>("depth_topic", "/camera/realsense2_camera/aligned_depth_to_color/image_raw");
    
      inferenceResultTopic = this->declare_parameter<std::string>("inference_topic", "/mei/inference_results");

      cameraInfoTopic = this->declare_parameter<std::string>("info_topic", "/camera/realsense2_camera/color/camera_info");

      queue_size_ = this->declare_parameter<int>("queue_size", 10);
        
      dataCenter_.cameraType_ = cameraType_;
      
      dataCenter_.camera_ = std::make_unique<MeiCamera>(
        0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f,
        inputImageWidth_, inputImageHeight_,
        cv::Mat::zeros(3, 3, CV_32F),
        cv::Mat::zeros(1, 5, CV_32F)
      );

      // QoS（非常重要）
      auto qos = rclcpp::SensorDataQoS();

      colorSub_.subscribe(this, rgbImageTopic, qos.get_rmw_qos_profile());
      depthSub_.subscribe(this, depthImageTopic, qos.get_rmw_qos_profile());
      inferSub_.subscribe(this, inferenceResultTopic, qos.get_rmw_qos_profile());

      if(cameraType_ == "realsense") {
        realsenseSync_ = std::make_shared<message_filters::Synchronizer<RealsenseSyncPolicy>>(RealsenseSyncPolicy(queue_size_), colorSub_, depthSub_, inferSub_);
        realsenseSync_->registerCallback(
          std::bind(&MeiPostprocessorNode::realsense_callback, this,
                    std::placeholders::_1,
                    std::placeholders::_2,
                    std::placeholders::_3));
      } else if (cameraType_ == "monocular") {
        monocularSync_ = std::make_shared<message_filters::Synchronizer<MonocularSyncPolicy>>(MonocularSyncPolicy(queue_size_), colorSub_, inferSub_);
        monocularSync_->registerCallback(
          std::bind(&MeiPostprocessorNode::monocular_callback, this,
                    std::placeholders::_1,
                    std::placeholders::_2));
      }

      cameraInfoSub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
        cameraInfoTopic,
        rclcpp::SensorDataQoS(),
        std::bind(&MeiPostprocessorNode::cameraInfo_callback, this, std::placeholders::_1)
      );

      LOGGER(Logger::INFO, "Mei Postprocessor Node has been started.", true);
    }

    void unpackInferenceResult(
        std::vector<mei_inference_msgs::msg::MeiInferenceInstance> &instances,
        std::vector<std::unique_ptr<Objection>> &objections) 
    {
      for(const auto & instance : instances) {
        objections.emplace_back(
          std::make_unique<Objection>(
            instance.label_num,
            instance.confidence,
            instance.center_x,
            instance.center_y,
            instance.bbox_width,
            instance.bbox_height,
            instance.has_mask
          )
        );
        if(!instance.has_mask)
          continue;
        auto mask_ptr = cv_bridge::toCvCopy(
          instance.mask_roi,
          instance.mask_roi.encoding    // 常见是 "mono8" 或 "32FC1"
        );

        objections.back()->setMaskRoi(mask_ptr->image);
      }
    }

    void cameraInfo_callback(const sensor_msgs::msg::CameraInfo &ci) {

        if (!cameraInfoSub_) {
          return;
        }

        dataCenter_.camera_->intr.width  = ci.width;
        dataCenter_.camera_->intr.height = ci.height;
        dataCenter_.camera_->intr.fx  = static_cast<float>(ci.k[0]);
        dataCenter_.camera_->intr.fy  = static_cast<float>(ci.k[4]);
        dataCenter_.camera_->intr.ppx = static_cast<float>(ci.k[2]);
        dataCenter_.camera_->intr.ppy = static_cast<float>(ci.k[5]);

        // 畸变模型
        if (ci.distortion_model == "plumb_bob")
            dataCenter_.camera_->intr.model = RS2_DISTORTION_BROWN_CONRADY;
        else if (ci.distortion_model == "equidistant")
            dataCenter_.camera_->intr.model = RS2_DISTORTION_KANNALA_BRANDT4;

        // 填充畸变系数（D 数组长度通常是 5 或更多）
        for (size_t i = 0; i < std::min(ci.d.size(), size_t(5)); ++i)
            dataCenter_.camera_->intr.coeffs[i] = static_cast<float>(ci.d[i]);
        
        dataCenter_.camera_-> cameraMatrix_ = (cv::Mat_<double>(3,3) <<
          ci.k[0], ci.k[1], ci.k[2],
          ci.k[3], ci.k[4], ci.k[5],
          ci.k[6], ci.k[7], ci.k[8]
        );

        dataCenter_.camera_->distCoeffs_ = (cv::Mat_<double>(1,5) <<
          ci.d[0], ci.d[1], ci.d[2], ci.d[3], ci.d[4]
        );
        
        isGetCameraInfo_ = true;
        cameraInfoSub_.reset();

        LOGGER(Logger::INFO, "Camera info successfully received! ", true);
    }

    void realsense_callback(
        const sensor_msgs::msg::Image::ConstSharedPtr rgbMsg,
        const sensor_msgs::msg::Image::ConstSharedPtr depthMsg,
        const mei_inference_msgs::msg::MeiInferenceResult::ConstSharedPtr inferMsg) 
    {
      
      if(!isGetCameraInfo_) {
        LOGGER(Logger::WARNING, "Haven't received camera info yet. Skipping this frame.", true);
        return;
      }

      auto start = std::chrono::steady_clock::now();

      instances = inferMsg->instances;

      dataCenter_.cameraRGBImage_ = cv_bridge::toCvShare(rgbMsg, "bgr8")->image;
      dataCenter_.cameraDepthImage_ = cv_bridge::toCvShare(depthMsg, sensor_msgs::image_encodings::TYPE_16UC1)->image;

      unpackInferenceResult(instances, dataCenter_.Objections_);

      dataCenter_.processData();
      dataCenter_.printData();
      dataCenter_.clearData();

			auto end = std::chrono::steady_clock::now();
			auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
			// LOGGER(Logger::INFO, format("Data postprocess time: {} ms", ms), true);
    }

    void monocular_callback(
      const sensor_msgs::msg::Image::ConstSharedPtr rgbMsg, 
      const mei_inference_msgs::msg::MeiInferenceResult::ConstSharedPtr inferMsg)
    {
      auto start = std::chrono::steady_clock::now();

      instances = inferMsg->instances;

      dataCenter_.cameraRGBImage_ = cv_bridge::toCvShare(rgbMsg, "bgr8")->image;

      unpackInferenceResult(instances, dataCenter_.Objections_);

      dataCenter_.processData();
      dataCenter_.printData();

      dataCenter_.clearData();

			auto end = std::chrono::steady_clock::now();
			auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
			// LOGGER(Logger::INFO, format("Data postprocess time: {} ms", ms), true);
    }

    int inputImageWidth_;
    int inputImageHeight_;

    std::string cameraType_;
    std::string rgbImageTopic;
    std::string depthImageTopic;
    std::string inferenceResultTopic;
    std::string cameraInfoTopic;
    int queue_size_;

    bool isGetCameraInfo_ = false;

    std::vector<mei_inference_msgs::msg::MeiInferenceInstance> instances;

    message_filters::Subscriber<sensor_msgs::msg::Image> colorSub_;
    message_filters::Subscriber<sensor_msgs::msg::Image> depthSub_;
    message_filters::Subscriber<mei_inference_msgs::msg::MeiInferenceResult> inferSub_;

    std::shared_ptr<message_filters::Synchronizer<
      message_filters::sync_policies::ExactTime<
          sensor_msgs::msg::Image,
          sensor_msgs::msg::Image,
          mei_inference_msgs::msg::MeiInferenceResult>>> realsenseSync_;
    
    std::shared_ptr<message_filters::Synchronizer<
      message_filters::sync_policies::ExactTime<
          sensor_msgs::msg::Image,
          mei_inference_msgs::msg::MeiInferenceResult>>> monocularSync_;

    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr cameraInfoSub_;

    DataCenter dataCenter_;
};

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<MeiPostprocessorNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}