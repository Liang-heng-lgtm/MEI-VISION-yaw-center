#include <string>
#include <memory>
#include <dlfcn.h>
#include <chrono>

// ROS-JAZZY
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include "cv_bridge/cv_bridge.h"

// 自定义ROS消息类型
#include "mei_inference_msgs/msg/mei_inference_result.hpp"
#include "mei_inference_msgs/msg/mei_inference_instance.hpp"

#include "Util/MeiLogger.hpp"
#include "Util/Function.hpp"
#include "define.hpp"

// 不同的加速方案
#if defined (WITH_CUDA)
		#include "TensorRTLoader/TrtEngineLoader.hpp"
#elif defined (WITH_OPENVINO)
    #include "OpenVINOLoader/OvEngineLoader.hpp"
#elif defined (WITH_TRTYOLO)
    #include "TrtYoloLoader/trtyolo.hpp"
#endif

using mei_inference_msgs::msg::MeiInferenceResult;
using mei_inference_msgs::msg::MeiInferenceInstance;

class MeiInferenceNode : public rclcpp::Node {
  public:
  
    MeiInferenceNode() : Node("mei_inference_node") 
    {
        modelType_ = this->declare_parameter<std::string>("model_type", "segmentation");
        
        if (modelType_ != "detection" && modelType_ != "segmentation") {
            RCLCPP_ERROR(this->get_logger(), "Invalid model type. Please choose 'detection' or 'segmentation'.");
            throw std::runtime_error("Invalid task type!");
        }

        modelPath_ = this->declare_parameter<std::string>("model_path", "models/yolo11m-seg-new.engine");
    
        batchSize_ = this->declare_parameter<int>("batch_size", 1);
    
        inputImageWidth_ = this->declare_parameter<int>("input_width", 640);
      
        inputImageHeight_ = this->declare_parameter<int>("input_height", 480);

        confidenceThreshold_ = this->declare_parameter<float>("confidence_threshold", 0.5f);

        imageTopic_ = this->declare_parameter<std::string>("rgb_topic", "/camera/realsense2_camera/color/image_raw");

        inferenceTopic_ = this->declare_parameter<std::string>("inference_topic", "/mei/inference_results");

				debugImageTopic_ = this->declare_parameter<std::string>("debug_image_topic", "/mei/inference_debug_image");
        
        deviceName_ = this->declare_parameter<std::string>("device_name", "cpu");

				isEnd2End_ = this->declare_parameter<bool>("is_end2end", false);

				visualizeDebug_ = this->declare_parameter<bool>("visualize_debug", false);
      
#if defined (WITH_CUDA)

				modelLoader_ = std::make_unique<TrtEngineLoader>(modelPath_, batchSize_, inputImageWidth_, inputImageHeight_, modelType_ == "segmentation", isEnd2End_, confidenceThreshold_);
        
        void* handle = dlopen("/opt/libtorch/lib/libtorch_cuda.so", RTLD_NOW);
        if(!handle) {
					LOGGER(Logger::ERROR, "Error loading library!", true);
					throw std::runtime_error("Error loading-library path!");
				}
            
#elif defined (WITH_OPENVINO)
				modelLoader_ = std::make_unique<OvEngineLoader>(modelPath_, deviceName_, batchSize_, inputImageWidth_, inputImageHeight_, modelType_ == "segmentation", isEnd2End_);

#elif defined (WITH_TRTYOLO)
				void *handle = dlopen("/home/ljh/MEI_2026/MEI-VISION/src/mei_inference/lib/libtrtyolo.so", RTLD_NOW);
				if (!handle){
					LOGGER(Logger::ERROR, "Error loading library!", true);
					throw std::runtime_error("Error loading-library path!");
				}
				
        option_.enableSwapRB();
        if(modelType_ == "detection") {
            detectLoader_ = std::make_unique<trtyolo::DetectModel>(
                modelPath_, 
                option_
            );
        } else if(modelType_ == "segmentation") {
            segmentLoader_ = std::make_unique<trtyolo::SegmentModel>(
                modelPath_, 
                option_
            );
        } else {
            LOGGER(Logger::ERROR, "Haven't support this model type for trt-yolo yet.", true);
            throw std::runtime_error("Invalid task type!");
        }
#endif
				debugImagePublisher_ = this->create_publisher<sensor_msgs::msg::CompressedImage>(
					debugImageTopic_,
					10
				);

				imageSubscription_ = this->create_subscription<sensor_msgs::msg::Image>(
            imageTopic_, rclcpp::SensorDataQoS(),
            std::bind(&MeiInferenceNode::image_callback, this, std::placeholders::_1)
        );
        inferenceResultPublisher_ = this->create_publisher<MeiInferenceResult>(inferenceTopic_, 10);
        LOGGER(Logger::INFO, "================mei_inference_node===================", true);
        LOGGER(Logger::INFO, "Mei Inference Node has been started, with Prameters: ", true);
        LOGGER(Logger::INFO, format("model_type		 	: {}", modelType_), true);
        LOGGER(Logger::INFO, format("model_path		 	: {}", modelPath_), true);
        LOGGER(Logger::INFO, format("image_shape		 	: {}x{}", inputImageWidth_, inputImageHeight_), true);
        LOGGER(Logger::INFO, format("conf_threshold 	: {}", confidenceThreshold_), true);
				LOGGER(Logger::INFO, format("image_topic		 	: {}", imageTopic_), true);
        LOGGER(Logger::INFO, format("inference_topic	: {}", inferenceTopic_), true);
#if defined(WITH_OPENVINO) or defined (WITH_CUDA)
        LOGGER(Logger::INFO, format("device				 	: {}", deviceName_), true);
        LOGGER(Logger::INFO, format("is_end2end		 	: {}", isEnd2End_), true);
#endif
        LOGGER(Logger::INFO, "=====================================================", true);
    }


		void image_callback(const sensor_msgs::msg::Image::SharedPtr msg) {
      
				auto start = std::chrono::steady_clock::now();

				// 将图像转换为OpenCV格式
        cv_bridge::CvImagePtr cvPtr;
        try {
            cvPtr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
        } catch (cv_bridge::Exception& e) {
            LOGGER(Logger::ERROR, std::string("cv_bridge exception: ") + e.what(), true);
            return;
        }
				cv::Mat image = cvPtr->image;

#if defined(WITH_CUDA) or defined(WITH_OPENVINO)

        // 设置输入图像
        modelLoader_->setInput(image, 0);

        // 预处理
        modelLoader_->preProcess();

        // 推理
        modelLoader_->infer();
        // 后处理
        modelLoader_->postProcess(results_);

#elif defined(WITH_TRTYOLO)

				image_ = std::make_unique<trtyolo::Image>(image.data,     // 像素数据指针
																				image.cols,     // 图像宽度
																				image.rows);		// 注意：trtyolo的接口设计比较特殊，推理和后处理是绑定在一起的，直接调用predict方法即可得到最终结果
				if(modelType_ == "detection") {
					detResult_ = detectLoader_->predict(*image_);
					ToInferenceResults(detResult_, results_, image.cols, image.rows);
				}	else {
					segResult_ = segmentLoader_->predict(*image_);
					ToInferenceResults(segResult_, results_, image.cols, image.rows);
				}

#endif
			// 发布推理结果
			MeiInferenceResult meiMsg;
			meiMsg.header.stamp 	 = msg->header.stamp;
			meiMsg.header.frame_id = msg->header.frame_id;

			meiMsg.image_width  = inputImageWidth_;
			meiMsg.image_height = inputImageHeight_;

			for(auto& result : results_) {
				
				if(result.confidence_ < confidenceThreshold_)
						continue;

				MeiInferenceInstance instance;
				instance.label_num    = result.labelNum_;
				instance.confidence   = result.confidence_;
				instance.center_x     = result.centerX_;
				instance.center_y     = result.centerY_;
				instance.bbox_width   = result.bboxWidth_;
				instance.bbox_height  = result.bboxHeight_;
				instance.has_mask 		= result.hasMask_;
				instance.roi_x    		= result.roiX_;
				instance.roi_y    		= result.roiY_;

				if (result.hasMask_ && !result.maskRoi_.empty()) {
					auto mask_msg = cv_bridge::CvImage(msg->header, "mono8", result.maskRoi_).toImageMsg();
					instance.mask_roi = *mask_msg;
				}
				meiMsg.instances.push_back(instance);
			}

			inferenceResultPublisher_->publish(meiMsg);

			auto end = std::chrono::steady_clock::now();
			auto ms  = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
			// LOGGER(Logger::INFO, format("Inference time: {} ms", ms), true);

			drawInferenceResults(image, results_);
			debugImagePublisher_->publish(*cv_bridge::CvImage(
        msg->header,
        "bgr8",
        image
      ).toCompressedImageMsg(cv_bridge::JPG));

			if (visualizeDebug_) {
				cv::imshow("Inference Debug Visualization", image);
				cv::waitKey(1);
			}
    }

    std::string modelPath_;
    int 				batchSize_;
    int 				inputImageWidth_;
    int 				inputImageHeight_;
    std::string modelType_;
    std::string imageTopic_;
		std::string debugImageTopic_;
    std::string inferenceTopic_;
    float 			confidenceThreshold_;
    std::string deviceName_;
		bool 				isEnd2End_;
		bool 				visualizeDebug_ = false;

#if defined(WITH_CUDA) or defined(WITH_OPENVINO)
    std::unique_ptr<IEngineLoader> modelLoader_;
#elif defined(WITH_TRTYOLO)
    trtyolo::InferOption option_;
    std::unique_ptr<trtyolo::DetectModel>   detectLoader_;
		std::unique_ptr<trtyolo::SegmentModel> 	segmentLoader_;
    std::unique_ptr<trtyolo::Image> 				image_;

    trtyolo::DetectRes  detResult_;
    trtyolo::SegmentRes segResult_;
#endif
    rclcpp::Publisher<MeiInferenceResult>::SharedPtr inferenceResultPublisher_;
		rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr debugImagePublisher_;
		rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr imageSubscription_;

    std::vector<InferenceResultStruct> results_;
};

int main(int argc, char** argv) {
	rclcpp::init(argc, argv);
	auto node = std::make_shared<MeiInferenceNode>();
	rclcpp::spin(node);
	rclcpp::shutdown();
	return 0;
}
