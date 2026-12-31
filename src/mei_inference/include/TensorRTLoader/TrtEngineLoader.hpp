#pragma once

#if defined(WITH_CUDA)

#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <memory>
#include <cmath>

// TensorRT & CUDA
#include <NvInferPlugin.h>
#include <cuda_runtime.h>

// Torch & OpenCV
#include "torch/torch.h"
#include "opencv2/opencv.hpp"

// CVCUDA & NVCV
#include "cvcuda/OpStack.hpp"
#include "cvcuda/OpResize.hpp"
#include "cvcuda/OpCvtColor.hpp"
#include "cvcuda/OpConvertTo.hpp"
#include "cvcuda/OpCopyMakeBorder.hpp"
#include "cvcuda/OpReformat.hpp"
#include "nvcv/Tensor.hpp"
#include "nvcv/TensorBatch.hpp"
#include "nvcv/TensorDataAccess.hpp"

#include "IEngineLoader.hpp" 
#include "Util/MeiLogger.hpp"
#include "Util/Function.hpp"


/**
 * @brief TensorRT模型加载器
*/
class TrtEngineLoader : public IEngineLoader {
  public:

    // =====================================================================
    // TensorRT核心组件
    // =====================================================================
    std::unique_ptr<nvinfer1::IRuntime>           runtime_          = nullptr;  // TensorRT 运行时  
    std::unique_ptr<nvinfer1::ICudaEngine>        cudaEngine_       = nullptr;  // TensorRT 引擎
    std::unique_ptr<nvinfer1::IExecutionContext>  executionContext_ = nullptr;  // TensorRT 执行上下文
    cudaStream_t                                  meiCudaStream_;               // CUDA 流
    
    // =====================================================================
    // NVCV 张量 （预处理部分）
    // =====================================================================
    nvcv::TensorBatch       imageBatch_;             // 原始输入图像张量
    nvcv::Tensor            imageTensor_;            // 批量输入图像张量    
    nvcv::Tensor            inputTensor_;            // 预处理后输入图像张量  
    nvcv::Tensor            resizedImageTensor_;     // 转换为 RGB 图像张量    
    nvcv::Tensor            rgbImageTensor_;         // 调整大小后的输入图像张量
    nvcv::Tensor            borderImageTensor_;      // 添加边框的图像张量    
    nvcv::Tensor            normalizedImageTensor_;  // 归一化后的图像张量    

    // =====================================================================
    // cvcuda算子
    // =====================================================================
    cvcuda::Stack           stack_;                  // 堆叠
    cvcuda::Resize          resize_;                 // 调整大小
    cvcuda::CvtColor        cvtColor_;               // 转换颜色空间
    cvcuda::CopyMakeBorder  copyMakeBorder_;         // Letterbox填充
    cvcuda::ConvertTo       convertTo_;              // 归一化
    cvcuda::Reformat        reformat_;               // 类型转换(cvcuda中是NHWC, TensorRT中是NCHW)

    // =====================================================================
    // 预定义缓冲区（输出 + 后处理）
    // =====================================================================
    // E2E 输出
    float*                  output0Buffer_ = nullptr; // GPU
    float*                  output1Buffer_ = nullptr; // GPU (Mask Protos)
    std::vector<float>      hostOut0_;                // CPU
    std::vector<float>      hostOut1_;                // CPU
    size_t                  output0Bytes_;
    size_t                  output1Bytes_;
    int                     outElementSize_;      
    // NMS Plugin 输出       
    int*                    numDetBuffer_;            // 检测框数量
    float*                  detBoxesBuffer_;          // 检测框坐标
    float*                  detScoresBuffer_;         // 检测框置信度
    int*                    detClassesBuffer_;        // 检测框类别
    uint8_t*                detMasksBuffer_;          // 分割掩码mask
    torch::Tensor           detectNumbers;            // num_dets
    torch::Tensor           detectBoxes;              // det_boxes
    torch::Tensor           detectScores;             // det_scores
    torch::Tensor           detectClasses;            // det_classes
    torch::Tensor           detectMasks;              // det_masks
    /* 适配旧版本的TensorRT-YOLO segment
      torch::Tensor     masksCropped;
      torch::Tensor     masksOnOrig;
    */
    // 后处理中间缓存
    float*                  detBase_;
    float*                  protoBase_;
    float*                  det_;
    float*                  coeff_;  
    float*                  dst_;
    cv::Mat                 protoMat_;
    cv::Mat                 coeffMat_;
    cv::Mat                 maskFlat_;
    cv::Mat                 mask160_;
    cv::Mat                 mask640_;
    cv::Mat                 maskCrop_;
    cv::Mat                 maskRoiFloat_;
    cv::Mat                 maskRoi_;

    // =====================================================================
    // 输入/输出 相关参数
    // =====================================================================
    int                     inputImageHeight_;      // 输入图像高度
    int                     inputImageWidth_;       // 输入图像宽度
    int                     inputLayerChannels_;    // 模型输入通道数
    int                     inputLayerHeight_;      // 模型输入高度
    int                     inputLayerWidth_;       // 模型输入宽度
    int                     offsetX_;               // 图像resize偏移量X
    int                     offsetY_;               // 图像resize偏移量Y
    int                     batchSize_;             // 批处理大小
    float                   imageScale_;            // 图像缩放比例
    int                     maxOutputNumber_;       // 最大检测框输出数量
    int                     maskClasses_;           // mask类别数
    int                     maskHeight_;            // mask高度
    int                     maskWidth_;             // mask宽度

    // =====================================================================
    // 模型相关参数
    // =====================================================================
    bool                    isSegment_;             // 是否是分割模型
    bool                    isEnd2End_;             // 是否是端到端模型  
    float                   scoreThreshold_;        // 置信度阈值
    float                   maskThreshold_;         // mask阈值



    // =====================================================================
    // 成员函数
    // =====================================================================
    
    /**
     * @brief 构造函数
     * @param enginePath  TensorRT引擎文件路径
     * @param batchSize   批处理大小
     * @param inputImageWidth  输入图像宽度
     * @param inputImageHeight 输入图像高度
     * @param isSegment   是否是分割模型
     * @param isEnd2End   是否是端到端模型
     * @param scoreThreshold 置信度阈值, 默认0.5
     * @param maskThreshold  mask阈值, 默认0.5
    */    
    TrtEngineLoader(const std::string enginePath,   int batchSize, 
                         int inputImageWidth,          int inputImageHeight, 
                        bool isSegment,               bool isEnd2End,
                       float scoreThreshold = 0.5f, float maskThreshold = 0.5f);

    /**
     * @brief 加载TensorRT模型文件
     * @param enginePath  TensorRT模型文件路径
    */
    void loadEngine(const std::string &enginePath);

    /**
     * @brief 设置输入输出大小
    */
    void setInOutputSize();

    /**
     * @brief 初始化输入输出缓冲区
    */
    void initBuffers();

    /**
     * @brief 设置输入图像
     * @param BGRImage  输入图像
     * @param imageId   图像ID
    */
    void setInput(cv::Mat &BGRImage, int imageId) override;
    
    /**
     * @brief 设置输入图像
     * @param rawInput  输入图像(数组形式)
     * @param imageId   图像ID
    */
    void setInput(uint8_t *rawInput, int imageId);
    
    /**
     * @brief 预处理图像
    */
    void preProcess() override;

    /**
     * @brief 执行推理
     * @param BGRImage  输入图像
     * @param imageId   图像ID
     * @param results   推理结果
    */
    void infer() override;

    /**
     * @brief 统一后处理接口, 分割模型调用postProcessSegment, 端到端模型调用postProcessE2E
     * @param results   
    */
    void postProcess(std::vector<InferenceResultStruct> & results) override;

    /**
     * @brief 端到端后处理接口
     * @param results   推理结果
    */
    void postProcessE2E(std::vector<InferenceResultStruct> & results);

    /**
     * @brief NMS后处理接口
     * @param results   推理结果
     */
    void postProcessNMS(std::vector<InferenceResultStruct> & results);

    /**
     * @brief 检查引擎中是否存在指定名称的张量
     * @param name  张量名称
     * @return  存在返回true，否则返回false
     */
    bool hasTensor(const std::string& name) const;

    /**
     * @brief 析构函数，释放资源
     * @param results   推理结果
    */
    ~TrtEngineLoader() override;
};

#endif // WITH_CUDA