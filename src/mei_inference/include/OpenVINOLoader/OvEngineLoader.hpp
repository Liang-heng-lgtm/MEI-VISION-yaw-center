#pragma once

#if defined(WITH_OPENVINO)

#include <vector>
#include <filesystem>

// OpenVINO & OpenCV
#include <openvino/openvino.hpp>
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

#include "IEngineLoader.hpp"
#include "Util/Function.hpp"
#include "define.hpp"

/**
 * @brief OpenVINO 模型加载器
*/
class OvEngineLoader : public IEngineLoader {
  public:

    // =====================================================================
    // OpenVINO 运行时组件
    // =====================================================================
    ov::Core                   core_;                // OpenVINO Runtime 入口
    std::shared_ptr<ov::Model> model_;               // 原始模型
    ov::CompiledModel          compiledModel_;       // 已编译模型
    ov::InferRequest           inferRequest_;        // 推理请求句柄

    // =====================================================================
    // Tensor / 指针
    // =====================================================================
    ov::Tensor                 inputTensor_;         // 输入：images (NCHW float32)
    ov::Tensor                 detectTensor_;        // 检测输出张量
    ov::Tensor                 protoTensor_;         // 分割输出张量
    float*                     inputDataBuffer_;     // 输入数据指针
    float*                     detectDataBuffer_;    // 检测输出数据指针

    // =====================================================================
    // 图像处理缓存 （预处理部分）
    // =====================================================================
    cv::Mat*                   inputImage_;          // 输入图片
    cv::Mat                    resizedImage_;        // 调整大小后的图片
    cv::Mat                    canvas_;              // (中间处理变量)

     // =====================================================================
    // 预定义缓冲区（输出 + 后处理）
    // =====================================================================
    std::vector<cv::Rect>      boxes_;
    std::vector<float>         scores_;
    std::vector<int>           labels_;
    std::vector<int>           colIndices_;          // 记录原始列索引
    std::vector<int>           keep_;                // NMS结果
    float*                     row_;
    cv::Mat                    protoMat_;            // [C, H*W]
    cv::Mat                    maskRawMat_;          // [1, H*W] 乘法结果
    cv::Mat                    maskLores_;           // [H, W] reshape后
    cv::Mat                    maskNet_;             // [InputH, InputW] 放大到网络尺寸
    cv::Mat                    coeffMat_;      
    cv::Mat                    detectMat_;    
    cv::Mat                    scoresCol_;

    // =====================================================================
    // 输入/输出 相关参数
    // =====================================================================
    int                        inputImageHeight_;    // 输入图片Height
    int                        inputImageWidth_;     // 输入图片Width
    int                        inputLayerChannels_;  // 模型输入Channels
    int                        inputLayerHeight_;    // 模型输入Height
    int                        inputLayerWidth_;     // 模型输入Width
    int                        offsetX_;             // 缩放后图像中心偏移量X
    int                        offsetY_;             // 缩放后图像中心偏移量Y
    int                        batchSize_;           // 输入 batch
    float                      imageScale_;          // 缩放比例
    int                        outputLayerRows_;     // E2E: Boxes数量 ; Normal: Channels数量
    int                        outputLayerCols_;     // E2E: Values数量; Normal: Anchors数量
    int                        outputLayerClasses_;  // Normal: Classes数量
    int                        protoHeight_ ;        // 分割高度
    int                        protoWidth_ ;         // 分割宽度
    int                        protoChannels_ ;      // 分割维度

    // =====================================================================
    // 模型相关参数
    // =====================================================================
    bool                       isSegment_;           // 是否为分割模型
    bool                       isEnd2End_;           // 是否为端到端模型
    float                      scoreThreshold_;      // 置信度阈值
    float                      iouThreshold_;        // 分割模型中，IoU阈值
    int                        topK_;                // 最大保留目标个数
    const int                  detPortIndex_   = 0;  // 检测张量端口索引
    const int                  protoPortIndex_ = 1;  // 分割张量端口索引

    // =====================================================================
    // 成员函数
    // =====================================================================

    /** 
     * @brief 构造函数
     * @param modelPath 模型路径
     * @param deviceName 加速设备名称
     * @param batchSize 批处理大小
     * @param inputImageWidth 输入图像宽度
     * @param inputImageHeight 输入图像高度
     * @param isSegment 是否为分割模型
     * @param isEnd2End 是否为端到端模型
     * @param scoreThreshold 置信度阈值
     * @param iouThreshold 分割模型中，IoU阈值
     * @param topK 最大保留目标个数
    */
    OvEngineLoader(const std::string& modelPath, const std::string &deviceName,
                    int batchSize,  int inputImageWidth, int inputImageHeight,
                    bool isSegment, bool isEnd2End,
                    float scoreThreshold = 0.25f, float iouThreshold = 0.45f, 
                    int topK = 100);
    
    /**
     * @brief 设置输入输出大小
    */
    void setInOutputSize();
    
    /**
     * @brief 初始化缓冲区
    */
    void initBuffers();

    /**
     * @brief 设置输入图像
     * @param BGRImage 输入图像
     * @param imageId 图像ID
    */
    void setInput(cv::Mat &BGRImage, int imageId) override;
    
    /**
     * @brief 预处理
    */
    void preProcess() override;
    
    /**
     * @brief 推理
    */
    void infer() override;
    
    /**
     * @brief 统一后处理接口
     * @param results 后处理结果
    */
    void postProcess(std::vector<InferenceResultStruct> & results) override;
    
    /**
     * @brief 分割结果后处理
     * @param coeff 分割结果
     * @param box 目标框
     * @param res 后处理结果
    */
    void processMask(const cv::Mat& coeff, const cv::Rect& box, InferenceResultStruct& res);
   
    /**
     * @brief 端到端模型后处理接口
     * @param results 后处理结果
    */
    void postProcessE2E(std::vector<InferenceResultStruct> & results);
   
    /**
     * @brief NMS后处理接口
     * @param results 后处理结果
    */
    void postProcessNMS(std::vector<InferenceResultStruct> & results);

    /**
     * @brief 析构函数
    */
    ~OvEngineLoader() override = default;
  };

#endif // WITH_OPENVINO