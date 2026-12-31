#if defined (WITH_OPENVINO)
#include "OpenVINOLoader/OvEngineLoader.hpp"

OvEngineLoader::OvEngineLoader(
    const std::string& modelPath, const std::string &deviceName,
    int batchSize,  int inputImageWidth, int inputImageHeight,
    bool isSegment, bool isEnd2End,
    float scoreThreshold, float iouThreshold, int topK)
    : batchSize_(batchSize),
      inputImageWidth_(inputImageWidth),
      inputImageHeight_(inputImageHeight),
      isSegment_(isSegment),
      isEnd2End_(isEnd2End),
      scoreThreshold_(scoreThreshold),
      iouThreshold_(iouThreshold),
      topK_(topK)
{
  // 模型加载
  model_ = core_.read_model(modelPath);
	compiledModel_ = core_.compile_model(model_, deviceName);
	inferRequest_ = compiledModel_.create_infer_request();

  // 缓存区初始化
	initBuffers();
}

void OvEngineLoader::setInOutputSize() {
  // 输入设置
  inputTensor_   = inferRequest_.get_input_tensor();
  auto inputDims = compiledModel_.input().get_shape();
  if (inputDims[0] != -1) {
		batchSize_ = inputDims[0];
	} else {
		throw std::runtime_error("Dynamic batch size doesn't supported yet !");
	}

  inputLayerChannels_  = inputDims[1];
  inputLayerHeight_    = inputDims[2];
  inputLayerWidth_     = inputDims[3];

  // 检测输出设置
  auto detShape    = compiledModel_.output(detPortIndex_).get_shape();
  outputLayerRows_ = static_cast<int>(detShape[1]);
  outputLayerCols_ = static_cast<int>(detShape[2]);

  // 分割输出设置
  if (isSegment_) {
    auto protoShape = compiledModel_.output(protoPortIndex_).get_shape();
    protoChannels_   = static_cast<int>(protoShape[1]);
    protoHeight_    = static_cast<int>(protoShape[2]);
    protoWidth_     = static_cast<int>(protoShape[3]);
  }

  if(!isEnd2End_) {
    // Normal YOLO output: [Batch, 4 + Cls + MaskCoeffs, Anchors]
    // Rows = 4 + Cls + MaskCoeffs
    int subtract = 4; // cx, cy, w, h
    if (isSegment_) 
      subtract += protoChannels_;
    outputLayerClasses_ = outputLayerRows_ - subtract; 
  }
}

void OvEngineLoader::initBuffers() {
  
  setInOutputSize();
  
  // 计算 Letterbox 参数
  imageScale_ = std::min(
      static_cast<float>(inputLayerWidth_) / static_cast<float>(inputImageWidth_),
      static_cast<float>(inputLayerHeight_) / static_cast<float>(inputImageHeight_)
  );
  int borderWidth = static_cast<int>(std::round(inputImageWidth_ * imageScale_));
  int borderHeight = static_cast<int>(std::round(inputImageHeight_ * imageScale_));
  offsetX_ = (inputLayerWidth_ - borderWidth) / 2;
  offsetY_ = (inputLayerHeight_ - borderHeight) / 2;

  // 预分配 NMS 相关内存
  int reserveSize = isEnd2End_ ? outputLayerRows_ : outputLayerCols_; // 估算最大数量
  boxes_.reserve(reserveSize);
  scores_.reserve(reserveSize);
  labels_.reserve(reserveSize);
  if (!isEnd2End_) colIndices_.reserve(reserveSize); // 非端到端模式，需要保留列索引

  // 预分配分割矩阵
  if (isSegment_) {
    maskRawMat_.create(1,                 protoHeight_ * protoWidth_, CV_32F);
    maskLores_ .create(protoHeight_,      protoWidth_,                CV_32F);
    maskNet_   .create(inputLayerHeight_, inputLayerWidth_,           CV_32F);
  }
}

void OvEngineLoader::setInput(cv::Mat &BGRImage, int imageId) {
  if (imageId >= batchSize_) throw std::runtime_error("Image ID out of batch size");
  inputImage_ = &BGRImage;
}

void OvEngineLoader::preProcess() {
  
  // 计算缩放后的图像尺寸
  int scaledW = static_cast<int>(std::round(inputImageWidth_ * imageScale_));
  int scaledH = static_cast<int>(std::round(inputImageHeight_ * imageScale_));
  // 调整图像大小
  cv::resize(*inputImage_, resizedImage_, cv::Size(scaledW, scaledH));

  canvas_ = cv::Mat(inputLayerHeight_, inputLayerWidth_, CV_8UC3, cv::Scalar(114, 114, 114)).clone();
  resizedImage_.copyTo(canvas_(cv::Rect(offsetX_, offsetY_, scaledW, scaledH))); // 将缩放后的图像复制到画布上
  
  // 正则化 & 维度转化 (HWC->CHW)
  inputDataBuffer_ = inputTensor_.data<float>();
  int area = inputLayerHeight_ * inputLayerWidth_;

  for (int h = 0; h < inputLayerHeight_; ++h) {
    const uchar* ptr = canvas_.ptr<uchar>(h);
    for (int w = 0; w < inputLayerWidth_; ++w) {
        int offset = h * inputLayerWidth_ + w;
        inputDataBuffer_[offset]          = ptr[w*3 + 2] / 255.0f; // R
        inputDataBuffer_[area + offset]   = ptr[w*3 + 1] / 255.0f; // G
        inputDataBuffer_[2*area + offset] = ptr[w*3 + 0] / 255.0f; // B
    }
  }
}

void OvEngineLoader::infer() {
  inferRequest_.infer();
}

void OvEngineLoader::postProcess(std::vector<InferenceResultStruct> & results) {
  
  results.clear();

  // 获取检测头数据指针
  detectTensor_ = inferRequest_.get_output_tensor(detPortIndex_);
  detectDataBuffer_ = detectTensor_.data<float>();

  // 分割还需获取 Proto 数据
  if (isSegment_) {
    protoTensor_ = inferRequest_.get_output_tensor(protoPortIndex_);
    protoMat_ = cv::Mat(protoChannels_, protoHeight_ * protoWidth_, CV_32F, protoTensor_.data<float>());
  }

  // 对应后处理逻辑 
  if (isEnd2End_) {
    postProcessE2E(results);
  } else {
    postProcessNMS(results);
  }
}

void OvEngineLoader::processMask(const cv::Mat& coeff, const cv::Rect& box, InferenceResultStruct& res) {
  // 矩阵乘法: Coeffs * Proto -> RawMask
  cv::gemm(coeff, protoMat_, 1.0, cv::Mat(), 0.0, maskRawMat_); // [1, 25600]
  
  // Reshape & Sigmoid
  maskLores_ = maskRawMat_.reshape(1, protoHeight_); // [160, 160]
  sigmoid(maskLores_);

  // 将 mask 放大回网络输入尺寸
  cv::resize(maskLores_, maskNet_, cv::Size(inputLayerWidth_, inputLayerHeight_), 0, 0, cv::INTER_LINEAR);

  // 计算 Box 在网络输入图中的 ROI
  // 将原图坐标 Box 映射回网络输入坐标
  int net_x = (int)(box.x * imageScale_ + offsetX_);
  int net_y = (int)(box.y * imageScale_ + offsetY_);
  int net_w = (int)(box.width * imageScale_);
  int net_h = (int)(box.height * imageScale_);

  // 边界保护
  net_x = clampInt(net_x, 0, inputLayerWidth_);
  net_y = clampInt(net_y, 0, inputLayerHeight_);
  net_w = clampInt(net_w, 0, inputLayerWidth_ - net_x);
  net_h = clampInt(net_h, 0, inputLayerHeight_ - net_y);

  // 裁剪并生成最终 Mask
  if (net_w > 0 && net_h > 0) {
    cv::Mat crop_mask = maskNet_(cv::Rect(net_x, net_y, net_w, net_h));
    
    // Resize 到原图 Box 大小
    cv::resize(crop_mask, res.maskRoi_, cv::Size(box.width, box.height));

    // 二值化
    cv::threshold(res.maskRoi_, res.maskRoi_, 0.5, 255.0, cv::THRESH_BINARY);
    res.maskRoi_.convertTo(res.maskRoi_, CV_8UC1);
  }
}

void OvEngineLoader::postProcessE2E(std::vector<InferenceResultStruct> & results) {
  // E2E 模式输出格式为 [1, 300, 6] (Boxes, Values)
  // 每一行代表一个框
  for (int i = 0; i < outputLayerRows_; ++i) {
    // 获取当前框的起始指针
    float* row = detectDataBuffer_ + i * outputLayerCols_;
    float score = row[4];
    if (score < scoreThreshold_) continue;

    // 获取坐标 (E2E模型格式为[x1, y1, x2, y2], (x1, y1)为左上角坐标, (x2, y2)为右下角坐标)
    float x1_net = row[0];
    float y1_net = row[1];
    float x2_net = row[2];
    float y2_net = row[3];

    // 反算 Letterbox 到原图坐标
    float x1 = (x1_net - offsetX_) / imageScale_;
    float y1 = (y1_net - offsetY_) / imageScale_;
    float x2 = (x2_net - offsetX_) / imageScale_;
    float y2 = (y2_net - offsetY_) / imageScale_;

    // 边界限制 (Clamp)
    x1 = clampFloat(x1, 0.0f, (float)(inputImageWidth_  - 1));
    y1 = clampFloat(y1, 0.0f, (float)(inputImageHeight_ - 1));
    x2 = clampFloat(x2, 0.0f, (float)(inputImageWidth_  - 1));
    y2 = clampFloat(y2, 0.0f, (float)(inputImageHeight_ - 1));
    
    float width  = x2 - x1;
    float height = y2 - y1;

    if (width <= 0 || height <= 0) continue;

    InferenceResultStruct res;
    res.labelNum_   = static_cast<int>(row[5]);
    res.confidence_ = score;
    res.bboxWidth_  = width;
    res.bboxHeight_ = height;
    res.centerX_    = x1 + width * 0.5f;
    res.centerY_    = y1 + height * 0.5f;
    res.roiX_       = (int)x1;
    res.roiY_       = (int)y1;
    res.hasMask_    = isSegment_;

    if (isSegment_) {
      // E2E 模式 mask 系数通常从 index 6 开始
      // 这里使用局部变量或成员变量均可，假设 processMask 内部处理
      cv::Mat coeffLocal = cv::Mat(1, protoChannels_, CV_32F, row + 6);
      processMask(coeffLocal, cv::Rect(res.roiX_, res.roiY_, (int)width, (int)height), res);
    }
    results.emplace_back(res);
  }
}

void OvEngineLoader::postProcessNMS(std::vector<InferenceResultStruct> & results) {
    // 清理 NMS 相关的临时容器
    boxes_.clear(); 
    scores_.clear(); 
    labels_.clear();
    colIndices_.clear();

    // 输出形状: [1, Channels, Anchors]，需要按列遍历
    // OpenVINO Tensor 数据是连续的，包装成 Mat 方便按列操作
    detectMat_ = cv::Mat(outputLayerRows_, outputLayerCols_, CV_32F, detectDataBuffer_);

    // 遍历所有锚框 (按列)
    for (int col = 0; col < outputLayerCols_; ++col) {
      // 类别分数位于行 [4, 4+numClasses]
      cv::Mat scoresCol = detectMat_.col(col).rowRange(4, 4 + outputLayerClasses_);
      
      double minVal, maxVal;
      cv::Point minLoc, maxLoc;
      cv::minMaxLoc(scoresCol, &minVal, &maxVal, &minLoc, &maxLoc);

      if (maxVal < scoreThreshold_) continue;

      // 输出格式是 [cx, cy, w, h, score, class]，(cx, cy)是识别框中心点
      float cx_net = detectMat_.at<float>(0, col);
      float cy_net = detectMat_.at<float>(1, col);
      float w_net  = detectMat_.at<float>(2, col);
      float h_net  = detectMat_.at<float>(3, col);

      // 反算 Letterbox
      float cx_img = (cx_net - offsetX_) / imageScale_;
      float cy_img = (cy_net - offsetY_) / imageScale_;
      float w_img  = w_net / imageScale_;
      float h_img  = h_net / imageScale_;

      // 转换中心点到左上角，用于OpenCV NMS
      int left   = (int)(cx_img - 0.5f * w_img);
      int top    = (int)(cy_img - 0.5f * h_img);
      int width  = (int)w_img;
      int height = (int)h_img;

      // 存入待选列表
      boxes_.emplace_back(left, top, width, height);
      scores_.push_back((float)maxVal);
      labels_.push_back(maxLoc.y);
      colIndices_.push_back(col); // 保存这一列的索引，以便后续取 Mask 系数
    }

    // 执行 NMS
    if (boxes_.empty()) return;

    keep_.clear();
    cv::dnn::NMSBoxes(boxes_, scores_, scoreThreshold_, iouThreshold_, keep_, 1.0f, topK_);

    // 保存结果
    results.reserve(keep_.size());
    for (int idx : keep_) {
      InferenceResultStruct res;
      const cv::Rect& box = boxes_[idx];

      res.labelNum_   = labels_[idx];
      res.confidence_ = scores_[idx];
      res.roiX_       = box.x;
      res.roiY_       = box.y;
      res.bboxWidth_  = (float)box.width;
      res.bboxHeight_ = (float)box.height;
      res.centerX_    = box.x + box.width * 0.5f;
      res.centerY_    = box.y + box.height * 0.5f;
      res.hasMask_    = isSegment_;

      if (isSegment_) {
        // 普通模式 coeff 起始位置: 4 + numClasses
        // 从原始矩阵中取出对应列的系数部分
        int colId = colIndices_[idx];
        int coeffStart = 4 + outputLayerClasses_;
        
        // 取出一列系数: [Channels, 1]
        cv::Mat coeffCol = detectMat_.col(colId).rowRange(coeffStart, coeffStart + protoChannels_);
        
        // 转置为行向量: [1, Channels] 以匹配 processMask 的输入要求
        cv::Mat coeffRow;
        cv::transpose(coeffCol, coeffRow); 
        
        processMask(coeffRow, box, res);
      }
    results.emplace_back(res);
  }
}

#endif