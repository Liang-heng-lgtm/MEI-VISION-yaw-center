#if defined (WITH_CUDA)

#include "TensorRTLoader/TrtEngineLoader.hpp"



TrtEngineLoader::TrtEngineLoader(
     const std::string enginePath, int batchSize, 
     int inputImageWidth,   int inputImageHeight, 
     bool isSegment,       bool isEnd2End,
    float scoreThreshold, float maskThreshold)
    : batchSize_(batchSize),
      inputImageWidth_(inputImageWidth), inputImageHeight_(inputImageHeight),
      isSegment_(isSegment), isEnd2End_(isEnd2End),
      scoreThreshold_(scoreThreshold), maskThreshold_(maskThreshold)
{
  initLibNvInferPlugins(&trtLogger, "");
	loadEngine(enginePath);
	initBuffers();
}

void TrtEngineLoader::loadEngine(const std::string &enginePath) {
  LOGGER(Logger::INFO, format("Loading engine from {} ...", enginePath), true);

  // 以二进制打开反序列化engine文件
  std::ifstream inputFileStream(enginePath, std::ios::binary);
  if (!inputFileStream.is_open()) {
      throw std::runtime_error(format("Failed to open engine file: {}", enginePath));
  }
  // 获取文件大小并分配足够空间
  inputFileStream.seekg(0, std::ios::end);
  std::streamsize engineSize = inputFileStream.tellg();
  inputFileStream.seekg(0, std::ios::beg);
  // 读取模型文件
  std::vector<unsigned char> modelData(engineSize);
  inputFileStream.read(reinterpret_cast<char*>(modelData.data()), engineSize);
  // 创建 TensorRT Runtime
  runtime_.reset(nvinfer1::createInferRuntime(trtLogger));
  // 反序列化引擎
  cudaEngine_.reset(runtime_->deserializeCudaEngine(modelData.data(), engineSize));
  // 创建执行上下文
  executionContext_.reset(cudaEngine_->createExecutionContext());
  
  LOGGER(Logger::INFO, "Load engine successfully", true);
}

bool TrtEngineLoader::hasTensor(const std::string& name) const {
    int nbIOTensors = cudaEngine_->getNbIOTensors();
    for (int i = 0; i < nbIOTensors; ++i) {
        const char* tensorName = cudaEngine_->getIOTensorName(i);
        if (tensorName && name == tensorName) {
            return true;
        }
    }
    return false;
}

void TrtEngineLoader::setInOutputSize() {
    auto inputDims = cudaEngine_->getTensorShape("images");

    if (inputDims.d[0] != -1) {
        batchSize_ = inputDims.d[0];
    } else {
        throw std::runtime_error("Engine batch size is dynamic, please set batch size when initializing TrtEngineLoader");
    }

    inputLayerChannels_ = inputDims.d[1];
    inputLayerHeight_   = inputDims.d[2];
    inputLayerWidth_    = inputDims.d[3];

    const bool hasOutput0    = hasTensor("output0");
    const bool hasNumDets    = hasTensor("num_dets");
    const bool hasDetBoxes   = hasTensor("det_boxes");
    const bool hasDetScores  = hasTensor("det_scores");
    const bool hasDetClasses = hasTensor("det_classes");
    const bool hasDetMasks   = hasTensor("det_masks");
    const bool hasOutput1    = hasTensor("output1");

    // 自动识别模型类型
    if (hasOutput0) {
        isEnd2End_ = true;
        LOGGER(Logger::INFO, "Model Type: End2End", true);

        auto outDims = cudaEngine_->getTensorShape("output0");
        maxOutputNumber_ = outDims.d[1];
        outElementSize_  = outDims.d[2];

        if (hasOutput1) {
            isSegment_ = true;
            auto out1 = cudaEngine_->getTensorShape("output1");
            maskClasses_ = out1.d[1];
            maskHeight_  = out1.d[2];
            maskWidth_   = out1.d[3];
        } else {
            isSegment_ = false;
        }
    }
    else if (hasNumDets && hasDetBoxes && hasDetScores && hasDetClasses) {
        isEnd2End_ = false;
        LOGGER(Logger::INFO, "Model Type: NMS Plugin Detect/Segment", true);

        auto detBoxesDims = cudaEngine_->getTensorShape("det_boxes");
        // [B, MaxDet, 4]
        maxOutputNumber_ = detBoxesDims.d[1];

        if (hasDetMasks) {
            isSegment_ = true;
            auto detMasksDims = cudaEngine_->getTensorShape("det_masks");
            maskHeight_ = detMasksDims.d[2];
            maskWidth_  = detMasksDims.d[3];
        } else {
            isSegment_ = false;
        }
    }
    else {
        throw std::runtime_error("Unsupported model outputs. Cannot determine detect/segment or E2E/NMS mode.");
    }
}


void TrtEngineLoader::initBuffers() {
  
  setInOutputSize();

  // 计算图像缩放比例及缩放后的中心偏移
  imageScale_ = std::min(
      static_cast<float>(inputLayerWidth_) / static_cast<float>(inputImageWidth_),
      static_cast<float>(inputLayerHeight_) / static_cast<float>(inputImageHeight_)
  );
  int borderWidth  = inputImageWidth_ * imageScale_;
  int borderHeight = inputImageHeight_ * imageScale_;
  offsetX_ = (inputLayerWidth_ - borderWidth) / 2;
  offsetY_ = (inputLayerHeight_ - borderHeight) / 2;

  cudaStreamCreate(&meiCudaStream_);

  // 分配、绑定输入内存
  int inputTensorSize = batchSize_ * inputLayerChannels_ * inputLayerWidth_ * inputLayerHeight_;
  inputTensor_ = nvcv::Tensor(batchSize_, {inputLayerWidth_, inputLayerHeight_}, nvcv::FMT_RGBf32p);
  executionContext_->setInputShape("images", nvinfer1::Dims4{batchSize_, inputLayerChannels_, inputLayerHeight_, inputLayerWidth_});
  executionContext_->setTensorAddress("images", inputTensor_.exportData<nvcv::TensorDataStridedCuda>()->basePtr());

  if(isEnd2End_) {
    // 端到端逻辑
    // 分配、绑定输出内存
    output0Bytes_ = (size_t)batchSize_ * maxOutputNumber_ * outElementSize_ * sizeof(float);
    cudaMalloc(&output0Buffer_, output0Bytes_);
    hostOut0_.resize(batchSize_ * maxOutputNumber_ * outElementSize_);
    executionContext_->setTensorAddress("output0", output0Buffer_);

    if (isSegment_) {
        output1Bytes_ = (size_t)batchSize_ * maskClasses_ * maskHeight_ * maskWidth_ * sizeof(float);
        cudaMalloc(&output1Buffer_, output1Bytes_);
        hostOut1_.resize(batchSize_ * maskClasses_ * maskHeight_ * maskWidth_);
        executionContext_->setTensorAddress("output1", output1Buffer_);
    }
  } else {
    // Efficient_EMS逻辑
    // 分配、绑定输出内存
    cudaMalloc(&numDetBuffer_,      batchSize_ * sizeof(int));
    cudaMalloc(&detBoxesBuffer_,    batchSize_ * maxOutputNumber_ * 4 * sizeof(float));
    cudaMalloc(&detScoresBuffer_,   batchSize_ * maxOutputNumber_ * sizeof(float));
    cudaMalloc(&detClassesBuffer_,  batchSize_ * maxOutputNumber_ * sizeof(int));
    
    executionContext_->setTensorAddress("num_dets",    numDetBuffer_);
    executionContext_->setTensorAddress("det_boxes",   detBoxesBuffer_);
    executionContext_->setTensorAddress("det_scores",  detScoresBuffer_);
    executionContext_->setTensorAddress("det_classes", detClassesBuffer_);
    
    if (isSegment_) {
      /* 适配旧版本的TensorRT-YOLO segment
        cudaMalloc(&detMasksBuffer_, 	batchSize_ * maxOutputNumber_ * maskHeight_ * maskWidth_ * sizeof(uint8_t));
      */
      cudaMalloc(&detMasksBuffer_, batchSize_ * maxOutputNumber_ * maskHeight_ * maskWidth_ * sizeof(float));
      executionContext_->setTensorAddress("det_masks", detMasksBuffer_);
    }
  }

  // 初始化预处理 Tensor
  imageBatch_ = nvcv::TensorBatch(batchSize_);
  for (int i = 0; i < batchSize_; ++i) {
      imageBatch_.pushBack(nvcv::Tensor(1, {inputImageWidth_, inputImageHeight_}, nvcv::FMT_BGR8));
  }
  imageTensor_           = nvcv::Tensor(batchSize_, {inputImageWidth_, inputImageHeight_}, nvcv::FMT_BGR8);
  resizedImageTensor_    = nvcv::Tensor(batchSize_, {borderWidth, borderHeight}, nvcv::FMT_BGR8);
  rgbImageTensor_        = nvcv::Tensor(batchSize_, {borderWidth, borderHeight}, nvcv::FMT_RGB8);
  borderImageTensor_     = nvcv::Tensor(batchSize_, {inputLayerWidth_, inputLayerHeight_}, nvcv::FMT_RGB8);
  normalizedImageTensor_ = nvcv::Tensor(batchSize_, {inputLayerWidth_, inputLayerHeight_}, nvcv::FMT_RGBf32);
}

void TrtEngineLoader::setInput(cv::Mat &BGRImage, int imageId) {
  setInput(BGRImage.data, imageId);
}

void TrtEngineLoader::setInput(uint8_t *rawInput, int imageId) {
  if (imageId >= batchSize_) {
      throw std::runtime_error(format("ImageId {} exceeded batch size limit {}", imageId, batchSize_));
  }
	auto it = imageBatch_.begin();
	while (--imageId >= 0) it++;
  auto singleImageBuffer = it->exportData<nvcv::TensorDataStridedCuda>();
  // 把图像数据从 CPU 拷贝到 GPU tensor
  cudaMemcpyAsync(singleImageBuffer->basePtr(), rawInput, singleImageBuffer->stride(0), cudaMemcpyHostToDevice, meiCudaStream_);
}

void TrtEngineLoader::preProcess() {
  // 将多个输入图像堆叠到一个批量tensor中
  stack_(meiCudaStream_, imageBatch_, imageTensor_);
  // 调整图像大小
  resize_(meiCudaStream_, imageTensor_, resizedImageTensor_, NVCV_INTERP_LINEAR);
  // 转换颜色空间
  cvtColor_(meiCudaStream_, resizedImageTensor_, rgbImageTensor_, NVCV_COLOR_BGR2RGB);
  // 填充图像边界(Letterbox)
  copyMakeBorder_(meiCudaStream_, rgbImageTensor_, borderImageTensor_,
                  offsetY_, offsetX_, NVCV_BORDER_CONSTANT, {114, 114, 114, 0});
  // 归一化图像数据
  convertTo_(meiCudaStream_, borderImageTensor_, normalizedImageTensor_, 1.0 / 255.0, 0);
  // NHWC → NCHW (cvcuda中使用的是NHWC格式存储，但是TensorRT需要NCHW格式)
  reformat_(meiCudaStream_, normalizedImageTensor_, inputTensor_);
  cudaStreamSynchronize(meiCudaStream_);
}

void TrtEngineLoader::infer() {
  executionContext_->enqueueV3(meiCudaStream_);
  cudaStreamSynchronize(meiCudaStream_);
}

void TrtEngineLoader::postProcess(std::vector<InferenceResultStruct> & results) {
  // 根据模型类型选择不同的后处理方法
  if (isEnd2End_) {
    postProcessE2E(results);
  } else {
    postProcessNMS(results);
  }
}

void TrtEngineLoader::postProcessE2E(std::vector<InferenceResultStruct> & results) {
  
  results.clear();
  // 把识别结果从GPU拷贝到CPU
  cudaMemcpy(hostOut0_.data(), output0Buffer_, output0Bytes_, cudaMemcpyDeviceToHost);
  if (isSegment_) {
    cudaMemcpy(hostOut1_.data(), output1Buffer_, output1Bytes_, cudaMemcpyDeviceToHost);
  }

  // 解析识别结果
  for (int b = 0; b < batchSize_; ++b) {
    detBase_ = hostOut0_.data() + (size_t)b * maxOutputNumber_ * outElementSize_;
    protoBase_ = isSegment_ ? (hostOut1_.data() + (size_t)b * maskClasses_ * maskHeight_ * maskWidth_) : nullptr;

    for (int i = 0; i < maxOutputNumber_; ++i) {
      det_ = detBase_ + (size_t)i * outElementSize_;
      
      // 这里的输出格式是 [x1, y1, x2, y2, score, class]。（x1, y1）, （x2, y2）识别框左上角和右下角的坐标
      float x1 = det_[0];
      float y1 = det_[1];
      float x2 = det_[2];
      float y2 = det_[3];
      float score = det_[4];
      int   clsId = (int)det_[5];

      // 置信度过滤
      if (score < scoreThreshold_) continue; 

      // 坐标边界限定
      float x1_in = clampFloat(x1, 0.0f, (float)(inputLayerWidth_  - 1));
      float y1_in = clampFloat(y1, 0.0f, (float)(inputLayerHeight_ - 1));
      float x2_in = clampFloat(x2, 0.0f, (float)(inputLayerWidth_  - 1));
      float y2_in = clampFloat(y2, 0.0f, (float)(inputLayerHeight_ - 1));
      if (x2_in <= x1_in || y2_in <= y1_in) continue;

      // 坐标还原
      float x1_org = (x1_in - offsetX_) / imageScale_;
      float y1_org = (y1_in - offsetY_) / imageScale_;
      float x2_org = (x2_in - offsetX_) / imageScale_;
      float y2_org = (y2_in - offsetY_) / imageScale_;

      x1_org = clampFloat(x1_org, 0.0f, (float)(inputImageWidth_  - 1));
      y1_org = clampFloat(y1_org, 0.0f, (float)(inputImageHeight_ - 1));
      x2_org = clampFloat(x2_org, 0.0f, (float)(inputImageWidth_  - 1));
      y2_org = clampFloat(y2_org, 0.0f, (float)(inputImageHeight_ - 1));

      float bw = x2_org - x1_org;
      float bh = y2_org - y1_org;
      if (bw < 1.0f || bh < 1.0f) continue;

      InferenceResultStruct r;
      r.labelNum_   = clsId;
      r.confidence_ = score;
      r.centerX_    = x1_org + bw * 0.5f;
      r.centerY_    = y1_org + bh * 0.5f;
      r.bboxWidth_  = bw;
      r.bboxHeight_ = bh;
      r.roiX_ = (int)std::floor(x1_org);
      r.roiY_ = (int)std::floor(y1_org);
      r.hasMask_ = isSegment_;

      if (isSegment_) {
        int roiW = std::max(1, (int)std::ceil(bw));
        int roiH = std::max(1, (int)std::ceil(bh));

        // 矩阵运算生成 Mask
        // det_[6...] 是 mask coefficients
        coeff_ = det_ + 6;
        const int HW = maskHeight_ * maskWidth_;
        
        // 使用 OpenCV 计算
        protoMat_ = cv::Mat(maskClasses_, HW, CV_32F, const_cast<float*>(protoBase_));
        coeffMat_ = cv::Mat(1, maskClasses_, CV_32F, const_cast<float*>(coeff_));
        cv::gemm(coeffMat_, protoMat_, 1.0, cv::noArray(), 0.0, maskFlat_);

        // // Sigmoid
        // dst_ = (float*)maskFlat_.data;
        // for (int p = 0; p < HW; ++p) dst_[p] = sigmoidf_func(dst_[p]);
        
        // Sigmoid
        sigmoid(maskFlat_); 

        // Resize 160x160 -> 640x640
        mask160_ = cv::Mat(maskHeight_, maskWidth_, CV_32F, dst_);
        cv::resize(mask160_, mask640_, cv::Size(inputLayerWidth_, inputLayerHeight_), 0, 0, cv::INTER_LINEAR);

        // Crop 到 bbox
        int x1c = clampInt((int)std::floor(x1_in), 0, inputLayerWidth_  - 1);
        int y1c = clampInt((int)std::floor(y1_in), 0, inputLayerHeight_ - 1);
        int x2c = clampInt((int)std::ceil (x2_in), 0, inputLayerWidth_  - 1);
        int y2c = clampInt((int)std::ceil (y2_in), 0, inputLayerHeight_ - 1);
        if (x2c <= x1c || y2c <= y1c) continue;
        
        // 裁剪
        maskCrop_ = mask640_(cv::Rect(x1c, y1c, x2c - x1c, y2c - y1c));
        // Resize 到原图 ROI 大小
        cv::resize(maskCrop_, maskRoiFloat_, cv::Size(roiW, roiH), 0, 0, cv::INTER_LINEAR);
        // 二值化
        r.maskRoi_ = cv::Mat(roiH, roiW, CV_8UC1);
        for (int yy = 0; yy < roiH; ++yy) {
          const float* srcRow = maskRoiFloat_.ptr<float>(yy);
          uint8_t* dstRow = r.maskRoi_.ptr<uint8_t>(yy);
          for (int xx = 0; xx < roiW; ++xx) {
            dstRow[xx] = (srcRow[xx] >= maskThreshold_) ? 255 : 0;
          }
        }
      }
      results.push_back(std::move(r));
    }
  }
}

void TrtEngineLoader::postProcessNMS(std::vector<InferenceResultStruct> & results) {
  
  results.clear();

	detectNumbers = torch::from_blob(
										numDetBuffer_	, 
										{batchSize_		, 1}, 
										torch::dtype(torch::kInt32).device(torch::kCUDA)
									);
	detectBoxes 	= torch::from_blob(
										detBoxesBuffer_	, 
										{batchSize_ * maxOutputNumber_, 4}, 
										torch::dtype(torch::kFloat).device(torch::kCUDA)
									);
	detectScores	= torch::from_blob(
										detScoresBuffer_, 
										{batchSize_, maxOutputNumber_}, 
										torch::dtype(torch::kFloat).device(torch::kCUDA)
									);
	detectClasses = torch::from_blob(
										detClassesBuffer_, 
										{batchSize_	, maxOutputNumber_}, 
										torch::dtype(torch::kInt32).device(torch::kCUDA)
									);

  // 将检测框从 (x1, y1, x2, y2) 转换为 (cx, cy, w, h) 并进行坐标还原
	detectBoxes.slice(1, 2, 3) = (detectBoxes.slice(1, 2, 3) - detectBoxes.slice(1, 0, 1)) / imageScale_;
	detectBoxes.slice(1, 3, 4) = (detectBoxes.slice(1, 3, 4) - detectBoxes.slice(1, 1, 2)) / imageScale_;
	detectBoxes.slice(1, 0, 1) = (detectBoxes.slice(1, 0, 1) - offsetX_) / imageScale_ + detectBoxes.slice(1, 2, 3) * 0.5;
	detectBoxes.slice(1, 1, 2) = (detectBoxes.slice(1, 1, 2) - offsetY_) / imageScale_ + detectBoxes.slice(1, 3, 4) * 0.5;

  // GPU → CPU
	detectNumbers = detectNumbers.to(torch::kCPU);
	detectBoxes 	= detectBoxes.to(torch::kCPU);
	detectScores 	= detectScores.to(torch::kCPU);
	detectClasses = detectClasses.to(torch::kCPU);

	// 解析检测结果
	auto detectNumbersAccess 	= detectNumbers.accessor<int, 2>();
	auto detectBoxesAccess 		= detectBoxes.accessor<float, 2>();
	auto detectScoresAccess 	= detectScores.accessor<float, 2>();
	auto detectClassesAccess 	= detectClasses.accessor<int, 2>();

    if (isSegment_)  {
    // 适配新版本的TensorRT-YOLO segment
    detectMasks = torch::from_blob(
        detMasksBuffer_,
        {batchSize_, maxOutputNumber_, maskHeight_, maskWidth_},
        torch::dtype(torch::kFloat32).device(torch::kCUDA)
    );
    /* 
      //适配旧版本的TensorRT-YOLO segment
			detectMasks = torch::from_blob(
												detMasksBuffer_, 
												{batchSize_, maxOutputNumber_, maskHeight_, maskWidth_}, 
												torch::dtype(torch::kUInt8).device(torch::kCUDA)
											);
			if (detectMasks.max().item<float>() > 1.5f) {  // 0~255 -> 0~1
				detectMasks.div_(255.0f);

        // 裁 letterbox
			const int borderH = (int)std::round(inputImageHeight_ * imageScale_);
			const int borderW = (int)std::round(inputImageWidth_  * imageScale_);
			const int y0 = std::max(0, offsetY_), y1 = std::min(inputLayerHeight_,  y0 + borderH);
			const int x0 = std::max(0, offsetX_), x1 = std::min(inputLayerWidth_,   x0 + borderW);

			masksCropped = detectMasks.index({ 
				torch::indexing::Slice(), 
				torch::indexing::Slice(), 
				torch::indexing::Slice(y0, y1), 
				torch::indexing::Slice(x0, x1) 
			});

			masksOnOrig = torch::nn::functional::interpolate(
				masksCropped,
				torch::nn::functional::InterpolateFuncOptions()
						.size(std::vector<int64_t>{inputImageHeight_, inputImageWidth_})
						.mode(torch::kNearest)
			);
		*/
  }

  for (int batchSize = 0; batchSize < batchSize_; ++batchSize) {
		for (int index = 0; index < detectNumbersAccess[batchSize][0]; ++index) {

			InferenceResultStruct resultStruct;
			resultStruct.labelNum_ 	 = detectClassesAccess[batchSize][index];
			resultStruct.confidence_ = detectScoresAccess[batchSize][index];
			resultStruct.centerX_ 	 = detectBoxesAccess[batchSize * maxOutputNumber_ + index][0];
			resultStruct.centerY_		 = detectBoxesAccess[batchSize * maxOutputNumber_ + index][1];
			resultStruct.bboxWidth_  = detectBoxesAccess[batchSize * maxOutputNumber_ + index][2];
			resultStruct.bboxHeight_ = detectBoxesAccess[batchSize * maxOutputNumber_ + index][3];
			resultStruct.hasMask_ 	 = isSegment_;
			
			if(!isSegment_) {
				results.emplace_back(std::move(resultStruct));
				continue;
			}

			/* 适配旧版本的TensorRT-YOLO segment

				auto mi = masksOnOrig.index({ batchSize, index });                 // [H,W] float

				// 阈值 -> UInt8(0/255) -> CPU
				auto bin = mi.gt(0.5f).to(torch::kUInt8).mul_(255).to(torch::kCPU).contiguous();

				int x1i = std::max(0, (int)std::floor(resultStruct.centerX_ - resultStruct.bboxWidth_/2));
				int y1i = std::max(0, (int)std::floor(resultStruct.centerY_ - resultStruct.bboxHeight_/2));
				int x2i = std::min(inputImageWidth_ -1, (int)std::ceil (resultStruct.centerX_ + resultStruct.bboxWidth_/2));
				int y2i = std::min(inputImageHeight_-1,(int)std::ceil (resultStruct.centerY_ + resultStruct.bboxHeight_/2));
				if (x2i<=x1i || y2i<=y1i) continue;

				resultStruct.roiX_ = x1i;
				resultStruct.roiY_ = y1i;

				auto binCrop = bin.index({ 
					torch::indexing::Slice(y1i, y2i+1), 
					torch::indexing::Slice(x1i, x2i+1) 
				}).contiguous();
				cv::Mat maskCrop(binCrop.size(0), binCrop.size(1), CV_8UC1, binCrop.data_ptr<uint8_t>());
				resultStruct.maskRoi_ = maskCrop.clone();
			*/

			// 适配新版本的TensorRT-YOLO segment
	
			// 先算 ROI
			int x1i = std::max(0, (int)std::floor(resultStruct.centerX_ - resultStruct.bboxWidth_/2));
			int y1i = std::max(0, (int)std::floor(resultStruct.centerY_ - resultStruct.bboxHeight_/2));
			int x2i = std::min(inputImageWidth_ - 1,  (int)std::ceil (resultStruct.centerX_ + resultStruct.bboxWidth_/2));
			int y2i = std::min(inputImageHeight_ - 1, (int)std::ceil (resultStruct.centerY_ + resultStruct.bboxHeight_/2));
			if (x2i <= x1i || y2i <= y1i) continue;

			int roiW = x2i - x1i + 1;
			int roiH = y2i - y1i + 1;

			resultStruct.roiX_ = x1i;
			resultStruct.roiY_ = y1i;

			// 取出 mask
			auto m = detectMasks.index({ batchSize, index });        // [Hm, Wm] float 0~1

			// resize 到 bbox 尺寸： [1,1,Hm,Wm] -> [1,1,roiH,roiW]
			auto m4 = m.unsqueeze(0).unsqueeze(0);
			auto mResize = torch::nn::functional::interpolate(
					m4,
					torch::nn::functional::InterpolateFuncOptions()
            .size(std::vector<int64_t>{roiH, roiW})
            .mode(torch::kBilinear)
            .align_corners(false)
			).squeeze(0).squeeze(0);

			// 阈值化 -> uint8 0/255 -> CPU
			auto bin = mResize.gt(0.5f).to(torch::kUInt8).mul_(255).to(torch::kCPU).contiguous();

			// 转 cv::Mat
			maskRoi_ = cv::Mat(bin.size(0), bin.size(1), CV_8UC1, bin.data_ptr<uint8_t>());
			resultStruct.maskRoi_ = maskRoi_.clone();

			results.emplace_back(std::move(resultStruct));
		}
	}
}

TrtEngineLoader::~TrtEngineLoader() {
  cudaStreamDestroy(meiCudaStream_);
  if (output0Buffer_) cudaFree(output0Buffer_);
  if (output1Buffer_) cudaFree(output1Buffer_);
  if (numDetBuffer_) cudaFree(numDetBuffer_);
  if (detBoxesBuffer_) cudaFree(detBoxesBuffer_);
  if (detScoresBuffer_) cudaFree(detScoresBuffer_);
  if (detClassesBuffer_) cudaFree(detClassesBuffer_);
  if (detMasksBuffer_) cudaFree(detMasksBuffer_);
}

#endif