#include "Util/Function.hpp"

void drawInferenceResults(cv::Mat &image, std::vector<InferenceResultStruct> &result) {
  for(int i = 0; i < result.size(); i++) {
    cv::Rect2f r2f = cv::Rect2f(
        result[i].roiX_,
        result[i].roiY_,
        result[i].bboxWidth_,
        result[i].bboxHeight_
      );
    cv::rectangle(
      image,
      r2f,
      GREEN,
      2
    );
    cv::putText(
      image,
      format("id: {}, Label: {}  Conf: {:.2f}", i, result[i].labelNum_, result[i].confidence_),
      cv::Point(
          static_cast<int>(result[i].roiX_),
          static_cast<int>(result[i].roiY_ - 10)
      ),
      cv::FONT_HERSHEY_SIMPLEX,
      0.8,
      RED,
      2
    );
    if (!result[i].hasMask_)
        continue;
    // ================= 2. 计算 ROI =================
    cv::Rect r_int(
        static_cast<int>(std::floor(r2f.x)),
        static_cast<int>(std::floor(r2f.y)),
        static_cast<int>(std::ceil(r2f.width)),
        static_cast<int>(std::ceil(r2f.height))
    );

    cv::Rect rect = r_int & cv::Rect(0, 0,
                                    image.cols,
                                    image.rows);

    cv::Mat roi = image(rect);

    cv::Mat srcMask = result[i].maskRoi_;

    // resize（mask用最近邻更合适）
    cv::Mat maskResized;
    cv::resize(srcMask, maskResized, rect.size(), 0, 0, cv::INTER_NEAREST);

    double minv=0, maxv=0;
    cv::minMaxLoc(maskResized, &minv, &maxv);

    // 统一转成 CV_8UC1 0/255
    cv::Mat maskU8;
    if (maskResized.type() == CV_8UC1) {
        double maxv = 0;
        cv::minMaxLoc(maskResized, nullptr, &maxv);
        if (maxv <= 1.0) maskResized.convertTo(maskU8, CV_8UC1, 255.0);
        else maskU8 = maskResized;
    } else {
        cv::Mat f;
        if (maskResized.depth() == CV_32F) f = maskResized;
        else maskResized.convertTo(f, CV_32F);

        cv::threshold(f, f, 0.5, 255.0, cv::THRESH_BINARY);
        f.convertTo(maskU8, CV_8UC1);
    }

    // 颜色mask并混合
    cv::Mat color_mask(roi.size(), roi.type(), BLUE);
    cv::Mat blended;
    double a = 0.4;
    cv::addWeighted(color_mask, a, roi, 1.0 - a, 0, blended);

    // 仅mask区域覆盖
    blended.copyTo(roi, maskU8);
  }
}

#if defined(WITH_TRTYOLO)

void ToInferenceResults(
    const trtyolo::DetectRes& res, 
    std::vector<InferenceResultStruct>& results,
    int imgW, int imgH)
{
  results.clear();
  int n = std::min<int>(
      res.num,
      std::min({(int)res.classes.size(), (int)res.scores.size(), (int)res.boxes.size()})
  );
  results.reserve(n);

  for (int i = 0; i < n; ++i) {
    const auto& b = res.boxes[i];

    float x1 = b.left;
    float y1 = b.top;
    float x2 = b.right;
    float y2 = b.bottom;

    // 更稳：避免右 < 左、下 < 上
    if (x2 < x1) std::swap(x1, x2);
    if (y2 < y1) std::swap(y1, y2);

    InferenceResultStruct r;
    r.labelNum_   = res.classes[i];
    r.confidence_ = res.scores[i];

    r.bboxWidth_  = x2 - x1;
    r.bboxHeight_ = y2 - y1;
    r.centerX_    = (x1 + x2) * 0.5f;
    r.centerY_    = (y1 + y2) * 0.5f;

    // 你的定义：floor(center - w/2)
    r.roiX_ = (int)std::floor(r.centerX_ - r.bboxWidth_  * 0.5f);
    r.roiY_ = (int)std::floor(r.centerY_ - r.bboxHeight_ * 0.5f);

    // 可选：把 roi clamp 到图内，防止越界
    if (imgW > 0 && imgH > 0) {
        r.roiX_ = clampInt(r.roiX_, 0, imgW - 1);
        r.roiY_ = clampInt(r.roiY_, 0, imgH - 1);
    }

    // DetectRes 没有 mask
    r.hasMask_ = false;
    r.maskRoi_ = cv::Mat();

    results.push_back(std::move(r));
  }
}

void ToInferenceResults(
  const trtyolo::SegmentRes& res, 
  std::vector<InferenceResultStruct>& results,
  int imgW, int imgH, 
  float maskThr)
{
  results.clear();
  int n = std::min<int>(
      res.num,
      std::min({(int)res.classes.size(), (int)res.scores.size(),
                (int)res.boxes.size(), (int)res.masks.size()})
  );
  results.reserve(n);

  for (int i = 0; i < n; ++i) {
    const auto& b = res.boxes[i];
    const auto& m = res.masks[i];

    float x1f = b.left;
    float y1f = b.top;
    float x2f = b.right;
    float y2f = b.bottom;

    if (x2f < x1f) std::swap(x1f, x2f);
    if (y2f < y1f) std::swap(y1f, y2f);

    // ROI 整数化
    int x1 = (int)std::floor(x1f);
    int y1 = (int)std::floor(y1f);
    int x2 = (int)std::ceil (x2f);
    int y2 = (int)std::ceil (y2f);

    // clamp 到图内
    if (imgW > 0 && imgH > 0) {
        x1 = clampInt(x1, 0, imgW - 1);
        y1 = clampInt(y1, 0, imgH - 1);
        x2 = clampInt(x2, 0, imgW);
        y2 = clampInt(y2, 0, imgH);
    }

    int roiW = std::max(0, x2 - x1);
    int roiH = std::max(0, y2 - y1);

    InferenceResultStruct r;
    r.labelNum_   = res.classes[i];
    r.confidence_ = res.scores[i];

    r.bboxWidth_  = x2f - x1f;
    r.bboxHeight_ = y2f - y1f;
    r.centerX_    = (x1f + x2f) * 0.5f;
    r.centerY_    = (y1f + y2f) * 0.5f;

    r.roiX_ = x1;
    r.roiY_ = y1;

    r.hasMask_ = false;
    r.maskRoi_ = cv::Mat();

    if (roiW <= 0 || roiH <= 0) {
        results.push_back(std::move(r));
        continue;
    }

    // 防止 i 越界/空mask
    if (i >= (int)res.masks.size()) {
        results.push_back(std::move(r));
        continue;
    }
    // 必须严格校验：width/height/data
    if (m.width <= 0 || m.height <= 0) {
        results.push_back(std::move(r));
        continue;
    }
    const size_t need = (size_t)m.width * (size_t)m.height;
    if (m.data.size() < need) {
        results.push_back(std::move(r));
        continue;
    }

    cv::Mat mask32f_ref(m.height, m.width, CV_32FC1, (void*)m.data.data());
    if (mask32f_ref.empty()) {
        results.push_back(std::move(r));
        continue;
    }

    cv::Mat roi32f;
    cv::resize(mask32f_ref, roi32f, cv::Size(roiW, roiH), 0, 0, cv::INTER_NEAREST);

    r.maskRoi_ = FloatMaskToBinaryU8(roi32f, maskThr);
    r.hasMask_ = !r.maskRoi_.empty();

    results.push_back(std::move(r));
  }
}
#endif
