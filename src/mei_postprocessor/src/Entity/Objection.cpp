#include "Entity/Objection.hpp"
#include <string>

Objection::Objection(int labelNum, float confidence, 
                     float centerX,  float centerY, 
                     float width,    float height,
                     bool hasMask)
    : labelNum_(labelNum),
      confidence_(confidence),
      position_(centerX, centerY, width, height), 
      hasMask_(hasMask)
{
}

Objection::Objection(const Objection& other)
    : labelNum_(other.labelNum_),
      confidence_(other.confidence_),
      position_(other.position_)
{
}

void Objection::setCameraPosition(float x, float y, float z) {
    position_.setCameraPosition(x, y, z);
}

void Objection::offsetToEncodingDisk(MeiCamera& camera) {
    position_.offsetToEncodingDisk(camera);
}

cv::Point3f Objection::cameraPosition() const {
    return position_.cameraPosition_;
}

cv::Rect2f Objection::graphRect() const{
    return position_.graphRect_;
}

cv::Point2f Objection::graphCenter() const{
    return position_.graphCenter_;
}

void Objection::setMaskRoi(const cv::Mat &maskRoi) {
    maskRoi_ = maskRoi.clone();
}

cv::Mat Objection::getMaskRoi() const {
    return maskRoi_;
}

std::string Objection::toString() const {
    return format("labelNum: {}, confidence: {:.2f}, position: [{}, {}, {}]",
                        labelNum_, confidence_,
                        position_.cameraPosition_.x, position_.cameraPosition_.y, position_.cameraPosition_.z
                      );
}

