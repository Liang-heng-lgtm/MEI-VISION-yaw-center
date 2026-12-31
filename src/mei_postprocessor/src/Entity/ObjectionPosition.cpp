#include "Entity/ObjectionPosition.hpp"

ObjectionPosition::ObjectionPosition(float centerX, float centerY, float width, float height) {
    graphRect_ = cv::Rect2f(
        centerX - width / 2.0f,
        centerY - height / 2.0f,
        width,
        height
    );
    graphCenter_ = cv::Point2f(centerX, centerY);
    cameraPosition_ = cv::Point3f(0.0f, 0.0f, 0.0f);
}

ObjectionPosition::ObjectionPosition(const ObjectionPosition& other) {
    graphRect_ = other.graphRect_;
    graphCenter_ = other.graphCenter_;
    cameraPosition_ = other.cameraPosition_;
    distanceXYZ_ = other.distanceXYZ_;
    distanceXY_ = other.distanceXY_;
}

void ObjectionPosition::setCameraPosition(float x, float y, float z) {
    cameraPosition_.x = x;
    cameraPosition_.y = y;
    cameraPosition_.z = z;

    calcDistanceXYZ();
    calcDistanceXY();
}

void ObjectionPosition::offsetToEncodingDisk(MeiCamera& camera) {
    cv::Mat positionMatrix = (cv::Mat_<float>(3, 1) <<  cameraPosition_.x, 
													    cameraPosition_.y, 
														cameraPosition_.z);
    positionMatrix = camera.rollRotateMatrix_ * camera.yawRotateMatrix_* camera.pitchRotateMatrix_ * positionMatrix;

    cameraPosition_.x = positionMatrix.at<float>(0, 0) + camera.cameraPose_.XOffsetToDisk_;
    cameraPosition_.y = positionMatrix.at<float>(1, 0) + camera.cameraPose_.YOffsetToDisk_;
    cameraPosition_.z = positionMatrix.at<float>(2, 0) + camera.cameraPose_.ZOffsetToDisk_;

    calcDistanceXYZ();
    calcDistanceXY();
}

void ObjectionPosition::calcDistanceXYZ() {
  distanceXYZ_ = std::sqrt(pow(cameraPosition_.x, 2)
	                       + pow(cameraPosition_.y, 2)
	                       + pow(cameraPosition_.z, 2));
}

void ObjectionPosition::calcDistanceXY() {
  distanceXY_ = std::sqrt(pow(cameraPosition_.x, 2)
                        + pow(cameraPosition_.y, 2));
}


