cmake_minimum_required(VERSION 3.8)
project(mei_postprocessor)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(fmt REQUIRED PATHS /opt/fmt12)
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(OpenCV REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(message_filters REQUIRED)
find_package(mei_inference_msgs REQUIRED)

# realsense
include_directories(/usr/include)

# opencv
include_directories(${OpenCV_INCLUDE_DIRS})

include_directories(${CMAKE_SOURCE_DIR}/include)

file(GLOB_RECURSE SRC_FILES src/*.cpp)

add_executable(mei_postprocessor_node 
  ${SRC_FILES} 
)

target_link_libraries(mei_postprocessor_node
  ${OpenCV_LIBS}
  realsense2
  fmt::fmt
)

ament_target_dependencies(mei_postprocessor_node 
  rclcpp 
  std_msgs 
  sensor_msgs 
  mei_inference_msgs
  message_filters
  cv_bridge
)

install(TARGETS mei_postprocessor_node
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
