cmake_minimum_required(VERSION 3.8)
project(mei_inference)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 使用对应的加速方案时，需要打开对应的开关
set(WITH_CUDA     ON)
set(WITH_TRTYOLO  OFF)
set(WITH_OPENVINO OFF)

find_package(fmt REQUIRED PATHS /opt/fmt12 NO_DEFAULT_PATH)
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(OpenCV REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(mei_inference_msgs REQUIRED)

file(GLOB_RECURSE SRC_FILES CONFIGURE_DEPENDS src/*.cpp)
add_executable(mei_inference_node ${SRC_FILES})

target_include_directories(mei_inference_node PRIVATE
  ${OpenCV_INCLUDE_DIRS}
  ${CMAKE_SOURCE_DIR}/include
)

ament_target_dependencies(mei_inference_node
  rclcpp
  std_msgs
  sensor_msgs
  mei_inference_msgs
  cv_bridge
)

target_link_libraries(mei_inference_node
  ${OpenCV_LIBS}
  fmt::fmt
)

if(WITH_CUDA)
  project(mei_inference LANGUAGES C CXX CUDA)

  target_compile_definitions(mei_inference_node PRIVATE WITH_CUDA)
  target_include_directories(mei_inference_node PRIVATE
    /usr/local/cuda-13.2/include
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
    /usr/include/x86_64-linux-gnu
    /home/ljh/TensorRT-10.16.1.11/include
    /home/ljh/cvcuda/include
    /opt/libtorch/include
    /opt/libtorch/include/torch/csrc/api/include
  )

  file(GLOB TORCH_LIBS /opt/libtorch/lib/*.so*)

  target_link_directories(mei_inference_node PRIVATE
    /opt/libtorch/lib
    /usr/local/cuda-13.2/lib64
    /home/ljh/TensorRT-10.16.1.11/lib
    /home/ljh/cvcuda/lib
  )

  target_link_libraries(mei_inference_node
    /usr/local/cuda-13.2/lib64/libcudart.so
    ${CMAKE_DL_LIBS}
    nvinfer
    nvinfer_plugin
    /home/ljh/cvcuda/lib/libnvcv_types.so
    /home/ljh/cvcuda/lib/libcvcuda.so
    ${CVCUDA_LIBS}
    /opt/libtorch/lib/libc10.so
    /opt/libtorch/lib/libtorch.so
    /opt/libtorch/lib/libtorch_cpu.so
    /opt/libtorch/lib/libtorch_cuda.so
    fmt::fmt
  )
  message("Using cuda")
elseif(WITH_OPENVINO)
    set(OpenVINO_DIR /home/ljh/thirdpartyLib/openvino/cmake)
    find_package(OpenVINO REQUIRED)
    target_compile_definitions(mei_inference_node PRIVATE WITH_OPENVINO)
    target_include_directories(mei_inference_node PRIVATE
      /home/ljh/thirdpartyLib/openvino/runtime/include
    )
    target_link_libraries(mei_inference_node
      ${CMAKE_DL_LIBS}
      opencv_dnn
      openvino::runtime
    )
    message("Using openvino")
elseif(WITH_TRTYOLO)
    find_package(tensorrt-yolo REQUIRED CONFIG
      PATHS /home/ljh/TensorRT-YOLO/cmake
    )
    target_compile_definitions(mei_inference_node PRIVATE WITH_TRTYOLO)
    target_link_libraries(mei_inference_node
      ${CMAKE_CURRENT_SOURCE_DIR}/lib/libtrtyolo.so
    )
    set_target_properties(mei_inference_node PROPERTIES
      INSTALL_RPATH "$ORIGIN"
      BUILD_RPATH   "$ORIGIN"
    )
    install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/lib/libtrtyolo.so
      DESTINATION lib/${PROJECT_NAME}
    )
    message("Using trtyolo")
endif()

install(TARGETS mei_inference_node
  DESTINATION lib/${PROJECT_NAME}
)
ament_package()
