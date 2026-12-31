# MEI-VISION-2026 Camera-Framework for ROS2 V3.0

&emsp;&emsp;基于摄像头任务，在2026年设计出的**ROS2框架**，旨在使得代码模块化、规范化、体系化，希望使得每年的代码维护更加容易，优化思路更加清晰。  
&emsp;&emsp;目标检测：目前以**YOLO**方案为主，**集成检测任务Detect、分割任务Segment**。  
&emsp;&emsp;后端处理：集成测距模块，所给示例中包括**双目相机测距流**、**单目相机PnP测距流**两种。

## 一、整体框架

&emsp;&emsp;基本思路是，将特定逻辑或功能拆分成对应ROS2节点，节点间目前仅依赖话题进行通信。最终整个系统的启动依赖于launch文件，通过yaml配置文件配置模型路径、模型类型、输入规格、加速方式等参数，无需编译即可实现切换。  
&emsp;&emsp;框架具体内容如下：

+ mei_inference_msgs: 自定义ROS消息格式，统一了detect和segment的输出格式。  
+ mei_bringup: 维护launch文件、yaml配置文件、模型文件夹。
+ mei_interface：推理节点，支持TensorRT、OpenVINO、TensorRT-YOLO三种加速方式，将推理结果绘制到图像上并通过话题发布。
+ mei_postprocessor: 后处理节点，解析识别结果，进行测距等逻辑处理。

&emsp;&emsp;每一个节点均有对应的yaml配置文件，用于配置该节点的参数，名字和节点名称相同：

+ mei_inference.yaml: 配置模型路径、模型类型、输入规格、加速方式等参数。
+ mei_postprocessor.yaml: 后处理节点配置文件，配置图像规格、对应图像话题等参数。
+ realsense.yaml: realsense相机启动配置文件。

## 二、构建

&emsp;&emsp;请先确保已经安装好了对应的依赖库（暂时）：

+ 模型部署：

  + Pytorch
  + Cuda、Cudnn、TensorRT
  + OpenVINO
+ 模型转化 & GPU加速方案：
  + [TensorRT-YOLO](https://github.com/laugh12321/TensorRT-YOLO)
+ 相关驱动：
  + [realsense-ros](https://github.com/realsenseai/realsense-ros)  
&emsp;&emsp;安装好依赖库后，进入工作空间根目录，执行以下命令进行构建：
```bash
colcon build --symlink-install  # 通过链接可以使得修改参数后无需重新编译
```

## 三、使用
&emsp;&emsp;可以根据自己的需求，增加或删减节点，并最终通过修改launch文件搭建自己的pipeline。所给示例的功能是：调用YOLO模型进行识别，按照相机类型对每一个识别出的物体进行测距，并将结果在终端中打印。
```bash
# source
source install/setup.bash
# launch
ros2 launch mei_bringup mei_camera.launch.py
```