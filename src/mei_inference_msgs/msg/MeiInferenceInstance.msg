int32   label_num  # 物体识别类别ID   
float32 confidence     # 物体识别置信度

# box: 原图坐标系
float32 center_x        # bbox中心点x坐标
float32 center_y        # bbox中心点y坐标
float32 bbox_width         # bbox宽度
float32 bbox_height         # bbox高度

# 分割相关数据
bool has_mask     # 是否包含mask
int32 roi_x       # = floor(centerX - bboxWidth/2)
int32 roi_y       # = floor(centerY - bboxHeight/2)
sensor_msgs/Image mask_roi   # 单通道 uint8，roi尺寸