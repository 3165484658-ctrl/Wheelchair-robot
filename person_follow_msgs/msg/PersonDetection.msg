# 人体检测结果（单个人）
std_msgs/Header header

# 图像中的 bbox 中心（像素）
float32 center_x
float32 center_y

# bbox 尺寸（像素）
float32 bbox_width
float32 bbox_height

# 估计距离（米），基于 bbox 高度推算
float32 estimated_distance

# 置信度 0~1
float32 confidence

# COCO 类别 ID，0=person；debug 全类显示时使用
int32 class_id
