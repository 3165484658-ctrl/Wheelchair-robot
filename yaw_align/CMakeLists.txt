cmake_minimum_required(VERSION 3.8)
project(yaw_align)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclpy REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(geometry_msgs REQUIRED)

# 生成自定义 srv 接口 (yaw_align/srv/AlignYawStep)
# rosidl_default_runtime 已在 package.xml 中声明，
# 编译后会自动生成 Python 模块 yaw_align/srv/AlignYawStep 供节点 import
rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/AlignYawStep.srv"
)

# 安装 Python 节点脚本
install(PROGRAMS
  scripts/yaw_align_node
  DESTINATION lib/${PROJECT_NAME}
)

# 安装 launch 文件
install(DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
