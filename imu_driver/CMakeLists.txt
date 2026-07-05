cmake_minimum_required(VERSION 3.8)
project(imu_driver)

# Default to C++17
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

# Find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)

# Include directories
include_directories(include)

# Library: IM948 protocol implementation
add_library(im948_CMD SHARED
  src/im948_CMD.cpp
)
target_include_directories(im948_CMD PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
ament_target_dependencies(im948_CMD
  rclcpp
  sensor_msgs
)
target_compile_options(im948_CMD PRIVATE -Wno-deprecated-declarations)

# Executable: IMU driver node (uses direct Linux termios, no libserial)
add_executable(imu_driver_node
  src/imu_driver_node.cpp
)
target_include_directories(imu_driver_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(imu_driver_node
  im948_CMD
)
ament_target_dependencies(imu_driver_node
  rclcpp
  sensor_msgs
  std_msgs
)
target_compile_options(imu_driver_node PRIVATE -Wno-deprecated-declarations)

# Install
install(TARGETS im948_CMD
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(TARGETS imu_driver_node
  DESTINATION lib/${PROJECT_NAME}
)

# Install headers
install(DIRECTORY include/
  DESTINATION include
)

# Install launch files
install(DIRECTORY launch/
  DESTINATION share/${PROJECT_NAME}/launch
)

ament_package()
