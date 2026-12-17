cmake_minimum_required(VERSION 3.22)
project(dfine_seg_ros LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(dfine_seg_msgs REQUIRED)
find_package(dfine_seg REQUIRED)  # the C++ core (cpp/ of this repo): dfine_seg::dfine_seg, dfine_seg::v4l2
find_package(yaml-cpp REQUIRED)
find_package(JPEG REQUIRED)  # libjpeg-turbo

if(TARGET yaml-cpp::yaml-cpp)
  set(YAML_TARGET yaml-cpp::yaml-cpp)
else()
  set(YAML_TARGET yaml-cpp)
endif()

# ---- the node, as a component library (+ a standalone executable, below). No CUDA code here:
# the GPU work is libdfine_seg's.
add_library(dfine_seg_component SHARED src/seg_node.cpp src/jpeg.cpp)
target_include_directories(dfine_seg_component PRIVATE src)
target_link_libraries(dfine_seg_component dfine_seg::dfine_seg dfine_seg::v4l2 ${YAML_TARGET} JPEG::JPEG)
ament_target_dependencies(dfine_seg_component rclcpp rclcpp_components sensor_msgs std_msgs dfine_seg_msgs)
target_compile_options(dfine_seg_component PRIVATE -Wall -Wextra -O2)
rclcpp_components_register_node(dfine_seg_component
  PLUGIN "dfine_seg_ros::SegNode"
  EXECUTABLE dfine_seg_node)

add_executable(latency_probe src/latency_probe.cpp)
ament_target_dependencies(latency_probe rclcpp sensor_msgs dfine_seg_msgs)
target_compile_options(latency_probe PRIVATE -Wall -Wextra -O2)

install(TARGETS dfine_seg_component
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)
install(TARGETS latency_probe DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})
install(PROGRAMS tools/compare_dump.py tools/bench.sh DESTINATION lib/${PROJECT_NAME})

ament_package()
