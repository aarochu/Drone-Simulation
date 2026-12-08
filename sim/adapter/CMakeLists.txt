cmake_minimum_required(VERSION 3.22)
project(ballcatch_gz_adapter CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Gazebo Jetty ships unversioned CMake packages (gz-transport 15, gz-msgs 12).
find_package(gz-transport REQUIRED)
find_package(gz-msgs REQUIRED)

add_executable(gz_adapter gz_adapter.cpp)
target_compile_options(gz_adapter PRIVATE -Wall -Wextra)
target_link_libraries(gz_adapter PRIVATE gz-transport::gz-transport gz-msgs::gz-msgs)
