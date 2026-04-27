cmake_minimum_required(VERSION 3.16)
project(alexnet_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(alexnet STATIC
  src/alexnet.cpp
  src/conv2d.cpp
  src/dropout.cpp
  src/linear.cpp
  src/lrn.cpp
  src/maxpool2d.cpp
  src/parallel.cpp
  src/relu.cpp
  src/softmax.cpp
  src/tensor.cpp
)

target_include_directories(alexnet PUBLIC include)

add_executable(alexnet_demo src/main.cpp)
target_link_libraries(alexnet_demo PRIVATE alexnet)
