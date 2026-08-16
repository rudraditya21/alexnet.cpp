cmake_minimum_required(VERSION 3.16)
project(alexnet_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP)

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

if(OpenMP_CXX_FOUND)
  target_link_libraries(alexnet PUBLIC OpenMP::OpenMP_CXX)
  target_compile_definitions(alexnet PRIVATE ALEXNET_USE_OPENMP=1)
else()
  target_compile_definitions(alexnet PRIVATE ALEXNET_USE_OPENMP=0)
endif()

add_executable(alexnet_demo src/main.cpp)
target_link_libraries(alexnet_demo PRIVATE alexnet)
