cmake_minimum_required(VERSION 3.16)
project(MVIO)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Debug Release RelWithDebInfo MinSizeRel)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(OpenGL REQUIRED)
find_package(GLUT REQUIRED)

add_executable(mvio_app
    src/main.cpp
    dataset/EurocReader.cpp
    observer/Observer.cpp
    src/TrajectoryAlignment.cpp
    visualization/TrajectoryVisualizer.cpp
    mft/src/MonocularTracker.cpp
)

target_compile_definitions(mvio_app PRIVATE
    MVIO_REUSE_PROPAGATION_BUFFERS=1
    MVIO_BLOCK_PROPAGATION=1
)

target_include_directories(mvio_app PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/mft/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(mvio_app PRIVATE
    Eigen3::Eigen
    ${OpenCV_LIBS}
    yaml-cpp
    OpenGL::GL
    OpenGL::GLU
    GLUT::GLUT
)
