# 제어 계층 빠른 경로 (C++). 범위와 단계는 ../docs/CPP_FAST_PATH.md 참고.
cmake_minimum_required(VERSION 3.16)
project(ctl_fast_path CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# 골든 테스트가 Python 과 1e-9 안에서 맞으려면 연산이 합쳐지면 안 된다.
#   -ffp-contract=off : a*b+c 를 FMA 로 합치지 않는다
#   -ffast-math, -march=native 금지 (연산 순서/정밀도가 바뀐다)
add_compile_options(-Wall -Wextra -Wpedantic -ffp-contract=off)

add_library(ctl_core STATIC
  src/trajectory/track.cpp
  src/trajectory/blender.cpp
  src/trajectory/player.cpp
  src/loop/fast_loop.cpp
)
target_include_directories(ctl_core PUBLIC include)
find_package(Threads REQUIRED)
target_link_libraries(ctl_core PUBLIC Threads::Threads)  # hal/threaded_hal.hpp 의 I/O 스레드

# ----------------------------------------------------------------------
option(CTL_BUILD_TESTS "Build tests" ON)
if(CTL_BUILD_TESTS)
  enable_testing()
  find_package(GTest REQUIRED)
  find_package(nlohmann_json REQUIRED)

  add_executable(ctl_tests
    tests/test_units.cpp
    tests/test_golden.cpp
  )
  target_link_libraries(ctl_tests PRIVATE ctl_core GTest::gtest_main nlohmann_json::nlohmann_json)
  target_compile_definitions(ctl_tests PRIVATE CTL_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden")

  # malloc 을 가로채므로 다른 테스트와 분리한 실행 파일로 둔다
  add_executable(ctl_test_no_alloc tests/test_no_alloc.cpp)
  target_link_libraries(ctl_test_no_alloc PRIVATE ctl_core)

  add_test(NAME units_and_golden COMMAND ctl_tests)
  add_test(NAME no_alloc COMMAND ctl_test_no_alloc)
endif()
