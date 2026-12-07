cmake_minimum_required(VERSION 3.16)
project(khoai_slate_pocket_ai LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Tối ưu tốc độ và cảnh báo nghiêm ngặt về con trỏ / ép kiểu
add_compile_options(-O3 -Wall -Wextra -Wshadow -Wpointer-arith)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    add_compile_options(-march=native)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|ARM64")
    add_compile_options(-mcpu=cortex-a55)
endif()

find_package(OpenMP)

include_directories(${CMAKE_SOURCE_DIR}/core/include)

add_executable(khoai_ai_engine
    core/src/main.cpp
    core/src/arena.cpp
    core/src/model.cpp
    core/src/tokenizer.cpp
    core/src/rag_retriever.cpp
    core/src/simd_kernels.cpp
    core/src/math_eval.cpp
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(khoai_ai_engine PRIVATE OpenMP::OpenMP_CXX)
endif()