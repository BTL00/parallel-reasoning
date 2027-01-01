# Intent: build the two parallel reasoning engines and their unit tests against a llama.cpp source tree.
# Constraints: needs -DLLAMA_CPP_DIR=<llama.cpp checkout>; llama.cpp options (GGML_CUDA, GGML_VULKAN, ...) pass through unchanged.
# Boundary conditions: a missing LLAMA_CPP_DIR builds and runs only the unit tests, which do not need llama.cpp.
cmake_minimum_required(VERSION 3.14)
project(parallel-reasoning CXX C)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
enable_testing()

add_executable(test-logic tests/test-logic.cpp)
target_include_directories(test-logic PRIVATE src)
add_test(NAME test-logic COMMAND test-logic)

set(LLAMA_CPP_DIR "" CACHE PATH "llama.cpp source tree")
if (LLAMA_CPP_DIR)
    set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    add_subdirectory(${LLAMA_CPP_DIR} llama.cpp)
    find_package(Threads REQUIRED)
    foreach (NAME fork-join parallel-reasoning)
        add_executable(llama-${NAME} src/${NAME}.cpp)
        target_link_libraries(llama-${NAME} PRIVATE llama-common llama Threads::Threads)
    endforeach()
endif()
