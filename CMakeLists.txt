cmake_minimum_required(VERSION 3.20)

project(tokenizer-cpp VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED 20)

# Complier warnings
if(MSVC)
    add_compile_options(/W4)
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Executable
add_executable(
    tokenizer-cpp
    src/main.cpp
    src/word_counts.cpp
    src/pair_counts.cpp
    src/tokenizer.cpp
)

target_include_directories(tokenizer_cpp PRIVATE include)
