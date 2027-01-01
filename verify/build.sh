#!/bin/sh
# Intent: build fj_check.exe against an existing llama.cpp build made with MinGW clang on Windows (shared libraries, dynamic backends).
# Constraints: LLAMA_CPP_DIR (default ../llama.cpp) must hold build/bin with the DLLs; reads it only, writes only into this folder. Boundary conditions: stops on the first error; a re-run overwrites the exe.
set -e
cd "$(dirname "$0")"
L=${LLAMA_CPP_DIR:-../llama.cpp}
B=$(cd "$L/build/bin" && (pwd -W 2>/dev/null || pwd))
clang++ -std=c++17 -O2 -D_WIN32_WINNT=0x0A00 -DFJ_CPU_DLL="\"$B/ggml-cpu.dll\"" -I$L/include -I$L/ggml/include fj_check.cpp -o fj_check.exe \
  $L/build/src/libllama.dll.a $L/build/ggml/src/libggml.dll.a $L/build/ggml/src/libggml-base.dll.a
