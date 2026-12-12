#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p build
glslc -O native/role.comp -o build/role.spv
c++ -std=c++17 -O2 -shared -fPIC native/role.cpp -lvulkan -o build/libbs2role.so
glslc -O -DNETS=3u native/role.comp -o build/role3.spv
c++ -std=c++17 -O2 -DTRIPLE -shared -fPIC native/role.cpp -lvulkan -o build/libbs2triple.so
