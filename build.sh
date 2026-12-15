#!/bin/sh
# Builds the native libraries in fleetsize/native (Linux and macOS).  Set CXX to choose the compiler.
set -e
cd "$(dirname "$0")/fleetsize/native"
for f in core fixing weighted multi color wright; do
    ${CXX:-g++} -O2 -std=c++17 -DNDEBUG -shared -fPIC "$f.cpp" -o "lib$f.so"
done
echo "All libraries built."
