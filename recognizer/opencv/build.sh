#!/usr/bin/env bash
# Build recognizer/opencv/wasm/: OpenCV, as the Python pipeline
# uses, with SIMD (the builds on npm have none) and only the
# functions in functions.py. Needs Docker; takes a few minutes.
#
#   recognizer/opencv/build.sh <work dir>
set -euo pipefail

version=4.13.0
emsdk=4.0.15
here=$(cd "$(dirname "$0")" && pwd)
work=$(mkdir -p "$1" && cd "$1" && pwd)

cd "$work"
[ -f opencv.tar.gz ] || curl -fsSL -o opencv.tar.gz "https://github.com/opencv/opencv/archive/refs/tags/$version.tar.gz"
rm -rf "opencv-$version"
tar xzf opencv.tar.gz
cp "$here/functions.py" functions.py
# The heap grows as needed: start small. DEMANGLE_SUPPORT no longer exists.
sed -i.orig -e 's/TOTAL_MEMORY=128MB -s WASM_MEM_MAX=1GB/INITIAL_MEMORY=32MB -s MAXIMUM_MEMORY=1GB/' \
  -e 's/-s MODULARIZE=1/-s MODULARIZE=1 -s EXPORT_ES6=1/' -e '/DEMANGLE_SUPPORT/d' -e 's/-s FORCE_FILESYSTEM=1 --use-preload-plugins/-s FILESYSTEM=0/' \
  "opencv-$version/modules/js/CMakeLists.txt"

image=emscripten/emsdk:$emsdk
[ "$(uname -m)" = arm64 ] && image=$image-arm64
docker run --rm -v "$work:/work" -w /work -u "$(id -u):$(id -g)" -e HOME=/tmp "$image" \
  emcmake python3 "opencv-$version/platforms/js/build_js.py" build \
  --opencv_dir "/work/opencv-$version" --build_wasm --simd --disable_single_file --config /work/functions.py \
  --cmake_option="-DBUILD_LIST=core,imgproc,js" --build_flags="-O3 -sENVIRONMENT=web,worker,node -sSTACK_SIZE=1MB"

mkdir -p "$here/wasm"
# opencv_js.js as linked: opencv.js is that in a wrapper ES modules do not need.
cp build/bin/opencv_js.js "$here/wasm/opencv_js.mjs"
cp build/bin/opencv_js.wasm "$here/wasm/opencv_js.wasm"
chmod 644 "$here"/wasm/*
