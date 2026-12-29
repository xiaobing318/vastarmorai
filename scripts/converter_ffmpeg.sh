#!/usr/bin/env bash
# Build only the demuxers, decoders and still-image output used by materials.
# Run in a writable directory with the two unpacked upstream source trees.
set -euo pipefail
export LC_ALL=C SOURCE_DATE_EPOCH=0
jobs=${2:-2}
target=()
cd zlib-1.4
case "$1" in
    linux)
        CC=gcc sh configure --static
        make -j"$jobs" libz.a
        ;;
    windows)
        prefix=
        if [[ $OSTYPE == linux* ]]; then
            prefix=x86_64-w64-mingw32-
            target+=(--enable-cross-compile --cross-prefix="$prefix")
        else
            export PATH=/ucrt64/bin:/usr/bin
        fi
        make -j"$jobs" -f win32/Makefile.gcc PREFIX="$prefix" libz.a
        target+=(--arch=x86_64 --target-os=mingw32 --enable-w32threads --disable-pthreads
                 --extra-ldflags="-static -Wl,--no-insert-timestamp")
        ;;
    *) exit 2 ;;
esac

cd ../ffmpeg-8.1.4
./configure "${target[@]}" \
    --disable-autodetect --disable-network --disable-doc --disable-debug --disable-x86asm \
    --disable-ffplay --disable-avdevice --disable-everything --enable-static --disable-shared \
    --enable-zlib --extra-cflags=-I../zlib-1.4 --extra-ldflags=-L../zlib-1.4 \
    --enable-protocol=file,pipe --enable-demuxer=mov,matroska,gif \
    --enable-parser=h264,vp9,gif --enable-decoder=h264,vp9,gif \
    --enable-muxer=image2,image2pipe --enable-encoder=png \
    --enable-filter=scale,format,select,fps,trim,setpts,transpose,vflip,hflip,crop,thumbnail,setsar,pad
make -j"$jobs"
