#!/bin/bash
# 安装 RKNN 运行时库 librknnrt.so
# 解决 "Can not find dynamic library on RK3588!" 报错

set -e
LIB_URL="https://raw.githubusercontent.com/airockchip/rknn-toolkit2/master/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so"
TARGET_DIR="/usr/lib"

echo "Downloading librknnrt.so for RK3588 aarch64..."
sudo wget -q --show-progress -O "$TARGET_DIR/librknnrt.so" "$LIB_URL" || {
    echo "wget failed, try curl..."
    sudo curl -L -o "$TARGET_DIR/librknnrt.so" "$LIB_URL"
}

echo "Updating library cache..."
sudo ldconfig

echo "Done. Verify with: ldconfig -p | grep rknnrt"
