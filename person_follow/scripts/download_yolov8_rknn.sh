#!/bin/bash
# 从 Radxa 官方 release 下载 yolov8.rknn 模型（无需 apt 源）
# 适用于非 Radxa 板子或 apt 无 rknn-model-zoo 源的情况

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="$(dirname "$SCRIPT_DIR")/model"
DEB_URL="https://github.com/radxa-pkg/rknn_model_zoo/releases/download/1.6.0-1/rknn-model-zoo-rk3588_1.6.0-1_all.deb"
DEB_FILE="/tmp/rknn-model-zoo-rk3588_1.6.0-1_all.deb"

echo "Downloading rknn-model-zoo-rk3588 deb..."
wget -q --show-progress -O "$DEB_FILE" "$DEB_URL" || {
    echo "wget failed, try curl..."
    curl -L -o "$DEB_FILE" "$DEB_URL"
}

echo "Extracting yolov8.rknn from deb..."
mkdir -p /tmp/rknn_extract
cd /tmp/rknn_extract
ar x "$DEB_FILE"
tar xf data.tar.xz 2>/dev/null || tar xf data.tar.gz 2>/dev/null || tar xf data.tar
mkdir -p "$MODEL_DIR"
if [ -f "usr/share/rknn_model_zoo/examples/yolov8/model/yolov8.rknn" ]; then
    cp usr/share/rknn_model_zoo/examples/yolov8/model/yolov8.rknn "$MODEL_DIR/"
    echo "Model saved to: $MODEL_DIR/yolov8.rknn"
else
    echo "Error: yolov8.rknn not found in deb"
    exit 1
fi

rm -rf /tmp/rknn_extract "$DEB_FILE"
echo "Done. Update follow_params.yaml: model_path: \"$MODEL_DIR/yolov8.rknn\""
