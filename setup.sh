#!/bin/bash
set -e
cd "$(dirname "$0")"
sudo apt update
sudo apt install -y python3-opencv python3-numpy python3-venv wget
python3 -m venv --system-site-packages venv
./venv/bin/pip install tflite-runtime || ./venv/bin/pip install ai-edge-litert
mkdir -p models && cd models
wget -O m.tgz https://storage.googleapis.com/download.tensorflow.org/models/mobilenet_v1_2018_08_02/mobilenet_v1_1.0_224_quant.tgz
tar -xzf m.tgz && rm m.tgz
wget -O labels.txt https://storage.googleapis.com/download.tensorflow.org/data/ImageNetLabels.txt
cd ..
echo "Готово. Запуск: ./venv/bin/python classify.py"
