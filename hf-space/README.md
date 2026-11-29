---
title: Iranian License Plate YOLO26 (WebAssembly)
emoji: 🚗
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
license: cc-by-4.0
short_description: In-browser Iranian Plate Detection with WebAssembly
models:
- nimazerobit/iranian-license-plate-yolo26
---

# 🚗 Iranian License Plate & Character Detection (In-Browser WebAssembly)

Run real-time Iranian vehicle license plate detection and fine-grained character recognition **100% locally in your web browser** using **ONNX Runtime Web** and **WebAssembly / WebGPU**.

- **No server required:** Images and camera feeds never leave your device.
- **Model weights:** Sourced from [nimazerobit/iranian-license-plate-yolo26](https://huggingface.co/nimazerobit/iranian-license-plate-yolo26).
- **Plate Detector:** YOLO26n (99.50% mAP@50)
- **Character detector** uses YOLO26s with an 800 × 800 input and 37 classes. It achieved 98.96% validation mAP@50.

The browser demo loads `plate_character_yolo/best.onnx`. Publish the weights to the model repository before deploying the Space.
