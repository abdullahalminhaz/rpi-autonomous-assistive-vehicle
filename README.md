# Autonomous Assistive Vehicle & Multimodal Aid for Visually Impaired Users

**Author & Presenter:** Abdullah Al Minhaz — Department of Electrical and Electronic Engineering (EEE), Jamalpur Science & Technology University (JSTU)  
**Demo & Video Showcase:** [LinkedIn Project Post](https://lnkd.in/p/gcfa4y4N)  
**Presentation Deck:** [`Final_Presentation.pptx`](https://docs.google.com/presentation/d/13hHHpmSxX_0ys_uB8WTPqgc2E9-FHPjV/edit?usp=sharing&ouid=112691894008595542058&rtpof=true&sd=true)

---

## Overview

This repository documents the embedded computer vision, autonomous navigation, and assistive hardware modules developed for an **Autonomous Car, Currency Counter, and Barcode Reader for Visually Impaired Users**. Built on **Raspberry Pi** with **Picamera2**, **OpenCV**, **YOLOv8n**, and **gpiozero**, the prototype provides Level-2 autonomous lane tracking, stop-sign compliance, Bangladeshi currency recognition, and IoT safety telemetry.

---

## Core System Modules

1. **Autonomous Lane Tracking & Stop-Sign Compliance (`src/main.py`):**
   - **Bird's-Eye Inverse Perspective Warp:** Transforms `720x560` camera frames into a `400x240` top-down view and combines intensity thresholding (`235–255`) with Canny edge detection (`400, 600`).
   - **Histogram Lane Localization & Lane-End U-Turn:** Computes vertical pixel intensity histograms across rows `140:240` to track left/right lane boundaries relative to centerline `x = 188 px`, and triggers an autonomous `2.0 s` differential right U-turn when full-frame white density exceeds `33,000`.
   - **YOLOv8n Stop-Sign Detection & Pinhole Ranging:** Runs `yolov8n.pt` (COCO class `11`) and estimates physical distance ($D = \frac{W_{\text{known}} \times f_{\text{px}}}{W_{\text{bbox}}}$ with $W_{\text{known}} = 6\text{ cm}, f_{\text{px}} = 1280\text{ px}$), triggering a deterministic **5-second full stop** when $D \le 50\text{ cm}$.
   - **7-Level PWM Differential Motor Control:** Maps discrete lateral error bands to straight drive (`0.25` duty cycle) and progressive differential left/right turns (`0.10`, `0.15`, `0.25` PWM duty cycles).
2. **Bangladeshi Currency Recognition (10, 20, 50, 100 BDT):** Machine-learning banknote classification module for real-time denomination identification.
3. **IoT Location Sharing & Safety Alerts:** GPS + GSM SMS location reporting paired with ultrasonic (`HC-SR04`), IR obstacle, fire, and anti-theft alarm modules.

---

## Prototype & Experimental Validation

- ![Slide 6 Figure](assets/slide6_fig2.png)
- ![Slide 10 Figure](assets/slide10_fig5.png)
- ![Slide 2 Figure](assets/slide2_fig1.png)
- ![Slide 10 Figure](assets/slide10_fig4.jpg)

*(Upload your 4 demo clips—`video_1.mp4` through `video_4.mp4`—directly into this repository's `assets/` or `demos/` folder or attach them to a GitHub Release so reviewers can stream the split-screen camera-vs-track validation directly.)*

---

## Hardware & GPIO Pinout (BCM Numbering)

| Component | Raspberry Pi BCM Pin | Function |
| :--- | :--- | :--- |
| **Right Motor Forward / Backward** | `GPIO 5` / `GPIO 23` | H-Bridge Direction Control |
| **Right Motor Enable (PWM)** | `GPIO 13` | Hardware PWM Speed Control |
| **Left Motor Forward / Backward** | `GPIO 24` / `GPIO 27` | H-Bridge Direction Control |
| **Left Motor Enable (PWM)** | `GPIO 12` | Hardware PWM Speed Control |
| **Camera Module** | CSI Port | Raspberry Pi Camera (`Picamera2`) |

---

## Quick Start (Raspberry Pi OS)

```bash
sudo apt update && sudo apt install -y python3-picamera2 python3-opencv
pip install -r requirements.txt
python3 src/main.py
```
Press **`q`** in any OpenCV window to safely stop the motors and exit.
