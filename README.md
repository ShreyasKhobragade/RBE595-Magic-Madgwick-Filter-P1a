<div align="center">
  
# Magic Madgwick Filter for Attitude Estimation (P1a)
### Hands-On Aerial Robotics [RBE595]

[![Filter](https://img.shields.io/badge/Filter-Madgwick-orange.svg)](#)
[![Sensor Fusion](https://img.shields.io/badge/Sensor%20Fusion-IMU-blue.svg)](#)
[![Framework](https://img.shields.io/badge/Language-Python-green.svg)](#)

*Implementation of the Madgwick filter for estimating the underlying 3D orientation fusing high-speed data from 6-DoF Inertial Measurement Units (IMUs).*

</div>

---

## 📖 Overview

This repository holds Project 1a (P1a) of the *Hands-On Aerial Robotics* course. This project implements a cutting-edge sensor fusion algorithm known as the **Madgwick Filter** to process raw readings from an ArduIMU+ V2 (3-axis gyroscope and 3-axis accelerometer).

### Why the Madgwick Filter?
Raw accelerometer and gyroscope outputs are inherently noisy. 
- **Gyroscopes** suffer from low-frequency drift.
- **Accelerometers** are susceptible to high-frequency jitter.

The Madgwick filter relies on a quaternion representation of orientation, employing a gradient descent algorithm to fuse accelerometer and gyroscope measurements. It significantly avoids the singularities found in Euler angles while maintaining a computationally lightweight footprint, making it ideal for the limited on-board processing of drones.

---

## 🚀 Execution & Methodology

### 1. Data Processing
Data extraction pipelines parse `.mat` files containing synchronization arrays across multiple timestamped testing bins. 
- Calibrated the raw sensor values using scale vectors and predetermined bias matrices to mitigate noise.
- Synchronized disparate timings between the drone's IMU and the Vicon global coordinate ground-truth system using Timestamp matching and `Slerp` interpolation.

### 2. Algorithmic Breakdown
The framework explores different orientation techniques before culminating in the Madgwick approach:
- **Gyro-only Integration:** Computed the orientation matrix strictly utilizing the integrated values of the 3-axis Gyroskop.
- **Accelerometer-only Tracking:** Mapped gravity vectors mathematically tracking the rotations across isolated scenarios.
- **Complementary Filter:** A weighted \\( \\alpha \\) fusion filter manually blending both sensor values.
- **Madgwick Filter:** The culminating phase calculating the exact 3D orientation (roll, pitch, yaw) and benchmarking outputs against the precise `Vicon` motion capture validation test sets.

---

## 📁 Repository Structure

```text
RBE595-Magic-Madgwick-Filter-P1a/
├── Code/                  # Extraction processing and Filter algorithms
├── Data/                  # Testing and Training sets for IMU and Vicon Ground Truths
├── IMUParams.mat          # Calibration matrices for Accelerometer Biases and Scales
├── Report.pdf             # Exhaustive mathematical breakdown and algorithm plotting
└── README.md              # Project overview

