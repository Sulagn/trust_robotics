# 🤖 TRUST-HRI  
###  Continuous Trust Estimation for Adaptive Robot Decision Making in Multi-Human Interaction

---

## 🚀 Overview

TRUST-HRI is a real-time human-robot interaction system where a robot observes multiple humans, evaluates their reliability over time, and decides whom to follow based on a dynamic trust model.

Unlike traditional systems that react instantly, this system **learns, adapts, and makes decisions under uncertainty**.

---

## 🧠 Key Idea

> Instead of reacting to the nearest human, the robot asks:  
> **“Who should I trust?”**

---

## 🧩 System Pipeline



---

## ⚙️ Features

- 👥 Multi-human detection and tracking  
- 🧠 Dynamic trust modeling  
- 😊 Emotion-aware decision-making  
- 📊 Multi-factor scoring (trust + distance + stability)  
- 🤖 Real-time robot action selection  
- 🔁 Adaptive behavior over time  

---

## 🧠 How It Works

### 1. Human Detection
- Detects multiple faces using OpenCV
- Assigns stable IDs (H1, H2, ...)

---

### 2. Emotion Recognition
- Extracts emotional signals (happy, neutral, angry)
- Converts to numerical scores

---

### 3. Trust Modeling

Each human gets a dynamic trust score:

- Increases with consistent behavior  
- Decreases with failures  
- Stabilized using temporal memory  

---

### 4. Multi-Factor Decision

The robot computes a score:

Then selects:

---

### 5. Robot Action

- 🤖 FOLLOW → moves toward trusted human  
- ⏳ WAIT → uncertain state  
- 🚫 IGNORE → low trust  

---

## 🎥 Demo (Add your video here)

---

## 📦 Installation

```bash
pip install opencv-python fer tensorflow
python real_time_tracking_demo.py
