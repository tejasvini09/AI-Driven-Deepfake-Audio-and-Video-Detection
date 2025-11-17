# **DeepFake Detection Using Temporal & Spatial Signatures (Audio + Video)**

This repository presents an AI-driven deepfake detection system capable of analyzing **video frames, facial dynamics, audio spectrograms, and temporal signatures** to classify media as **REAL** or **FAKE**.
The project integrates **CNNs, RNNs (GRU), and Transformer-based architectures** to capture detailed spatial cues and long-range temporal inconsistencies.

---

## **Table of Contents**

* Overview
* What Are DeepFakes?
* Impact of DeepFake Media
* Project Objectives
* System Architecture

  * Video Processing Workflow
  * Audio Processing Workflow
  * Multimodal Fusion
* Models Used

  * CNN-Based Models
  * CNN + RNN Hybrid Models
  * Transformer-Based Components
* Dataset & Preprocessing
* Deployment & Usage
* Technologies Used
* Results & Limitations
* Conclusion
* Team

---

## **Overview**

Deepfake technology uses advanced GANs, diffusion models, and neural voice generators to create highly realistic synthetic videos and audio. While useful for entertainment and accessibility, they pose severe risks to **security, journalism, politics, and personal privacy**.

This project builds a **robust multimodal detection system** that combines:

* **Spatial features** (textures, lighting, artifacts, micro-expressions)
* **Temporal features** (lip-sync coherence, blinking patterns, motion flow)
* **Audio signatures** (spectral anomalies, unnatural prosody, phase deviations)

The result is a scalable approach suitable for real-time detection.

---

## **What Are DeepFakes?**

DeepFakes are media generated or altered using AI to replace or synthesize faces, voices, or actions.
They are typically produced using:

* **GANs (Generative Adversarial Networks)**
* **Diffusion Models**
* **Autoencoders / VAEs**
* **Neural Voice Cloning (e.g., VALL-E, WaveNet)**

---

## **Impact of DeepFake Media**

* Misinformation & political manipulation
* Fraud using synthetic audio (CEO voice scams)
* Identity theft & reputational damage
* Non-consensual explicit content (>95% of online deepfakes)
* Psychological and social harm
* Threats to journalism, law enforcement, and digital integrity

---

# **Project Objectives**

We aim to build a system that:

* Processes video and audio inputs to classify them as **REAL or FAKE**
* Detects spatial & temporal inconsistencies in facial behavior
* Identifies audio anomalies through spectrogram and prosody analysis
* Supports real-time monitoring and deployment in social media or verification tools

---

# **System Architecture**

## **1. Video Analysis Pipeline**

### **Preprocessing Steps**

1. Load dataset
2. Extract videos
3. Extract all frames
4. Detect & crop face region
5. Extract facial landmarks
6. Perform temporal analysis across frames
7. Classify as REAL or FAKE

### **Video Spatial & Temporal Features**

* Texture irregularities
* Lighting & reflection inconsistencies
* Abnormal blinking patterns
* Micro-expression inconsistencies
* Optical flow anomalies
* Lip-sync mismatch

---

## **2. Audio Analysis Pipeline**

### **Audio Features Extracted**

* Mel-spectrogram patterns
* Speech rhythm, pitch, intonation
* Phoneme timing inconsistencies
* Phase distortions via STFT
* Missing natural breathing/noise patterns

---

## **3. Multimodal Fusion**

Both video and audio predictions are combined using:

* **Late fusion (averaged or weighted logits)**
* **Cross-modal Transformers for joint embeddings**

This significantly improves robustness over single-modality models.

---

# **Models Used**

## **CNN-Based Models**

### **MesoNet**

* Lightweight model for deepfake image detection
* Lower performance on video sequences

### **ResNet50V2**

* Trained on deepfake face crops using ImageNet weights

### **EfficientNetB0**

* Strong spatial feature extractor for facial textures

---

## **CNN + RNN Hybrid Models**

### **InceptionV3 + GRU**

* CNN extracts spatial features
* GRU captures temporal dynamics
* Test accuracy: **~82%**

#### Limitation:

* Multiple faces in frame reduce accuracy.

### **EfficientNetB2 + GRU**

* Strong balance of performance and efficiency
* Test accuracy: **~85%**

#### Limitation:

* Poor performance in low-light or dark frames.

---

## **Transformer-Based Components**

*(From research paper)*

* **Vision Transformers (ViT)** for long-range spatial dependencies
* **Cross-modal Transformers** for audio–video alignment
* **Adversarial training** to increase robustness

---

# **Dataset & Preprocessing**

This system was evaluated using:

* **FaceForensics++**
* **Celeb-DF**
* **DFDC (Deepfake Detection Challenge)**
* **ASVspoof (audio deepfake detection)**
* **FakeAVCeleb (multimodal)**

Preprocessing includes:

* Face detection & cropping
* Frame normalization
* Landmark extraction
* Audio segmentation & spectrogram generation

---

# **Deployment & Usage**

### **Installation**

```bash
pip install -r requirements.txt
```

### **Run Detection**

```bash
python main.py
```

*GPU recommended for faster inference.*

---

# **Technologies Used**

* Python
* TensorFlow / PyTorch
* OpenCV
* NumPy, Pandas
* Scikit-learn
* Matplotlib, Seaborn
* Vision Transformers
* GRU, LSTM
* STFT / Mel Spectrograms

---

# **Results & Limitations**

### **Results**

* **~85% accuracy** using CNN + GRU
* Improved robustness with cross-modal fusion
* High precision for detecting FAKE videos
* Real-time inference possible on GPU

### **Current Limitations**

* Harder to detect:

  * Low-resolution videos
  * Multi-face scenes
  * Strong compression artifacts
  * Non-English speech patterns
* Heavy models may struggle on mobile devices
* Highly sophisticated diffusion-based deepfakes still challenging

---

# **Conclusion**

This project presents a **multimodal deepfake detection system** combining CNNs, GRUs, and transformer-based components to analyze both **spatial and temporal signatures** in audio and video.
By integrating advanced feature extraction, cross-modal fusion, and adversarial robustness techniques, the system achieves strong accuracy and generalization across multiple datasets.

The framework contributes toward practical tools that can safeguard digital content authenticity in an era of rapidly evolving synthetic media.

---

