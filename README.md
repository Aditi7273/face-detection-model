# Real-Time Face Recognition and Suspect Detection System

![Project Banner](b.png)

This project is a comprehensive security solution that performs real-time face detection and recognition from a video stream. It identifies known individuals and triggers an immediate alert when a person on a pre-defined "suspect" list is detected. The system utilizes a powerful hybrid approach, combining the speed of Histogram of Oriented Gradients (HOG) for detection and the accuracy of a Convolutional Neural Network (CNN) for recognition.

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [How It Works](#-how-it-works)
- [Technology Stack](#-technology-stack)
- [Installation Guide](#-installation-guide)
- [How to Use](#-how-to-use)
- [Project Structure](#-project-structure)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🔎 Overview

In modern surveillance, the ability to automatically identify individuals is crucial. This system addresses that need by processing live video to not only recognize faces but also to actively flag potential threats. By maintaining a database of known individuals and a separate watchlist of suspects, it provides an automated layer of security monitoring suitable for various environments.

The core logic is built on a two-stage pipeline:
1. **Face Detection:** A lightweight and fast HOG-based detector scans video frames to locate all faces.  
2. **Face Recognition:** A deep learning CNN model generates a unique 128-dimensional "embedding" (a vector of facial features) for each detected face. This embedding is then compared against a pre-computed database of known faces to find a match.

---

## ✨ Key Features

- **Real-Time Performance:** Processes video streams from webcams or video files with minimal latency.  
- **High-Accuracy Recognition:** Leverages a deep CNN for robust facial feature extraction, making it resilient to minor changes in lighting and pose.  
- **Suspect Alert System:** Provides immediate visual warnings on-screen when a person from the suspect list is identified.  
- **Scalable Database:** Easily add new individuals to the recognition database by simply providing their images.  
- **Efficient Hybrid Model:** Combines the speed of traditional computer vision (HOG) with the power of deep learning (CNN) for an optimal balance of performance and accuracy.

---

## ⚙️ How It Works

The system follows a logical pipeline for each frame of the video stream:

1. **Video Capture:** Captures a frame from the live video source.  
2. **Face Localization (HOG):** The HOG + Linear SVM detector finds the coordinates (bounding boxes) of all faces in the frame.  
3. **Facial Embedding (CNN):** For each detected face, a pre-trained CNN model is used to compute a 128-D numerical vector that represents the unique characteristics of that face.  
4. **Database Matching:** This embedding is compared to the embeddings of known individuals stored in a database (e.g., a `.pickle` file). The system uses a distance metric (like Euclidean distance) to find the closest match.  
5. **Identity & Alert Check:**  
   - If a match is found, the individual's name is retrieved.  
   - The system then checks if this name is on the suspect watchlist.  
   - If it is, a prominent **"ALERT!"** warning is displayed alongside the bounding box. Otherwise, just the name is shown.  
   - If no match is found, the face is labeled as **"Unknown"**.  
6. **Display Output:** The processed frame, with all annotations, is displayed to the user.

---

## 💻 Technology Stack

- **Language:** Python  
- **Computer Vision:**  
  - **OpenCV:** For video stream handling, image processing, and drawing on frames.  
  - **Dlib:** For the fast and efficient HOG-based face detector.  
- **Deep Learning & Machine Learning:**  
  - **face_recognition library:** A wrapper around Dlib's models for generating facial embeddings and performing comparisons.  
  - **NumPy:** For efficient numerical operations on image data and embeddings.  
- **Utilities:**  
  - **imutils:** For convenience functions related to image processing.

---

## 🔧 Installation Guide

Follow these steps to set up the project on your local machine.

### 1. Clone the repository:
```bash
git clone https://github.com/your-username/face-recognition-alert-system.git
cd face-recognition-alert-system
```

### 2. Create a Python Virtual Environment (Recommended):
```bash
# For macOS/Linux
python3 -m venv venv
source venv/bin/activate

# For Windows
python -m venv venv
venv\Scripts\activate
```

### 3. Install the required libraries:
A `requirements.txt` file should be included in the repository.
```bash
pip install -r requirements.txt
```

> **Note:** Installing `dlib` can sometimes be tricky. If you encounter errors, you may need to install **CMake** and a **C++ compiler** first.  
> Please refer to the official Dlib documentation for platform-specific instructions.

---

## 🚀 How to Use

### 1. Populate the Dataset:
Create a folder named `dataset`. Inside it, create a sub-folder for each person you want to recognize. Place several clear pictures of that person in their corresponding folder.

Example directory:
```
dataset/
├── anjali_sharma/
│   ├── 001.jpg
│   ├── 002.png
│   └── ...
└── rajesh_kumar/
    ├── pic1.jpg
    ├── pic2.jpg
    └── ...
```

### 2. Encode the Faces:
Run the encoding script to analyze the images in the dataset and create the facial embeddings database.
```bash
python encode_faces.py --dataset dataset --encodings encodings.pickle
```

### 3. Update the Suspect List:
Open the configuration file (e.g., `config.json`) and add the names of the individuals (matching the folder names from the dataset) that should trigger an alert.
```json
{
  "suspects": ["rajesh_kumar"]
}
```

### 4. Run the Main Application:
Start the real-time recognition system. You can specify a video file or use a webcam (default).
```bash
# To use the default webcam
python main.py --encodings encodings.pickle

# To use a pre-recorded video file
python main.py --encodings encodings.pickle --video path/to/your/video.mp4
```

---

## 📂 Project Structure

```
face-recognition-alert-system/
├── dataset/                  # Folder to store images of known individuals
│   ├── person_1/
│   └── person_2/
├── a.png                     # Banner image for README
├── config.json               # Configuration file for suspect list
├── encode_faces.py           # Script to create facial embeddings from the dataset
├── main.py                   # Main script to run the real-time detection
├── requirements.txt          # List of Python dependencies
└── README.md                 # Project documentation
```

---

## 🤝 Contributing

Contributions are what make the open-source community such an amazing place to learn, inspire, and create.  
Any contributions you make are **greatly appreciated**.

1. Fork the Project  
2. Create your Feature Branch  
   ```bash
   git checkout -b feature/AmazingFeature
   ```
3. Commit your Changes  
   ```bash
   git commit -m 'Add some AmazingFeature'
   ```
4. Push to the Branch  
   ```bash
   git push origin feature/AmazingFeature
   ```
5. Open a Pull Request

---

## 📜 License

Distributed under the **MIT License**.  
See the [LICENSE](LICENSE) file for more information.
