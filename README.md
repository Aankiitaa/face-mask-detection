# 🎭 Face Mask Detection Web App

A real-time face mask detection system built with deep learning, designed for the Smart Healthcare & Surveillance hackathon track. This web application uses computer vision to detect faces and classify mask compliance with three categories: **With Mask**, **No Mask**, and **Incorrect Mask**.

The system supports both **image upload** and **live webcam feed** modes, making it versatile for various surveillance and healthcare monitoring scenarios.

---

## ✨ Features

- 🖼️ **Image Upload Mode** - Analyze static images for mask compliance
- 📹 **Live Camera Mode** - Real-time mask detection from webcam feed
- 🎯 **Multi-Class Detection** - Identifies three mask states:
  - ✅ With Mask (Green)
  - ❌ No Mask (Red)
  - ⚠️ Incorrect Mask (Yellow)
- 🧠 **Deep Learning Powered** - Fine-tuned MobileNetV2 model
- 👤 **Face Detection** - MTCNN for robust face detection
- 🎨 **Retro UI** - Arcade-style interface with Tailwind CSS

---

## 🛠️ Tech Stack

**Machine Learning & Computer Vision:**
- TensorFlow/Keras - Deep learning framework
- MobileNetV2 - Pre-trained CNN for classification
- MTCNN - Multi-task Cascaded Convolutional Networks for face detection
- OpenCV - Image processing and video handling
- NumPy - Numerical computing

**Backend:**
- Flask - Python web framework
- Python 3.x

**Frontend:**
- HTML5 & JavaScript
- Tailwind CSS - Styling framework
- Custom retro/arcade aesthetic

---

## 📦 Installation Steps

### Prerequisites
- Python 3.8 or higher
- Webcam (optional, for live camera mode)
- Git

### Step 1: Clone the Repository
```bash
git clone https://github.com/YOUR-USERNAME/AnksFaceMask.git
cd AnksFaceMask
```

### Step 2: Create Virtual Environment
**For Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**For macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the Application
```bash
python app.py
```

The application will start on `http://127.0.0.1:5001`

### Step 5: Access the Web App
Open your browser and navigate to:
```
http://127.0.0.1:5001
```

---

## 📁 File Tree Structure

```
AnksFaceMask/
│
├── .git/                       # Git version control directory
├── .gitignore                  # Git ignore rules (venv, dataset, cache files)
│
├── README.md                   # Project documentation (this file)
│
├── app.py                      # 🚀 Main Flask web application server
│                               #    - Loads trained model (mask_detector.h5)
│                               #    - Implements /predict endpoint for image uploads
│                               #    - Implements /video_feed endpoint for live camera
│                               #    - Uses MTCNN for face detection
│                               #    - Performs real-time classification
│
├── train_model.py              # 🧠 Model training script
│                               #    - Loads extracted face dataset
│                               #    - Fine-tunes MobileNetV2 on mask detection task
│                               #    - Applies class weighting for imbalanced data
│                               #    - Uses built-in preprocessing (Rescaling layer)
│                               #    - Saves trained model as mask_detector.h5
│
├── extract_faces.py            # ✂️ Data preprocessing script
│                               #    - Reads XML annotations from dataset
│                               #    - Crops face regions from images
│                               #    - Organizes faces into class folders
│                               #    - Creates dataset/extracted_faces/ directory
│
├── mask_detector.h5            # 💾 Trained deep learning model (11.5 MB)
│                               #    - Fine-tuned MobileNetV2 architecture
│                               #    - Input: 224x224 RGB images
│                               #    - Output: 3-class softmax predictions
│
├── requirements.txt            # 📋 Python dependencies
│                               #    - TensorFlow >= 2.20.0
│                               #    - OpenCV >= 4.9.0
│                               #    - Flask >= 3.0.0
│                               #    - MTCNN >= 0.1.1
│                               #    - NumPy, scikit-learn, matplotlib, etc.
│
├── static/                     # 🎨 Static assets directory
│   └── banner.png              #    - Header banner image for web interface
│
└── templates/                  # 🖥️ HTML templates directory
    └── index.html              #    - Main web interface template
                                #    - Retro arcade-style UI design
                                #    - Implements image upload and live camera modes
                                #    - JavaScript for real-time predictions
```

### Additional Files (Not in Repository)
These files are created during data preparation and training:

```
dataset/                        # 📂 Training dataset (gitignored)
│
├── annotations/                #    - XML files with bounding box annotations
├── images/                     #    - Original mask images from AndrewMVD dataset
│
└── extracted_faces/            #    - Pre-processed face crops (created by extract_faces.py)
    ├── with_mask/              #    - ~3200 images of people wearing masks correctly
    ├── without_mask/           #    - ~700 images of people without masks
    └── mask_weared_incorrect/  #    - ~120 images of incorrectly worn masks
```

---

## 🔄 Workflow

For a detailed explanation of the complete workflow, including diagrams and step-by-step process, see **[Workflow.md](Workflow.md)**.

---

## 📊 Dataset

- **Source:** AndrewMVD Face Mask Detection Dataset (Kaggle)
- **Total Images:** ~4,000 cropped face images
- **Classes:**
  - With Mask: ~3,200 images
  - Without Mask: ~700 images
  - Incorrect Mask: ~120 images
- **Class Balancing:** Applied weighted loss during training to handle imbalanced data

---

## 🎯 Model Architecture

- **Base Model:** MobileNetV2 (pre-trained on ImageNet)
- **Custom Head:**
  - GlobalAveragePooling2D
  - Dense(128, activation='relu')
  - Dropout(0.5)
  - Dense(3, activation='softmax')
- **Input Size:** 224x224x3
- **Training:** 5 epochs with class weighting
- **Preprocessing:** Built-in Rescaling layer (0-255 → -1 to 1)

---

## 🚀 Usage

### Image Upload Mode
1. Click on **"IMAGE UPLOAD"** button
2. Upload an image containing one or more faces
3. Click **"START SCAN"**
4. View detection results with bounding boxes and labels

### Live Camera Mode
1. Click on **"LIVE CAMERA"** button
2. Allow browser to access your webcam
3. Real-time mask detection will begin automatically
4. Click **"POWER OFF CAMERA"** to stop

---

## 🎨 UI Design

The interface features a retro arcade aesthetic with:
- **Press Start 2P** font for titles and buttons
- **VT323** monospace font for body text
- Vibrant green border and 3D button effects
- Chunky pixel-art style design
- Responsive layout for mobile and desktop

---

## 📝 Notes

- The trained model (`mask_detector.h5`) is included in the repository
- Model was trained on the AndrewMVD dataset with class balancing techniques
- Face detection confidence threshold is set to 0.80 (80%)
- The app runs on port 5001 by default (configurable in `app.py`)

---

## 🔮 Future Enhancements

- Multiple camera support
- Batch image processing
- Export detection reports
- Mobile app version
- Integration with surveillance systems
- Alert notifications for non-compliance

---

## 📄 License

This project is open-source and available for educational and research purposes.

---

## 👨‍💻 Developer

Built with ❤️ for the Smart Healthcare & Surveillance hackathon track

---

**Happy Detecting! 🎭**
