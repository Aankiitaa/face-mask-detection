# 🔄 Face Mask Detection - Complete Workflow

This document provides a comprehensive overview of the face mask detection system's workflow, from data preparation to production deployment.

---

## 📊 Complete Workflow Diagram

```mermaid
graph TB
    Start([Start: Raw Dataset]) --> Extract
    
    subgraph "Phase 1: Data Preparation"
        Extract[extract_faces.py<br/>Extract Face Regions]
        Extract --> ParseXML[Parse XML Annotations]
        ParseXML --> CropFaces[Crop Face Bounding Boxes]
        CropFaces --> Organize[Organize into Class Folders]
        Organize --> Dataset[(Extracted Faces Dataset<br/>~4000 images)]
    end
    
    Dataset --> Train
    
    subgraph "Phase 2: Model Training"
        Train[train_model.py<br/>Train Classification Model]
        Train --> LoadData[Load Image Dataset<br/>80/20 Train-Val Split]
        LoadData --> BaseModel[MobileNetV2<br/>Pre-trained on ImageNet]
        BaseModel --> CustomHead[Add Custom Classification Head<br/>Dense + Dropout + Softmax]
        CustomHead --> ClassWeight[Apply Class Weights<br/>Balance Dataset]
        ClassWeight --> TrainLoop[Training Loop<br/>5 epochs]
        TrainLoop --> SaveModel[Save Model<br/>mask_detector.h5]
    end
    
    SaveModel --> Deploy
    
    subgraph "Phase 3: Web Application"
        Deploy[app.py<br/>Flask Web Server]
        Deploy --> LoadModel[Load Trained Model<br/>+ MTCNN Detector]
        LoadModel --> Routes{Route Handler}
        
        Routes -->|GET /| HomePage[Render index.html<br/>Web Interface]
        
        Routes -->|POST /predict| ImageMode[Image Upload Mode]
        ImageMode --> DetectFaces1[MTCNN Face Detection]
        DetectFaces1 --> Classify1[Model Prediction]
        Classify1 --> DrawBoxes1[Draw Bounding Boxes<br/>+ Labels]
        DrawBoxes1 --> ReturnImage[Return Annotated Image]
        
        Routes -->|GET /video_feed| CameraMode[Live Camera Mode]
        CameraMode --> StreamLoop[Video Stream Loop]
        StreamLoop --> ReadFrame[Read Camera Frame]
        ReadFrame --> DetectFaces2[MTCNN Face Detection]
        DetectFaces2 --> Classify2[Model Prediction]
        Classify2 --> DrawBoxes2[Draw Bounding Boxes<br/>+ Labels]
        DrawBoxes2 --> YieldFrame[Yield MJPEG Frame]
        YieldFrame --> StreamLoop
    end
    
    HomePage --> UserInteraction{User Action}
    UserInteraction -->|Upload Image| ImageMode
    UserInteraction -->|Start Camera| CameraMode
    
    ReturnImage --> Display1[Display Results<br/>with Confidence %]
    YieldFrame --> Display2[Real-time Video Feed<br/>with Overlays]
    
    Display1 --> End([End])
    Display2 --> End

    style Start fill:#4cba35,stroke:#2d7020,color:#fff
    style End fill:#4cba35,stroke:#2d7020,color:#fff
    style Dataset fill:#3498db,stroke:#2c3e50,color:#fff
    style SaveModel fill:#e74c3c,stroke:#c0392b,color:#fff
    style Display1 fill:#f39c12,stroke:#d68910,color:#fff
    style Display2 fill:#f39c12,stroke:#d68910,color:#fff
```

---

## 🎯 Workflow Phases Explained

### **Phase 1: Data Preparation** 📂

**Script:** `extract_faces.py`

**Purpose:** Transform raw annotated images into a clean, organized dataset of cropped face images.

#### Step-by-Step Process:

1. **Read XML Annotations**
   - Located in `dataset/annotations/`
   - Contains bounding box coordinates for each face
   - Includes class labels: `with_mask`, `without_mask`, `mask_weared_incorrect`

2. **Load Corresponding Images**
   - Images stored in `dataset/images/`
   - Filename matching based on XML metadata

3. **Crop Face Regions**
   - Extract bounding box coordinates (xmin, ymin, xmax, ymax)
   - Crop face using OpenCV: `img[ymin:ymax, xmin:xmax]`

4. **Organize by Class**
   - Save cropped faces to class-specific folders:
     ```
     dataset/extracted_faces/
     ├── with_mask/           (~3200 images)
     ├── without_mask/        (~700 images)
     └── mask_weared_incorrect/ (~120 images)
     ```

**Output:** Clean dataset ready for training with proper directory structure.

---

### **Phase 2: Model Training** 🧠

**Script:** `train_model.py`

**Purpose:** Train a deep learning model to classify mask compliance.

#### Step-by-Step Process:

1. **Load Dataset**
   - Use `image_dataset_from_directory()` for efficient batch loading
   - Apply 80/20 train-validation split
   - Batch size: 32
   - Image size: 224×224 RGB

2. **Build Model Architecture**
   ```
   Input (224×224×3)
   ↓
   Rescaling Layer (0-255 → -1 to 1)
   ↓
   MobileNetV2 Base (frozen, ImageNet weights)
   ↓
   GlobalAveragePooling2D
   ↓
   Dense(128, relu)
   ↓
   Dropout(0.5)
   ↓
   Dense(3, softmax) → [Incorrect, With Mask, No Mask]
   ```

3. **Apply Class Weighting**
   - Handle imbalanced dataset
   - Weights: `{0: 11.0, 1: 0.4, 2: 1.9}`
   - Forces model to pay more attention to underrepresented classes

4. **Train Model**
   - Optimizer: Adam
   - Loss: Categorical Crossentropy
   - Epochs: 5
   - Monitoring: accuracy metric

5. **Save Trained Model**
   - Saved as `mask_detector.h5` (11.5 MB)
   - Includes preprocessing layer for deployment consistency

**Output:** Production-ready trained model file.

---

### **Phase 3: Web Application** 🚀

**Script:** `app.py`

**Purpose:** Deploy the model as a web service with real-time detection capabilities.

#### Initialization:

```python
model = load_model('mask_detector.h5')     # Load trained model
detector = MTCNN()                          # Initialize face detector
```

#### Mode 1: Image Upload (`/predict` endpoint)

**Request Flow:**
```
User uploads image
↓
Flask receives POST request with file
↓
Decode image from bytes → NumPy array
↓
Convert BGR → RGB (OpenCV → MTCNN)
↓
MTCNN detects all faces (confidence > 0.80)
↓
For each detected face:
  1. Extract bounding box coordinates
  2. Crop face region
  3. Resize to 224×224
  4. Normalize and expand dimensions
  5. Run model.predict()
  6. Get class with highest probability
  7. Draw colored bounding box and label
↓
Encode annotated image as Base64
↓
Return JSON response with image data
↓
JavaScript displays result on webpage
```

**Color Coding:**
- 🟢 **Green**: With Mask
- 🔴 **Red**: No Mask  
- 🟡 **Yellow**: Incorrect Mask

#### Mode 2: Live Camera (`/video_feed` endpoint)

**Streaming Flow:**
```
User clicks "LIVE CAMERA"
↓
Browser requests /video_feed endpoint
↓
Server opens webcam (cv2.VideoCapture(0))
↓
Infinite loop (generate_frames):
  1. Read frame from camera
  2. Convert BGR → RGB
  3. MTCNN face detection (confidence > 0.80)
  4. For each face:
     - Crop, resize, predict
     - Draw bounding box + label
  5. Encode frame as JPEG
  6. Yield as MJPEG stream chunk
↓
Browser displays continuous video feed
↓
Loop continues until user stops camera
```

**MJPEG Streaming:** Each frame is sent as a multipart HTTP response, enabling real-time video in the browser without WebSockets.

---

## 🔀 Data Flow Diagram

```mermaid
flowchart LR
    subgraph Input
        Raw[Raw Dataset<br/>Images + XML]
    end
    
    subgraph Preprocessing
        Extract[extract_faces.py]
        Raw --> Extract
        Extract --> Faces[(Cropped Faces<br/>by Class)]
    end
    
    subgraph Training
        Train[train_model.py]
        Faces --> Train
        Train --> Model[mask_detector.h5]
    end
    
    subgraph Deployment
        Flask[app.py<br/>Flask Server]
        Model --> Flask
        
        User1[User Image Upload] --> Flask
        User2[User Webcam] --> Flask
        
        Flask --> MTCNN[MTCNN<br/>Face Detector]
        MTCNN --> Classifier[Model<br/>Classifier]
        Classifier --> Result[Annotated Image<br/>with Labels]
        Result --> Display[Web Browser<br/>Display]
    end

    style Raw fill:#3498db,stroke:#2c3e50,color:#fff
    style Faces fill:#9b59b6,stroke:#8e44ad,color:#fff
    style Model fill:#e74c3c,stroke:#c0392b,color:#fff
    style Display fill:#f39c12,stroke:#d68910,color:#fff
```

---

## 🧩 Component Interactions

### **1. Face Detection (MTCNN)**

- **Multi-task Cascaded Convolutional Networks**
- Pre-trained face detector
- Returns: Bounding box coordinates + confidence score
- Confidence threshold: **0.80** (filters low-quality detections)

### **2. Classification Model (MobileNetV2)**

- **Transfer Learning Approach**
- Base: MobileNetV2 (ImageNet pre-trained) - **frozen**
- Custom head: Fine-tuned on mask dataset
- Input: 224×224×3 RGB image
- Output: 3-class probability distribution

### **3. Flask Web Framework**

- **Route Handlers:**
  - `GET /` → Render web interface
  - `POST /predict` → Process uploaded image
  - `GET /video_feed` → Stream live camera feed

- **Response Types:**
  - JSON (for image upload predictions)
  - MJPEG stream (for live video)

### **4. Frontend (index.html)**

- **Retro Arcade UI Design**
- JavaScript for asynchronous predictions
- Two modes: Image upload vs. Live camera
- Real-time result display with confidence scores

---

## 📈 Technical Pipeline Summary

| Stage | Input | Process | Output |
|-------|-------|---------|--------|
| **Data Extraction** | Raw images + XML | Parse annotations, crop faces | Organized face dataset |
| **Training** | Cropped faces | Transfer learning, class weighting | Trained model (.h5) |
| **Inference** | New image/frame | Face detection → Classification | Annotated image with labels |
| **Deployment** | User request | Flask routing, model prediction | Web response (JSON/MJPEG) |

---

## 🔧 Key Technical Details

### Face Detection Parameters
- **Confidence Threshold:** 0.80 (80%)
- **Bounding Box:** `(x, y, width, height)`
- **Color Coding:**
  - Class 0 (Incorrect): Yellow `(0, 255, 255)` BGR
  - Class 1 (With Mask): Green `(0, 255, 0)` BGR
  - Class 2 (No Mask): Red `(0, 0, 255)` BGR

### Model Parameters
- **Input Shape:** `(224, 224, 3)`
- **Preprocessing:** Rescaling `1./127.5, offset=-1` (→ [-1, 1] range)
- **Batch Size:** 32 (training)
- **Epochs:** 5
- **Optimizer:** Adam
- **Loss Function:** Categorical Crossentropy

### Flask Configuration
- **Debug Mode:** `True` (development)
- **Port:** `5001`
- **Host:** `127.0.0.1` (localhost)

---

## 🎬 User Journey Flow

```mermaid
stateDiagram-v2
    [*] --> HomePage: Open http://127.0.0.1:5001
    
    HomePage --> ImageMode: Click "IMAGE UPLOAD"
    HomePage --> CameraMode: Click "LIVE CAMERA"
    
    ImageMode --> UploadImage: Click upload area
    UploadImage --> Preview: File selected
    Preview --> ProcessImage: Click "START SCAN"
    ProcessImage --> ViewResult: Processing complete
    ViewResult --> ImageMode: Upload another
    ViewResult --> [*]: Close
    
    CameraMode --> Streaming: Camera initializes
    Streaming --> Streaming: Real-time detection
    Streaming --> HomePage: Click "POWER OFF CAMERA"
    HomePage --> [*]: Close
```

---

## ⚙️ Execution Sequence

### For New Developers:

**1️⃣ First Time Setup (Data Preparation):**
```bash
# If you have the raw AndrewMVD dataset:
python extract_faces.py
# Output: dataset/extracted_faces/ with organized class folders
```

**2️⃣ Model Training (Optional):**
```bash
# Only needed if retraining or modifying the model
python train_model.py
# Output: mask_detector.h5
```

**3️⃣ Run Web Application:**
```bash
# The trained model is already included
python app.py
# Server starts on http://127.0.0.1:5001
```

---

## 🔄 Complete System Architecture

```mermaid
graph TB
    subgraph "Offline Phase"
        Dataset[AndrewMVD Dataset] --> ExtractScript[extract_faces.py]
        ExtractScript --> ProcessedData[(Extracted Faces)]
        ProcessedData --> TrainScript[train_model.py]
        TrainScript --> TrainedModel[mask_detector.h5]
    end
    
    subgraph "Online Phase - Flask Server"
        TrainedModel --> FlaskApp[app.py]
        FlaskApp --> ModelLoader[Load Model + MTCNN]
        
        ModelLoader --> RouteHome[GET /<br/>Home Page]
        ModelLoader --> RoutePredict[POST /predict<br/>Image Upload]
        ModelLoader --> RouteVideo[GET /video_feed<br/>Live Stream]
    end
    
    subgraph "Client Side - Browser"
        RouteHome --> UI[index.html<br/>Retro UI]
        UI --> UserImageUpload[Image Upload Action]
        UI --> UserCameraStart[Camera Start Action]
        
        UserImageUpload --> RoutePredict
        RoutePredict --> DetectionImage[Detection Pipeline<br/>Static Image]
        DetectionImage --> ResultJSON[JSON Response<br/>Base64 Image]
        ResultJSON --> DisplayImage[Display Annotated Image]
        
        UserCameraStart --> RouteVideo
        RouteVideo --> DetectionVideo[Detection Pipeline<br/>Video Stream]
        DetectionVideo --> ResultMJPEG[MJPEG Stream<br/>Frame by Frame]
        ResultMJPEG --> DisplayVideo[Real-time Video Feed]
    end

    style Dataset fill:#3498db,stroke:#2c3e50,color:#fff
    style TrainedModel fill:#e74c3c,stroke:#c0392b,color:#fff
    style UI fill:#9b59b6,stroke:#8e44ad,color:#fff
    style DisplayImage fill:#f39c12,stroke:#d68910,color:#fff
    style DisplayVideo fill:#f39c12,stroke:#d68910,color:#fff
```

---

## 🧪 Testing the System

### Manual Testing Steps:

**Image Upload Mode:**
1. Navigate to `http://127.0.0.1:5001`
2. Click "IMAGE UPLOAD"
3. Upload a test image with faces
4. Click "START SCAN"
5. Verify bounding boxes and labels appear correctly
6. Check confidence percentages

**Live Camera Mode:**
1. Click "LIVE CAMERA"
2. Allow browser camera access
3. Verify real-time detection on video feed
4. Test with/without mask
5. Verify color coding (green/red/yellow)

---

## 📝 Summary

This face mask detection system follows a classic **machine learning pipeline**:

1. **Data Preparation** → Clean and organize training data
2. **Model Training** → Transfer learning with MobileNetV2
3. **Deployment** → Flask web application with dual modes
4. **Inference** → Real-time predictions with visual feedback

The workflow is designed for **ease of use**, **real-time performance**, and **practical deployment** in healthcare and surveillance scenarios.

---

**Built for Smart Healthcare & Surveillance 🏥📹**
