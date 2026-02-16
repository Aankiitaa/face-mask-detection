Face Mask Detection Web App -
A web application developed for the Smart Healthcare & Surveillance hackathon track. The system detects faces and checks mask compliance in real time using a custom-trained deep learning model.

Features -
Supports image upload and live webcam feed
Face detection using MTCNN
Mask classification using a fine-tuned MobileNetV2
Classes: With Mask, No Mask, Incorrect Mask
UI built with Tailwind CSS

Tech Stack -
ML/CV: TensorFlow, Keras, MobileNetV2, MTCNN, OpenCV
Backend: Python, Flask
Frontend: HTML, JavaScript, Tailwind CSS

Run Locally -
git clone https://github.com/YOUR-USERNAME/face-mask-detection.git
cd face-mask-detection
python -m venv venv
MacOS:source venv/bin/activate  Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py


Open http://127.0.0.1:5001 in your browser.

Notes
The trained model (mask_detector.h5) is included.
Trained on the AndrewMVD (Kaggle) dataset with class balancing.
