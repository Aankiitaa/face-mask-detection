import os
import cv2
import numpy as np
import base64
from flask import Flask, request, jsonify, render_template, Response
from tensorflow.keras.models import load_model
from mtcnn import MTCNN

app = Flask(__name__)

model = load_model('mask_detector.h5')
detector = MTCNN()

class_labels = {
    0: ("Incorrect Mask", (0, 255, 255)),
    1: ("With Mask", (0, 255, 0)),
    2: ("No Mask", (0, 0, 255))
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
        
    file = request.files['file']
    img_bytes = file.read()
    np_arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    
    if img is None:
        return jsonify({'error': 'Invalid image file'})

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    faces = detector.detect_faces(img_rgb)
    
    for face in faces:
        if face['confidence'] < 0.80:
            continue
            
        x, y, w, h = face['box']
        x, y = abs(x), abs(y)
        face_img = img[y:y+h, x:x+w]
        
        if face_img.size == 0:
            continue
            
        face_img = cv2.resize(face_img, (224, 224))
        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        face_img = np.expand_dims(face_img, axis=0)
        face_img = face_img.astype('float32') 
        
        preds = model.predict(face_img)[0]
        class_idx = np.argmax(preds)
        label_text, color = class_labels[class_idx]
        
        confidence = round(preds[class_idx] * 100)
        display_text = f"{label_text} ({confidence}%)"
        
        cv2.rectangle(img, (x, y), (x+w, y+h), color, 3)
        y_text = y - 10 if y - 10 > 10 else y + 20
        cv2.putText(img, display_text, (x, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    _, buffer = cv2.imencode('.jpg', img)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    return jsonify({'image': img_base64})

def generate_frames():
    camera = cv2.VideoCapture(0)
    
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            faces = detector.detect_faces(img_rgb)
            
            for face in faces:
                if face['confidence'] < 0.80:
                    continue
                    
                x, y, w, h = face['box']
                x, y = abs(x), abs(y)
                face_img = frame[y:y+h, x:x+w]
                
                if face_img.size == 0:
                    continue
                    
                face_img = cv2.resize(face_img, (224, 224))
                face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                face_img = np.expand_dims(face_img, axis=0)
                face_img = face_img.astype('float32') 
                
                preds = model.predict(face_img)[0]
                class_idx = np.argmax(preds)
                label_text, color = class_labels[class_idx]
                
                confidence = round(preds[class_idx] * 100)
                display_text = f"{label_text} ({confidence}%)"
                
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
                y_text = y - 10 if y - 10 > 10 else y + 20
                cv2.putText(frame, display_text, (x, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True, port=5001)