import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input, Rescaling
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing import image_dataset_from_directory

data_dir = 'dataset/extracted_faces'
batch_size = 32
img_size = (224, 224)

# 1. Load data
train_dataset = image_dataset_from_directory(
    data_dir, validation_split=0.2, subset="training", seed=123,
    image_size=img_size, batch_size=batch_size, label_mode='categorical'
)
val_dataset = image_dataset_from_directory(
    data_dir, validation_split=0.2, subset="validation", seed=123,
    image_size=img_size, batch_size=batch_size, label_mode='categorical'
)

# FIX 1: Class Weights
# We force the AI to penalize mistakes heavily on the smaller categories.
# Folder 0 (Incorrect) has ~120 images. Folder 1 (With Mask) has ~3200. Folder 2 (No Mask) has ~700.
class_weights = {
    0: 11.0,  # Make it pay 11x attention to incorrect masks
    1: 0.4,   # Lower the importance of the huge 'with mask' pile
    2: 1.9    # Make it pay almost 2x attention to 'without mask'
}

# 2. Build model
inputs = Input(shape=(224, 224, 3))

# FIX 2: Built-in Preprocessing
# This scales the 0-255 pixels directly down to the -1 to 1 range MobileNetV2 needs
x = Rescaling(1./127.5, offset=-1)(inputs)

# Notice we use 'input_tensor=x' now so the preprocessing is permanently attached to the model
base_model = MobileNetV2(weights='imagenet', include_top=False, input_tensor=x)
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(3, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

print("Starting balanced training...")
# Pass the class weights into the training function
model.fit(
    train_dataset, 
    validation_data=val_dataset, 
    epochs=5, 
    class_weight=class_weights
)

model.save('mask_detector.h5')
print("Balanced training complete! Smarter model saved successfully.")