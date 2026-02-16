import os
import cv2
from bs4 import BeautifulSoup

# 1. Define our folder paths
annotations_dir = 'dataset/annotations'
images_dir = 'dataset/images'
output_dir = 'dataset/extracted_faces'

# The 3 specific classes used in the AndrewMVD dataset
classes = ['with_mask', 'without_mask', 'mask_weared_incorrect']

# 2. Create the new folders to hold our cropped images
for cls in classes:
    os.makedirs(os.path.join(output_dir, cls), exist_ok=True)

print("Starting data extraction... This might take a few seconds.")

face_count = 0

# 3. Loop through every XML file in the annotations folder
for xml_file in os.listdir(annotations_dir):
    if not xml_file.endswith('.xml'):
        continue
        
    xml_path = os.path.join(annotations_dir, xml_file)
    
    # Read the XML file
    with open(xml_path, 'r') as f:
        data = f.read()
    
    # Parse the XML using BeautifulSoup
    soup = BeautifulSoup(data, 'xml')
    
    # Find the corresponding image filename inside the XML
    img_filename = soup.find('filename').text
    img_path = os.path.join(images_dir, img_filename)
    
    # Read the full image using OpenCV
    img = cv2.imread(img_path)
    if img is None:
        print(f"Warning: Could not read image {img_path}")
        continue

    # 4. Find all face bounding boxes listed in the XML
    objects = soup.find_all('object')
    for obj in objects:
        label = obj.find('name').text
        
        # Skip if the label isn't one of our 3 classes
        if label not in classes:
            continue
            
        # Get the exact X, Y coordinates for the crop
        bndbox = obj.find('bndbox')
        xmin = int(bndbox.find('xmin').text)
        ymin = int(bndbox.find('ymin').text)
        xmax = int(bndbox.find('xmax').text)
        ymax = int(bndbox.find('ymax').text)
        
        # 5. Crop the image! (OpenCV uses [y_start:y_end, x_start:x_end])
        cropped_face = img[ymin:ymax, xmin:xmax]
        
        # 6. Save the new cropped face into the correct folder
        save_path = os.path.join(output_dir, label, f"face_{face_count}.png")
        cv2.imwrite(save_path, cropped_face)
        face_count += 1

print(f"Extraction complete! Saved {face_count} cropped faces to the '{output_dir}' directory.")