from pathlib import Path
import tensorflow as tf
import numpy as np
import cv2  # Advanced image processing tool

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "AIML" / "uterai_model.keras"

# Global model instance loading
model = tf.keras.models.load_model(MODEL_PATH)

CLASS_NAMES = [
    "adenomyosis_MRI",
    "endometrial_cancer_MRI",
    "fibroid_MRI",
    "normal_uterus_MRI"
]

def predict_image(image_path):
    # 1. Load image natively using OpenCV in grayscale to maximize texture extraction
    img_gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    
    if img_gray is None:
        raise ValueError(f"Could not load image at {image_path}")

    # 2. Apply Medical Grade CLAHE (Contrast Limited Adaptive Histogram Equalization)
    # This brightens local hidden edges and eliminates dark MRI shadow distortions
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced_gray = clahe.apply(img_gray)

    # 3. Re-convert back to standard 3-channel RGB layout expected by EfficientNet
    img_rgb = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2RGB)

    # 4. Perform high-fidelity bilinear resizing down to model dims
    img_resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)

    # 5. Convert to array and project into a 4D batch tensor array: (1, 224, 224, 3)
    img_array = np.expand_dims(img_resized, axis=0).astype(np.float32)

    # 6. Apply mandatory EfficientNet mathematical input mapping framework
    processed_tensor = tf.keras.applications.efficientnet.preprocess_input(img_array)

    # 7. Execute AI forward inference pass
    prediction = model.predict(processed_tensor)
    print("Raw Prediction Matrix Array Outputs:", prediction)

    # 8. Decode final classifications
    index = np.argmax(prediction)
    confidence = float(np.max(prediction) * 100)

    return CLASS_NAMES[index], confidence