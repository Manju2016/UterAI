import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import cv2

# ==========================
# CONFIGURATION & PATHS
# ==========================
DATASET_PATH = r"C:\Users\Asus\Desktop\INTERSHIP\project\AIML\AIML\datasets"
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
NUM_CLASSES = 4

# ==========================
# FIX: BATCH-AWARE PREPROCESSING
# ==========================
def apply_medical_clahe_batch(images, labels):
    """
    Processes an entire batch of images together, applying CLAHE to each
    individual image inside the batch to preserve the 4D Tensor shape.
    """
    def _clahe_batch_processor(images_tensor):
        # Convert the batch tensor to a numpy array
        images_np = images_tensor.numpy()
        processed_batch = []
        
        # Loop through every individual image inside the current batch
        for img_np in images_np:
            # Ensure it's safely in uint8 format for OpenCV
            img_uint8 = img_np.astype(np.uint8)
            
            # Convert to grayscale to isolate pure structural variations
            img_gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
            
            # Apply localized adaptive contrast balancing
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            enhanced_gray = clahe.apply(img_gray)
            
            # Convert back to 3-channel RGB layout expected by EfficientNet
            img_rgb = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2RGB)
            processed_batch.append(img_rgb)
            
        return np.array(processed_batch, dtype=np.float32)

    # Wrap our batch processor into a TensorFlow operation node
    processed_images = tf.py_function(
        func=_clahe_batch_processor, 
        inp=[images], 
        Tout=tf.float32
    )
    
    # CRITICAL FIX: Explicitly set the 4D shape so Keras knows the batch size is preserved
    processed_images.set_shape((None, 224, 224, 3))
    return processed_images, labels

# ==========================
# LOAD DATASET PIPELINES
# ==========================
raw_train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

raw_val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = raw_train_ds.class_names
print("\n=========================")
print("Classes Found Natively:", class_names)
print("=========================\n")

# Apply the fixed batch mapper over the dataset streams
train_ds = raw_train_ds.map(apply_medical_clahe_batch, num_parallel_calls=tf.data.AUTOTUNE)
val_ds = raw_val_ds.map(apply_medical_clahe_batch, num_parallel_calls=tf.data.AUTOTUNE)

# Optimize memory consumption throughput vectors via prefetching
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

# ==========================
# CONTROLLED MEDICAL AUGMENTATION
# ==========================
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.05),  # Kept tight (~18 deg max) to avoid breaking scan structures
    layers.RandomTranslation(0.05, 0.05),
    layers.RandomZoom(0.05)
])

# ==========================
# ARCHITECTURE BUILD
# ==========================
base_model = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# PHASE 1 CONFIGURATION: Freeze the base model to warm up head layers safely
base_model.trainable = False

inputs = tf.keras.Input(shape=(224, 224, 3))
x = data_augmentation(inputs)
x = tf.keras.applications.efficientnet.preprocess_input(x)
x = base_model(x, training=False)  # Ensure batchnorm runs in inference mode
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.4)(x)

x = layers.Dense(256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.3)(x)

outputs = layers.Dense(len(class_names), activation="softmax")(x)
model = models.Model(inputs, outputs)

# ==========================
# TRAINING EXECUTION
# ==========================

# --- PHASE 1: HEAD WARM-UP ---
print("\n[INFO] Starting Phase 1: Training Classification Head layers exclusively...")
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train for 8 warm-up epochs to let new weights stabilize
model.fit(train_ds, validation_data=val_ds, epochs=8)


# --- PHASE 2: DEEP FINE-TUNING ---
print("\n[INFO] Phase 1 complete. Unfreezing deep feature convolutional blocks...")
base_model.trainable = True

# Freeze early layers, keep top 30 layers of EfficientNet unfrozen for domain adaptation
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Recompile using a very low learning rate to tune medical variations gently
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Callbacks configured to track real validation checkpoint values
callbacks = [
    EarlyStopping(
        monitor="val_accuracy",
        patience=8,
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        "uterai_model.keras",
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    )
]

print("\n[INFO] Starting Phase 2: Deep Model Tuning Optimization loop...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=35,
    callbacks=callbacks
)

# ==========================
# EVALUATE AND FINAL SAVE
# ==========================
loss, acc = model.evaluate(val_ds)
print("\n=========================")
print(f"Final Optimized Validation Accuracy: {acc*100:.2f}%")
print("=========================\n")

# Keep the absolutely best performing checkpoint active on disk
model.save("uterai_model.keras")
print("High-accuracy model saved successfully to disk storage cluster.")