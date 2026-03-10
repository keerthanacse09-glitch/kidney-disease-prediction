"""
Train CNN model for kidney CT image classification.
Classes: Normal, Cyst, Tumor, Stone

HOW TO USE:
-----------
1. Download the CT Kidney Dataset from Kaggle:
   https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone

2. Place the dataset folder next to this script so the structure looks like:
   kidney_disease_prediction/
   ├── train_cnn.py               ← this file
   ├── kidney_disease.csv
   ├── models/
   └── CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone/
       ├── Cyst/
       ├── Normal/
       ├── Stone/
       └── Tumor/

   OR if you have a CSV file (kidneyData.csv) with image paths, set:
       USE_CSV = True  (see config below)

3. Run:
   python train_cnn.py
"""

import os
import json
import numpy as np

# ─────────────────────────────────────────────
# CONFIG — edit these paths if needed
# ─────────────────────────────────────────────
USE_CSV         = False   # Set True if you have kidneyData.csv with image paths
CSV_PATH        = 'dataset/kidneyData.csv'
IMAGE_BASE_DIR  = 'CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone'
IMG_SIZE        = (128, 128)
BATCH_SIZE      = 32
EPOCHS          = 20
MODEL_SAVE_PATH = 'models/cnn_kidney_model.h5'
CLASS_LABELS    = {0: 'Cyst', 1: 'Normal', 2: 'Stone', 3: 'Tumor'}
# ─────────────────────────────────────────────

os.makedirs('models', exist_ok=True)

with open('models/class_labels.json', 'w') as f:
    json.dump(CLASS_LABELS, f)
print("Class labels saved to models/class_labels.json")

try:
    import tensorflow as tf
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
    from tensorflow.keras import Model
    print(f"TensorFlow {tf.__version__} found")
except ImportError:
    print("TensorFlow not installed. Run: pip install tensorflow")
    exit(1)

# ─── Check dataset ───────────────────────────
def check_dataset_folder(base_dir):
    expected = ['Cyst', 'Normal', 'Stone', 'Tumor']
    found = []
    if not os.path.isdir(base_dir):
        return False, []
    for cls in expected:
        p = os.path.join(base_dir, cls)
        if os.path.isdir(p):
            found.append((cls, len(os.listdir(p))))
    return len(found) == 4, found

dataset_ok, class_counts = check_dataset_folder(IMAGE_BASE_DIR)

if not dataset_ok and not USE_CSV:
    print(f"""
ERROR: Dataset folder not found or incomplete!

Expected structure:
  {IMAGE_BASE_DIR}/
      Cyst/    Normal/    Stone/    Tumor/

Steps:
  1. Download from Kaggle:
     https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone
  2. Place unzipped folder at:
     {os.path.abspath(IMAGE_BASE_DIR)}
  3. Run script again.

  OR set USE_CSV=True if you have kidneyData.csv with paths.
""")
    exit(1)

print("Dataset found:")
for cls, count in class_counts:
    print(f"  {cls}: {count} images")

# ─── Data Generators ─────────────────────────
print("\nSetting up data generators...")

aug = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1,
    validation_split=0.2
)

if USE_CSV:
    import pandas as pd
    df = pd.read_csv(CSV_PATH)
    def fix_path(p):
        parts = p.replace('\\', '/').split('/')
        return os.path.join(IMAGE_BASE_DIR, parts[-2], parts[-1])
    df['fixed_path'] = df['path'].apply(fix_path)
    train_gen = aug.flow_from_dataframe(df, x_col='fixed_path', y_col='Class',
        target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='categorical', subset='training', shuffle=True)
    val_gen = aug.flow_from_dataframe(df, x_col='fixed_path', y_col='Class',
        target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='categorical', subset='validation', shuffle=False)
else:
    train_gen = aug.flow_from_directory(IMAGE_BASE_DIR,
        target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='categorical', subset='training', shuffle=True)
    val_gen = aug.flow_from_directory(IMAGE_BASE_DIR,
        target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='categorical', subset='validation', shuffle=False)

print(f"  Train samples : {train_gen.samples}")
print(f"  Val samples   : {val_gen.samples}")
print(f"  Class indices : {train_gen.class_indices}")

idx_to_class = {v: k for k, v in train_gen.class_indices.items()}
with open('models/class_labels.json', 'w') as f:
    json.dump(idx_to_class, f)

# ─── Build Model (MobileNetV2) ────────────────
print("\nBuilding MobileNetV2 model (transfer learning)...")

base_model = MobileNetV2(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
                         include_top=False, weights='imagenet')
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.4)(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
output = Dense(4, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

callbacks = [
    ModelCheckpoint(MODEL_SAVE_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),
    EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)
]

# Phase 1 — train top layers
print("\nPhase 1: Training top layers (base frozen)...")
model.fit(train_gen, validation_data=val_gen, epochs=10, callbacks=callbacks, verbose=1)

# Phase 2 — fine-tune
print("\nPhase 2: Fine-tuning top 30 layers of base...")
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS,
          initial_epoch=10, callbacks=callbacks, verbose=1)

loss, acc = model.evaluate(val_gen, verbose=0)
print(f"\nFinal Val Accuracy: {acc*100:.2f}%")

model.save(MODEL_SAVE_PATH)
print(f"\nCNN model saved to: {MODEL_SAVE_PATH}")
print("Class labels saved to: models/class_labels.json")
print("\nTraining complete! Run: python app.py")
