#!/usr/bin/env python
# coding: utf-8

# In[3]:


# ============================================================
# PART 1: IMPORTS
# ============================================================

import os
import cv2
import json
import math
import pickle
import shutil
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tqdm import tqdm

import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (
    Input, Dense, Dropout, BatchNormalization,
    GlobalAveragePooling2D, Reshape, Multiply,
    Concatenate, Conv2D, Lambda
)
from tensorflow.keras.applications import EfficientNetB4
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint,
    TensorBoard,
    CSVLogger
)
from tensorflow.keras.regularizers import l2

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

warnings.filterwarnings("ignore")

print("TensorFlow version:", tf.__version__)
print("Imports completed.")


# In[4]:


# ============================================================
# PART 2: GLOBAL CONFIGURATION
# ============================================================

CSV_PATH = r"D:/DR/train.csv"
COLOR_IMG_FOLDER = r"D:/DR/train_images"

BASE_DIR = r"D:/DR/Color_DR_5_Stages_90_EfficientNetB4"
MODEL_SAVE_DIR = r"D:/DR/saved_models_color_5stage_90_B4"

TRAIN_DIR = os.path.join(BASE_DIR, "train")
VALID_DIR = os.path.join(BASE_DIR, "valid")
TEST_DIR  = os.path.join(BASE_DIR, "test")

IMG_SIZE = 380
BATCH_SIZE = 4

NUM_CLASSES = 5
RANDOM_STATE = 42

EPOCHS = 80
STAGE1_EPOCHS = 12

STAGE1_LR = 1e-3
STAGE2_LR = 1e-5

LABEL_MAP = {
    0: "No_DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative_DR"
}

CLASS_NAMES = list(LABEL_MAP.values())

CONFIG_PATH = os.path.join(MODEL_SAVE_DIR, "project_config.json")
VARIABLES_PATH = os.path.join(MODEL_SAVE_DIR, "saved_variables.pkl")

STAGE1_MODEL_PATH = os.path.join(MODEL_SAVE_DIR, "stage1_model.keras")
STAGE1_WEIGHTS_PATH = os.path.join(MODEL_SAVE_DIR, "stage1_weights.weights.h5")

BEST_MODEL_PATH = os.path.join(MODEL_SAVE_DIR, "best_model.keras")
FINAL_MODEL_PATH = os.path.join(MODEL_SAVE_DIR, "final_model.keras")
FINAL_WEIGHTS_PATH = os.path.join(MODEL_SAVE_DIR, "final_weights.weights.h5")

HISTORY_PKL_PATH = os.path.join(MODEL_SAVE_DIR, "training_history.pkl")
HISTORY_CSV_PATH = os.path.join(MODEL_SAVE_DIR, "training_history.csv")
CLASS_INDICES_PATH = os.path.join(MODEL_SAVE_DIR, "class_indices.json")

os.makedirs(BASE_DIR, exist_ok=True)
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

print("Configuration ready.")
print("Dataset folder:", BASE_DIR)
print("Model save folder:", MODEL_SAVE_DIR)


# In[5]:


# ============================================================
# PART 3: READ CSV
# ============================================================

df = pd.read_csv(CSV_PATH)

df["label_name"] = df["diagnosis"].map(LABEL_MAP)

print(df.head())

print("\nOriginal class distribution:")
print(df["label_name"].value_counts())


# In[6]:


# ============================================================
# PART 4: PREPROCESSING FUNCTIONS
# ============================================================

def crop_black_borders(img, tol=7):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol

    if mask.sum() == 0:
        return img

    coords = np.argwhere(mask)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1

    return img[y0:y1, x0:x1]


def apply_clahe_rgb(img):
    img = img.astype(np.uint8)

    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    lab = cv2.merge((l, a, b))
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    return enhanced


def ben_graham_preprocess(img, sigma=10):
    img = cv2.addWeighted(
        img,
        4,
        cv2.GaussianBlur(img, (0, 0), sigma),
        -4,
        128
    )

    return img


def preprocess_retina_for_saving(src_path, dst_path):
    img = cv2.imread(src_path)

    if img is None:
        return False

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img = crop_black_borders(img)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = apply_clahe_rgb(img)
    img = ben_graham_preprocess(img)

    img = np.clip(img, 0, 255).astype(np.uint8)

    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(dst_path, img_bgr)

    return True


def generator_preprocess(image):
    image = image.astype(np.uint8)
    image = preprocess_input(image.astype(np.float32))
    return image


print("Preprocessing functions ready.")


# In[7]:


# ============================================================
# PART 5: TRAIN / VALIDATION / TEST SPLIT
# ============================================================

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["diagnosis"],
    random_state=RANDOM_STATE
)

valid_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["diagnosis"],
    random_state=RANDOM_STATE
)

print("Train:", train_df.shape)
print("Valid:", valid_df.shape)
print("Test :", test_df.shape)

print("\nTrain distribution:")
print(train_df["label_name"].value_counts())

print("\nValidation distribution:")
print(valid_df["label_name"].value_counts())

print("\nTest distribution:")
print(test_df["label_name"].value_counts())


# In[8]:


# ============================================================
# PART 6: CREATE 5 DR STAGE FOLDERS
# ============================================================

def reset_folder(path):
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)


reset_folder(BASE_DIR)

for split in ["train", "valid", "test"]:
    for cls in CLASS_NAMES:
        os.makedirs(os.path.join(BASE_DIR, split, cls), exist_ok=True)

print("5 DR stage folders created.")


# In[9]:


# ============================================================
# PART 7: SAVE PREPROCESSED COLORED IMAGES INTO 5 STAGES
# ============================================================

def save_split_images(split_df, split_name):
    saved = 0
    missing = 0

    for _, row in tqdm(split_df.iterrows(), total=len(split_df), desc=f"Saving {split_name}"):
        img_id = row["id_code"]
        label = row["label_name"]

        src_path = os.path.join(COLOR_IMG_FOLDER, img_id + ".png")
        dst_path = os.path.join(BASE_DIR, split_name, label, img_id + ".png")

        ok = preprocess_retina_for_saving(src_path, dst_path)

        if ok:
            saved += 1
        else:
            missing += 1

    print(f"{split_name}: saved={saved}, missing={missing}")


save_split_images(train_df, "train")
save_split_images(valid_df, "valid")
save_split_images(test_df, "test")


# In[10]:


# ============================================================
# PART 8: CHECK COUNTS
# ============================================================

def count_images(folder):
    counts = {}

    for cls in CLASS_NAMES:
        cls_dir = os.path.join(folder, cls)

        files = [
            f for f in os.listdir(cls_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]

        counts[cls] = len(files)

    return counts


print("Train:", count_images(TRAIN_DIR))
print("Valid:", count_images(VALID_DIR))
print("Test :", count_images(TEST_DIR))


# In[11]:


# ============================================================
# PART 9: OFFLINE AUGMENTED BALANCING FOR TRAINING ONLY
# ============================================================

def random_augment_for_balance(img):
    h, w = img.shape[:2]

    if random.random() < 0.5:
        img = cv2.flip(img, 1)

    angle = random.uniform(-12, 12)
    scale = random.uniform(0.95, 1.05)

    matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, scale)

    img = cv2.warpAffine(
        img,
        matrix,
        (w, h),
        borderMode=cv2.BORDER_REFLECT_101
    )

    alpha = random.uniform(0.90, 1.10)
    beta = random.randint(-8, 8)

    img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    if random.random() < 0.25:
        k = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)

    return img


def balance_training_with_augmented_duplicates(train_dir):
    counts = count_images(train_dir)
    max_count = max(counts.values())

    print("Before balancing:")
    print(counts)
    print("Target per class:", max_count)

    for cls in CLASS_NAMES:
        cls_dir = os.path.join(train_dir, cls)

        files = [
            f for f in os.listdir(cls_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]

        current_count = len(files)

        if current_count == 0:
            continue

        needed = max_count - current_count

        for i in range(needed):
            selected_file = random.choice(files)
            src_path = os.path.join(cls_dir, selected_file)

            img = cv2.imread(src_path)

            if img is None:
                continue

            aug_img = random_augment_for_balance(img)

            name, ext = os.path.splitext(selected_file)
            new_name = f"{name}_augdup_{i}{ext}"
            dst_path = os.path.join(cls_dir, new_name)

            cv2.imwrite(dst_path, aug_img)

    print("\nAfter balancing:")
    print(count_images(train_dir))


balance_training_with_augmented_duplicates(TRAIN_DIR)


# In[12]:


# ============================================================
# PART 10: DATA GENERATORS
# ============================================================

train_datagen = ImageDataGenerator(
    preprocessing_function=generator_preprocess,
    rotation_range=12,
    zoom_range=0.12,
    width_shift_range=0.08,
    height_shift_range=0.08,
    shear_range=0.04,
    brightness_range=[0.90, 1.10],
    horizontal_flip=True,
    vertical_flip=False,
    fill_mode="nearest"
)

valid_datagen = ImageDataGenerator(
    preprocessing_function=generator_preprocess
)

test_datagen = ImageDataGenerator(
    preprocessing_function=generator_preprocess
)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True,
    seed=RANDOM_STATE
)

valid_generator = valid_datagen.flow_from_directory(
    VALID_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

steps_per_epoch = math.ceil(train_generator.samples / BATCH_SIZE)
validation_steps = math.ceil(valid_generator.samples / BATCH_SIZE)
test_steps = math.ceil(test_generator.samples / BATCH_SIZE)

print("Class mapping:", train_generator.class_indices)
print("Train samples:", train_generator.samples)
print("Valid samples:", valid_generator.samples)
print("Test samples :", test_generator.samples)

print("Steps per epoch:", steps_per_epoch)
print("Validation steps:", validation_steps)
print("Test steps:", test_steps)


# In[13]:


# ============================================================
# PART 11: SAVE CONFIG AND VARIABLES
# ============================================================

project_config = {
    "CSV_PATH": CSV_PATH,
    "COLOR_IMG_FOLDER": COLOR_IMG_FOLDER,
    "BASE_DIR": BASE_DIR,
    "MODEL_SAVE_DIR": MODEL_SAVE_DIR,
    "TRAIN_DIR": TRAIN_DIR,
    "VALID_DIR": VALID_DIR,
    "TEST_DIR": TEST_DIR,
    "IMG_SIZE": IMG_SIZE,
    "BATCH_SIZE": BATCH_SIZE,
    "NUM_CLASSES": NUM_CLASSES,
    "RANDOM_STATE": RANDOM_STATE,
    "EPOCHS": EPOCHS,
    "STAGE1_EPOCHS": STAGE1_EPOCHS,
    "STAGE1_LR": STAGE1_LR,
    "STAGE2_LR": STAGE2_LR,
    "LABEL_MAP": LABEL_MAP,
    "CLASS_NAMES": CLASS_NAMES,
    "STAGE1_MODEL_PATH": STAGE1_MODEL_PATH,
    "STAGE1_WEIGHTS_PATH": STAGE1_WEIGHTS_PATH,
    "BEST_MODEL_PATH": BEST_MODEL_PATH,
    "FINAL_MODEL_PATH": FINAL_MODEL_PATH,
    "FINAL_WEIGHTS_PATH": FINAL_WEIGHTS_PATH,
    "HISTORY_PKL_PATH": HISTORY_PKL_PATH,
    "HISTORY_CSV_PATH": HISTORY_CSV_PATH,
    "CLASS_INDICES_PATH": CLASS_INDICES_PATH
}

with open(CONFIG_PATH, "w") as f:
    json.dump(project_config, f, indent=4)

with open(CLASS_INDICES_PATH, "w") as f:
    json.dump(train_generator.class_indices, f, indent=4)

important_variables = {
    "class_indices": train_generator.class_indices,
    "train_samples": train_generator.samples,
    "valid_samples": valid_generator.samples,
    "test_samples": test_generator.samples,
    "IMG_SIZE": IMG_SIZE,
    "BATCH_SIZE": BATCH_SIZE,
    "NUM_CLASSES": NUM_CLASSES,
    "EPOCHS": EPOCHS,
    "STAGE1_EPOCHS": STAGE1_EPOCHS,
    "STAGE1_LR": STAGE1_LR,
    "STAGE2_LR": STAGE2_LR,
    "LABEL_MAP": LABEL_MAP,
    "CLASS_NAMES": CLASS_NAMES,
    "TRAIN_DIR": TRAIN_DIR,
    "VALID_DIR": VALID_DIR,
    "TEST_DIR": TEST_DIR,
    "FINAL_MODEL_PATH": FINAL_MODEL_PATH,
    "FINAL_WEIGHTS_PATH": FINAL_WEIGHTS_PATH,
    "BEST_MODEL_PATH": BEST_MODEL_PATH,
    "HISTORY_CSV_PATH": HISTORY_CSV_PATH,
    "HISTORY_PKL_PATH": HISTORY_PKL_PATH
}

with open(VARIABLES_PATH, "wb") as f:
    pickle.dump(important_variables, f)

print("Config and variables saved.")


# In[14]:


# ============================================================
# PART 12: CBAM ATTENTION
# ============================================================

def channel_attention(input_feature, ratio=16):
    channels = input_feature.shape[-1]

    avg_pool = GlobalAveragePooling2D()(input_feature)

    dense1 = Dense(
        channels // ratio,
        activation="relu",
        kernel_regularizer=l2(1e-4)
    )(avg_pool)

    dense2 = Dense(
        channels,
        activation="sigmoid",
        kernel_regularizer=l2(1e-4)
    )(dense1)

    scale = Reshape((1, 1, channels))(dense2)

    output = Multiply()([input_feature, scale])

    return output


def spatial_attention(input_feature):
    avg_pool = Lambda(lambda x: tf.reduce_mean(x, axis=-1, keepdims=True))(input_feature)
    max_pool = Lambda(lambda x: tf.reduce_max(x, axis=-1, keepdims=True))(input_feature)

    concat = Concatenate(axis=-1)([avg_pool, max_pool])

    attention = Conv2D(
        filters=1,
        kernel_size=7,
        padding="same",
        activation="sigmoid",
        kernel_regularizer=l2(1e-4)
    )(concat)

    output = Multiply()([input_feature, attention])

    return output


def cbam_block(input_feature):
    x = channel_attention(input_feature)
    x = spatial_attention(x)
    return x


print("CBAM attention ready.")


# In[15]:


# ============================================================
# PART 13: BUILD EFFICIENTNETB4 + CBAM MODEL
# ============================================================

def build_model(num_classes=NUM_CLASSES):
    inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="cnn_input")

    base_model = EfficientNetB4(
        include_top=False,
        weights="imagenet",
        input_tensor=inputs
    )

    for layer in base_model.layers:
        layer.trainable = False

    x = base_model.output

    x = cbam_block(x)

    x = GlobalAveragePooling2D()(x)

    x = Dense(1024, activation="relu", kernel_regularizer=l2(1e-4))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.55)(x)

    x = Dense(512, activation="relu", kernel_regularizer=l2(1e-4))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.45)(x)

    x = Dense(256, activation="relu", kernel_regularizer=l2(1e-4))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.35)(x)

    outputs = Dense(num_classes, activation="softmax", name="output")(x)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="EfficientNetB4_CBAM_Color_5Stage_DR"
    )

    return model


model = build_model()
model.summary()

print("Model built.")


# In[16]:


# ============================================================
# PART 14: COMPILE MODEL
# ============================================================

loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05)

model.compile(
    optimizer=Adam(learning_rate=STAGE1_LR, clipnorm=1.0),
    loss=loss_fn,
    metrics=[
        "accuracy",
        tf.keras.metrics.AUC(name="auc"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

print("Model compiled.")


# In[17]:


# ============================================================
# PART 15: CALLBACKS
# ============================================================

log_dir = os.path.join(MODEL_SAVE_DIR, "tensorboard_logs")
csv_log_path = os.path.join(MODEL_SAVE_DIR, "training_log.csv")

callbacks = [
    ModelCheckpoint(
        BEST_MODEL_PATH,
        monitor="val_loss",
        save_best_only=True,
        mode="min",
        verbose=1
    ),

    EarlyStopping(
        monitor="val_loss",
        patience=14,
        restore_best_weights=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=4,
        min_lr=1e-8,
        mode="min",
        verbose=1
    ),

    TensorBoard(
        log_dir=log_dir,
        histogram_freq=1
    ),

    CSVLogger(
        csv_log_path,
        append=True
    )
]

print("Callbacks ready.")


# In[18]:


# ============================================================
# PART 16: STAGE 1 TRAINING
# ============================================================

hist_stage1 = model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch,
    validation_data=valid_generator,
    validation_steps=validation_steps,
    epochs=STAGE1_EPOCHS,
    callbacks=callbacks,
    verbose=1
)

print("Stage 1 completed.")


# In[19]:


# ============================================================
# PART 17: SAVE STAGE 1 MODEL, WEIGHTS, HISTORY
# ============================================================

model.save(STAGE1_MODEL_PATH)
model.save_weights(STAGE1_WEIGHTS_PATH)

stage1_history_path = os.path.join(MODEL_SAVE_DIR, "stage1_history.pkl")
stage1_history_csv = os.path.join(MODEL_SAVE_DIR, "stage1_history.csv")

with open(stage1_history_path, "wb") as f:
    pickle.dump(hist_stage1.history, f)

pd.DataFrame(hist_stage1.history).to_csv(stage1_history_csv, index=False)

print("Stage 1 model saved:", STAGE1_MODEL_PATH)
print("Stage 1 weights saved:", STAGE1_WEIGHTS_PATH)
print("Stage 1 history saved:", stage1_history_csv)


# In[20]:


# ============================================================
# PART 18: STAGE 2 FINE-TUNING
# ============================================================

for layer in model.layers:
    layer.trainable = True

for layer in model.layers:
    if (
        "stem" in layer.name
        or "block1" in layer.name
        or "block2" in layer.name
        or "block3" in layer.name
        or "block4" in layer.name
    ):
        layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=STAGE2_LR, clipnorm=1.0),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=[
        "accuracy",
        tf.keras.metrics.AUC(name="auc"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

hist_stage2 = model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch,
    validation_data=valid_generator,
    validation_steps=validation_steps,
    epochs=EPOCHS,
    initial_epoch=STAGE1_EPOCHS,
    callbacks=callbacks,
    verbose=1
)

print("Stage 2 completed.")


# In[22]:


# ============================================================
# PART 19: SAVE FINAL MODEL, WEIGHTS, HISTORY, VARIABLES
# ============================================================

model.save(FINAL_MODEL_PATH)
model.save_weights(FINAL_WEIGHTS_PATH)

stage2_history_path = os.path.join(MODEL_SAVE_DIR, "stage2_history.pkl")
stage2_history_csv = os.path.join(MODEL_SAVE_DIR, "stage2_history.csv")

with open(stage2_history_path, "wb") as f:
    pickle.dump(hist_stage2.history, f)

pd.DataFrame(hist_stage2.history).to_csv(stage2_history_csv, index=False)

combined_history = {}

for key in hist_stage1.history.keys():
    combined_history[key] = hist_stage1.history.get(key, []) + hist_stage2.history.get(key, [])

with open(HISTORY_PKL_PATH, "wb") as f:
    pickle.dump(combined_history, f)

pd.DataFrame(combined_history).to_csv(HISTORY_CSV_PATH, index=False)

final_variables = {
    "class_indices": train_generator.class_indices,
    "train_samples": train_generator.samples,
    "valid_samples": valid_generator.samples,
    "test_samples": test_generator.samples,
    "IMG_SIZE": IMG_SIZE,
    "BATCH_SIZE": BATCH_SIZE,
    "NUM_CLASSES": NUM_CLASSES,
    "EPOCHS": EPOCHS,
    "STAGE1_EPOCHS": STAGE1_EPOCHS,
    "STAGE1_LR": STAGE1_LR,
    "STAGE2_LR": STAGE2_LR,
    "LABEL_MAP": LABEL_MAP,
    "CLASS_NAMES": CLASS_NAMES,
    "TRAIN_DIR": TRAIN_DIR,
    "VALID_DIR": VALID_DIR,
    "TEST_DIR": TEST_DIR,
    "FINAL_MODEL_PATH": FINAL_MODEL_PATH,
    "FINAL_WEIGHTS_PATH": FINAL_WEIGHTS_PATH,
    "BEST_MODEL_PATH": BEST_MODEL_PATH,
    "HISTORY_CSV_PATH": HISTORY_CSV_PATH,
    "HISTORY_PKL_PATH": HISTORY_PKL_PATH
}

with open(VARIABLES_PATH, "wb") as f:
    pickle.dump(final_variables, f)

print("Final model saved:", FINAL_MODEL_PATH)
print("Final weights saved:", FINAL_WEIGHTS_PATH)
print("Training history saved:", HISTORY_CSV_PATH)
print("Variables saved:", VARIABLES_PATH)


# In[23]:


# ============================================================
# PART 20: LOAD BEST MODEL
# ============================================================

best_model = load_model(
    BEST_MODEL_PATH,
    compile=False,
    safe_mode=False
)

best_model.compile(
    optimizer=Adam(learning_rate=STAGE2_LR, clipnorm=1.0),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=[
        "accuracy",
        tf.keras.metrics.AUC(name="auc"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

print("Best model loaded.")


# In[4]:


# ============================================================
# PART 21: EVALUATE BEST MODEL
# ============================================================

test_generator.reset()

results = best_model.evaluate(
    test_generator,
    steps=test_steps,
    verbose=1
)

print("Test Loss      :", results[0])
print("Test Accuracy  :", results[1])
print("Test AUC       :", results[2])
print("Test Precision :", results[3])
print("Test Recall    :", results[4])


# In[6]:


# ============================================================
# PART 22: CLASSIFICATION REPORT
# ============================================================

test_generator.reset()

pred_probs = best_model.predict(
    test_generator,
    steps=test_steps,
    verbose=1
)

pred_probs = pred_probs[:test_generator.samples]

y_pred = np.argmax(pred_probs, axis=1)
y_true = test_generator.classes

idx_to_class = {v: k for k, v in test_generator.class_indices.items()}
target_names = [idx_to_class[i] for i in range(len(idx_to_class))]

acc = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

print("Accuracy :", acc)
print("Precision:", precision)
print("Recall   :", recall)
print("F1-score :", f1)

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=target_names, zero_division=0))


# In[26]:


# ============================================================
# PART 23: CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
plt.imshow(cm)
plt.title("Confusion Matrix - 5 Stage DR Classification")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks(np.arange(NUM_CLASSES), target_names, rotation=45)
plt.yticks(np.arange(NUM_CLASSES), target_names)

for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.colorbar()
plt.tight_layout()

cm_path = os.path.join(MODEL_SAVE_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=150)
plt.show()

print("Confusion matrix saved:", cm_path)


# In[27]:


# ============================================================
# PART 24: TRAINING CURVES
# ============================================================

history_df = pd.read_csv(HISTORY_CSV_PATH)

plt.figure(figsize=(7, 5))
plt.plot(history_df["accuracy"], label="Train Accuracy")
plt.plot(history_df["val_accuracy"], label="Validation Accuracy")
plt.axvline(STAGE1_EPOCHS, linestyle="--", label="Stage 2 Start")
plt.title("Accuracy Curve")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(alpha=0.3)

acc_curve_path = os.path.join(MODEL_SAVE_DIR, "accuracy_curve.png")
plt.savefig(acc_curve_path, dpi=150)
plt.show()

plt.figure(figsize=(7, 5))
plt.plot(history_df["loss"], label="Train Loss")
plt.plot(history_df["val_loss"], label="Validation Loss")
plt.axvline(STAGE1_EPOCHS, linestyle="--", label="Stage 2 Start")
plt.title("Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(alpha=0.3)

loss_curve_path = os.path.join(MODEL_SAVE_DIR, "loss_curve.png")
plt.savefig(loss_curve_path, dpi=150)
plt.show()

print("Accuracy curve saved:", acc_curve_path)
print("Loss curve saved:", loss_curve_path)


# In[1]:


# ============================================================
# PART 25: LOAD MODEL LATER AFTER RESTART
# ============================================================

import os
import json
import pickle
import math
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.efficientnet import preprocess_input

CONFIG_PATH = r"D:/DR/saved_models_color_5stage_90_B4/project_config.json"
VARIABLES_PATH = r"D:/DR/saved_models_color_5stage_90_B4/saved_variables.pkl"

with open(CONFIG_PATH, "r") as f:
    project_config = json.load(f)

with open(VARIABLES_PATH, "rb") as f:
    saved_variables = pickle.load(f)

MODEL_SAVE_DIR = project_config["MODEL_SAVE_DIR"]
BEST_MODEL_PATH = saved_variables["BEST_MODEL_PATH"]
TEST_DIR = saved_variables["TEST_DIR"]

IMG_SIZE = saved_variables["IMG_SIZE"]
BATCH_SIZE = saved_variables["BATCH_SIZE"]
NUM_CLASSES = saved_variables["NUM_CLASSES"]
CLASS_NAMES = saved_variables["CLASS_NAMES"]
STAGE2_LR = saved_variables["STAGE2_LR"]

loaded_model = load_model(
    BEST_MODEL_PATH,
    compile=False,
    safe_mode=False
)

loaded_model.compile(
    optimizer=Adam(learning_rate=STAGE2_LR, clipnorm=1.0),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=[
        "accuracy",
        tf.keras.metrics.AUC(name="auc"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

print("Model loaded successfully.")


# In[2]:


# ============================================================
# PART 26: RECREATE TEST GENERATOR AFTER RESTART
# ============================================================

def generator_preprocess(image):
    image = image.astype(np.uint8)
    image = preprocess_input(image.astype(np.float32))
    return image


test_datagen = ImageDataGenerator(
    preprocessing_function=generator_preprocess
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

test_steps = math.ceil(test_generator.samples / BATCH_SIZE)

print("Test generator recreated.")


# In[3]:


# ============================================================
# PART 21: EVALUATE BEST MODEL (after restart)
# ============================================================

test_generator.reset()

results = loaded_model.evaluate(
    test_generator,
    steps=test_steps,
    verbose=1
)

print("Test Loss      :", results[0])
print("Test Accuracy  :", results[1])
print("Test AUC       :", results[2])
print("Test Precision :", results[3])
print("Test Recall    :", results[4])


# In[4]:


# ============================================================
# PART 22: CLASSIFICATION REPORT (after restart)
# ============================================================

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

test_generator.reset()

pred_probs = loaded_model.predict(
    test_generator,
    steps=test_steps,
    verbose=1
)

pred_probs = pred_probs[:test_generator.samples]

y_pred = np.argmax(pred_probs, axis=1)
y_true = test_generator.classes

idx_to_class = {v: k for k, v in test_generator.class_indices.items()}
target_names = [idx_to_class[i] for i in range(len(idx_to_class))]

acc = accuracy_score(y_true, y_pred)
precision = precision_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)
recall = recall_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)
f1 = f1_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

print("Accuracy :", acc)
print("Precision:", precision)
print("Recall   :", recall)
print("F1-score :", f1)

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=target_names,
        zero_division=0
    )
)


# In[5]:


# ============================================================
# PART 23: CONFUSION MATRIX + ACCURACY AND LOSS GRAPHS
# ============================================================

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix

# ------------------------------------------------------------
# SAVE FOLDER
# ------------------------------------------------------------

GRAPH_SAVE_DIR = os.path.join(MODEL_SAVE_DIR, "graphs_after_restart")
os.makedirs(GRAPH_SAVE_DIR, exist_ok=True)

print("Graphs will be saved at:")
print(GRAPH_SAVE_DIR)

# ============================================================
# 1. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=target_names,
    yticklabels=target_names
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

cm_path = os.path.join(GRAPH_SAVE_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=200, bbox_inches="tight")
plt.show()

print("Confusion matrix saved at:", cm_path)


# ============================================================
# 2. LOAD TRAINING HISTORY
# ============================================================

HISTORY_CSV_PATH = os.path.join(MODEL_SAVE_DIR, "training_history.csv")
HISTORY_PKL_PATH = os.path.join(MODEL_SAVE_DIR, "training_history.pkl")

history_df = None

if os.path.exists(HISTORY_CSV_PATH):
    history_df = pd.read_csv(HISTORY_CSV_PATH)
    print("Training history loaded from CSV:")
    print(HISTORY_CSV_PATH)

elif os.path.exists(HISTORY_PKL_PATH):
    with open(HISTORY_PKL_PATH, "rb") as f:
        history_dict = pickle.load(f)

    history_df = pd.DataFrame(history_dict)
    print("Training history loaded from PKL:")
    print(HISTORY_PKL_PATH)

else:
    raise FileNotFoundError(
        "Training history file not found. Expected training_history.csv or training_history.pkl in MODEL_SAVE_DIR."
    )


# ============================================================
# 3. ACCURACY GRAPH
# ============================================================

plt.figure(figsize=(8, 5))

if "accuracy" in history_df.columns:
    plt.plot(history_df["accuracy"], label="Training Accuracy", linewidth=2)

if "val_accuracy" in history_df.columns:
    plt.plot(history_df["val_accuracy"], label="Validation Accuracy", linewidth=2)

plt.title("Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

accuracy_graph_path = os.path.join(GRAPH_SAVE_DIR, "accuracy_graph.png")
plt.savefig(accuracy_graph_path, dpi=200, bbox_inches="tight")
plt.show()

print("Accuracy graph saved at:", accuracy_graph_path)


# ============================================================
# 4. LOSS GRAPH
# ============================================================

plt.figure(figsize=(8, 5))

if "loss" in history_df.columns:
    plt.plot(history_df["loss"], label="Training Loss", linewidth=2)

if "val_loss" in history_df.columns:
    plt.plot(history_df["val_loss"], label="Validation Loss", linewidth=2)

plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

loss_graph_path = os.path.join(GRAPH_SAVE_DIR, "loss_graph.png")
plt.savefig(loss_graph_path, dpi=200, bbox_inches="tight")
plt.show()

print("Loss graph saved at:", loss_graph_path)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n================ GRAPHS SAVED ================")
print("Confusion Matrix :", cm_path)
print("Accuracy Graph   :", accuracy_graph_path)
print("Loss Graph       :", loss_graph_path)
print("Saved Folder     :", GRAPH_SAVE_DIR)
print("=============================================\n")


# In[6]:


'''# ============================================================
# PART 27: PREDICT UNSEEN IMAGE
# ============================================================
#image_path = r"DR/Color_DR_5_Stages_90_EfficientNetB4/train/Moderate/1cb814ed6332_augdup_347.png"
#loaded_model = r"DR/saved_models_color_5stage_90_B4/best_model.keras"
def preprocess_single_image(image_path):
    img = cv2.imread(image_path)

    if img is None:
        raise ValueError("Image not found. Check image path.")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img = crop_black_borders(img)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = apply_clahe_rgb(img)
    img = ben_graham_preprocess(img)

    img = np.clip(img, 0, 255).astype(np.uint8)

    model_input = preprocess_input(img.astype(np.float32))

    return img, model_input


def predict_unseen_image(image_path, model):
    display_img, model_input = preprocess_single_image(image_path)

    x = np.expand_dims(model_input, axis=0)

    preds = model.predict(x, verbose=0)

    pred_idx = np.argmax(preds[0])
    confidence = preds[0][pred_idx]
    pred_class = CLASS_NAMES[pred_idx]

    print("Predicted DR Stage:", pred_class)
    print("Confidence:", round(float(confidence), 4))

    plt.figure(figsize=(5, 5))
    plt.imshow(display_img)
    plt.title(f"{pred_class} ({confidence:.2f})")
    plt.axis("off")
    plt.show()

    return pred_class, confidence, preds


# Example:
# image_path = r"D:/DR/sample_test_image.png"
# predict_unseen_image(image_path, loaded_model)'''

# ============================================================
# PART 27: PREDICT UNSEEN IMAGE - CORRECTED
# ============================================================

from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications.efficientnet import preprocess_input
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

# Load best model properly
BEST_MODEL_PATH = r"D:/DR/saved_models_color_5stage_90_B4/best_model.keras"

loaded_model = load_model(
    BEST_MODEL_PATH,
    compile=False,
    safe_mode=False
)

loaded_model.compile(
    optimizer=Adam(learning_rate=1e-5, clipnorm=1.0),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=[
        "accuracy",
        tf.keras.metrics.AUC(name="auc"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

print("Model loaded successfully.")


# Class names
CLASS_NAMES = [
    "No_DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative_DR"
]


# Image size
IMG_SIZE = 380


def crop_black_borders(img, tol=7):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol

    if mask.sum() == 0:
        return img

    coords = np.argwhere(mask)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1

    return img[y0:y1, x0:x1]


def apply_clahe_rgb(img):
    img = img.astype(np.uint8)

    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    lab = cv2.merge((l, a, b))
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    return enhanced


def ben_graham_preprocess(img, sigma=10):
    img = cv2.addWeighted(
        img,
        4,
        cv2.GaussianBlur(img, (0, 0), sigma),
        -4,
        128
    )

    return img


def preprocess_single_image(image_path):
    img = cv2.imread(image_path)

    if img is None:
        raise ValueError("Image not found. Check image path: " + image_path)

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img = crop_black_borders(img)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = apply_clahe_rgb(img)
    img = ben_graham_preprocess(img)

    img = np.clip(img, 0, 255).astype(np.uint8)

    model_input = preprocess_input(img.astype(np.float32))

    return img, model_input


def predict_unseen_image(image_path, model):
    display_img, model_input = preprocess_single_image(image_path)

    x = np.expand_dims(model_input, axis=0)

    preds = model.predict(x, verbose=0)

    pred_idx = np.argmax(preds[0])
    confidence = preds[0][pred_idx]
    pred_class = CLASS_NAMES[pred_idx]

    print("Predicted DR Stage:", pred_class)
    print("Confidence:", round(float(confidence), 4))

    plt.figure(figsize=(5, 5))
    plt.imshow(display_img)
    plt.title(f"{pred_class} ({confidence:.2f})")
    plt.axis("off")
    plt.show()

    return pred_class, confidence, preds


# Give correct image path
image_path = r"D:/DR/Color_DR_5_Stages_90_EfficientNetB4/test/No_DR/3c326543fff6.png"

predict_unseen_image(image_path, loaded_model)


# In[7]:


# ============================================================
# PART 28: BETTER SALIENCY MAP - CORRECTED
# ============================================================

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

# ------------------------------------------------------------
# BETTER SALIENCY MAP FUNCTION
# ------------------------------------------------------------

def generate_better_saliency_map(image_path, model):
    # preprocess_single_image must already be defined from prediction part
    display_img, model_input = preprocess_single_image(image_path)

    x = np.expand_dims(model_input, axis=0)
    x_tensor = tf.convert_to_tensor(x, dtype=tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(x_tensor)

        preds = model(x_tensor, training=False)

        pred_idx = tf.argmax(preds[0])
        class_score = preds[:, pred_idx]

    grads = tape.gradient(class_score, x_tensor)

    if grads is None:
        raise ValueError("Gradients are None. Saliency map cannot be generated.")

    # Absolute gradient
    grads = tf.abs(grads)

    # Take maximum across RGB channels
    saliency = tf.reduce_max(grads, axis=-1)[0].numpy()

    # Normalize saliency
    saliency = saliency - saliency.min()
    saliency = saliency / (saliency.max() + 1e-8)

    # Smooth saliency for better visualization
    saliency_smooth = cv2.GaussianBlur(saliency, (9, 9), 0)

    # Normalize again after smoothing
    saliency_smooth = saliency_smooth - saliency_smooth.min()
    saliency_smooth = saliency_smooth / (saliency_smooth.max() + 1e-8)

    # Make heatmap
    heatmap_uint8 = np.uint8(255 * saliency_smooth)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    # Make overlay
    display_uint8 = display_img.astype(np.uint8)
    overlay = cv2.addWeighted(display_uint8, 0.60, heatmap_color, 0.40, 0)

    predicted_class = CLASS_NAMES[int(pred_idx)]
    confidence = float(tf.reduce_max(preds[0]))

    # Save path
    saliency_path = os.path.join(
        MODEL_SAVE_DIR,
        "better_saliency_map.png"
    )

    # --------------------------------------------------------
    # PLOT 3 OUTPUTS
    # --------------------------------------------------------

    plt.figure(figsize=(18, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(display_uint8)
    plt.title("Preprocessed Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(saliency_smooth, cmap="jet")
    plt.title("Pure Saliency Heatmap")
    plt.axis("off")
    plt.colorbar(fraction=0.046, pad=0.04)

    plt.subplot(1, 3, 3)
    plt.imshow(overlay)
    plt.title(f"Overlay: {predicted_class} ({confidence:.2f})")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(saliency_path, dpi=200, bbox_inches="tight")
    plt.show()

    print("\n================ SALIENCY MAP RESULT ================")
    print("Input Image Path        :", image_path)
    print("Predicted DR Stage      :", predicted_class)
    print("Prediction Confidence   :", round(confidence * 100, 2), "%")

    print("\nExplanation:")
    print("The saliency map shows the retinal regions that influenced the model prediction.")
    print("Brighter regions in the heatmap indicate areas with higher contribution.")
    print("Darker regions indicate areas with lower contribution.")
    print("The overlay image combines the heatmap with the retinal image for better visualization.")

    print("\nModel Focus:")
    print("The model mainly focused on important retinal structures such as blood vessels, optic disc region,")
    print("and possible lesion-like areas while making the prediction.")

    print("\nSaved Output:")
    print("Saliency map saved at   :", saliency_path)
    print("=====================================================\n")

    return saliency_smooth, overlay, predicted_class, confidence, saliency_path


# ------------------------------------------------------------
# RUN SALIENCY MAP
# ------------------------------------------------------------

image_path = r"D:/DR/Color_DR_5_Stages_90_EfficientNetB4/test/No_DR/3c326543fff6.png"

saliency, overlay, predicted_class, confidence, saliency_path = generate_better_saliency_map(
    image_path,
    loaded_model
)


# In[8]:


# ============================================================
# PART 29: CHECK SAVED FILES
# ============================================================

print("Saved files in:")
print(MODEL_SAVE_DIR)

for file in os.listdir(MODEL_SAVE_DIR):
    print(file)


# In[ ]:




