'''import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# ------------------------------
# Paths
# ------------------------------
BASE_DIR = "data"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
TEST_DIR  = os.path.join(BASE_DIR, "test")

print("Train classes:", os.listdir(TRAIN_DIR))
print("Test classes :", os.listdir(TEST_DIR))

# ------------------------------
# Image parameters
# ------------------------------
IMG_SIZE = 224
BATCH_SIZE = 16

# ------------------------------
# Data Generators
# ------------------------------
train_datagen = ImageDataGenerator(
    rescale=1.0/255,
    rotation_range=20,
    zoom_range=0.2,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)

test_datagen = ImageDataGenerator(rescale=1.0/255)

train_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training'
)

val_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation'
)

test_data = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

print("Class indices:", train_data.class_indices)

# ------------------------------
# Model (Hybrid CNN)
# ------------------------------
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base_model.trainable = False

x = GlobalAveragePooling2D()(base_model.output)
x = Dropout(0.4)(x)
x = Dense(64, activation='relu')(x)
x = Dropout(0.3)(x)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=[
        'accuracy',
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

model.summary()

# ------------------------------
# Callbacks
# ------------------------------
checkpoint = ModelCheckpoint(
    "best_model.h5",
    save_best_only=True,
    monitor='val_loss',
    mode='min',
    verbose=1
)

earlystop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True,
    verbose=1
)

# ------------------------------
# Train
# ------------------------------
history = model.fit(
    train_data,
    epochs=8,
    validation_data=val_data,
    callbacks=[checkpoint, earlystop]
)

# ------------------------------
# Evaluate
# ------------------------------
test_loss, test_acc, test_prec, test_rec = model.evaluate(test_data)

print("Test Accuracy :", test_acc)
print("Precision     :", test_prec)
print("Recall        :", test_rec)
'''





'''import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, roc_auc_score, classification_report, confusion_matrix

# ------------------------------
# Paths
# ------------------------------
BASE_DIR = "data"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
TEST_DIR  = os.path.join(BASE_DIR, "test")

print("Train classes:", os.listdir(TRAIN_DIR))
print("Test classes :", os.listdir(TEST_DIR))



# ------------------------------
# Image parameters
# ------------------------------
IMG_SIZE = 224
BATCH_SIZE = 16

# ------------------------------
# Data Generators (IMPORTANT CHANGE HERE)
# ------------------------------
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,   # 🔥 REQUIRED for ResNet
    rotation_range=25,
    zoom_range=0.25,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)

test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input    # 🔥 REQUIRED
)

train_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training'
)

val_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation'
)

test_data = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

print("Class indices:", train_data.class_indices)

# ------------------------------
# CHECK TEST DISTRIBUTION (VERY IMPORTANT)
# ------------------------------
print("\nTest label distribution:")
unique, counts = np.unique(test_data.classes, return_counts=True)
print(dict(zip(unique, counts)))

# ------------------------------
# Class Weights
# ------------------------------
classes = train_data.classes

class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(classes),
    y=classes
)

class_weights = dict(enumerate(class_weights))
print("\nClass Weights:", class_weights)

# ------------------------------
# Model (ResNet50)
# ------------------------------
base_model = ResNet50(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base_model.trainable = False

x = GlobalAveragePooling2D()(base_model.output)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
x = Dense(64, activation='relu')(x)
x = Dropout(0.3)(x)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss='binary_crossentropy',
    metrics=[
        'accuracy',
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="auc")
    ]
)

model.summary()

# ------------------------------
# Callbacks
# ------------------------------
checkpoint = ModelCheckpoint(
    "sample.h5",
    #"best_model_resnet50.h5",
    save_best_only=True,
    monitor='val_loss',
    verbose=1
)

earlystop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

# ------------------------------
# Train
# ------------------------------
history = model.fit(
    train_data,
    epochs=20,
    validation_data=val_data,
    callbacks=[checkpoint, earlystop],
    class_weight=class_weights
)

# ------------------------------
# Evaluate
# ------------------------------
test_loss, test_acc, test_prec, test_rec, test_auc = model.evaluate(test_data)

print("\n===== BASIC TEST METRICS =====")
print("Accuracy  :", test_acc)
print("Precision :", test_prec)
print("Recall    :", test_rec)
print("ROC-AUC   :", test_auc)

# ------------------------------
# Advanced Metrics
# ------------------------------
y_true = test_data.classes
y_probs = model.predict(test_data).ravel()

# Medical threshold
y_pred = (y_probs >= 0.3).astype(int)

print("\n===== ADVANCED METRICS =====")
print("F1-score :", f1_score(y_true, y_pred))
print("ROC-AUC  :", roc_auc_score(y_true, y_probs))

print("\nClassification Report:\n")
print(classification_report(y_true, y_pred))

print("Confusion Matrix:\n")
print(confusion_matrix(y_true, y_pred))
'''


'''import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0, MobileNetV2, ResNet50
from tensorflow.keras.applications.efficientnet import preprocess_input as eff_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mob_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as res_preprocess
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Concatenate, Input
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, roc_auc_score, classification_report, confusion_matrix

# ------------------------------
# Paths
# ------------------------------
BASE_DIR = "data"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
TEST_DIR  = os.path.join(BASE_DIR, "test")

print("Train classes:", os.listdir(TRAIN_DIR))
print("Test classes :", os.listdir(TEST_DIR))

# ------------------------------
# Image parameters
# ------------------------------
IMG_SIZE = 224
BATCH_SIZE = 8        # hybrid is heavy → small batch size
EPOCHS_STAGE1 = 15
EPOCHS_STAGE2 = 15

# ------------------------------
# Data Generators (NO RESCALE HERE!)
# ------------------------------
train_datagen = ImageDataGenerator(
    rotation_range=25,
    zoom_range=0.25,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)

test_datagen = ImageDataGenerator()

train_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training'
)

val_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation'
)

test_data = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

# ------------------------------
# Dataset checks
# ------------------------------
print("\nClass indices:", train_data.class_indices)

print("\nTest label distribution:")
unique, counts = np.unique(test_data.classes, return_counts=True)
print(dict(zip(unique, counts)))

# ------------------------------
# Class Weights (important)
# ------------------------------
classes = train_data.classes

class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(classes),
    y=classes
)

class_weights = dict(enumerate(class_weights))
print("\nClass Weights:", class_weights)

# ------------------------------
# HYBRID MODEL
# ------------------------------

input_layer = Input(shape=(IMG_SIZE, IMG_SIZE, 3))

# -------- EfficientNetB0 branch --------
x1 = eff_preprocess(input_layer)
base_eff = EfficientNetB0(weights='imagenet', include_top=False, input_tensor=x1)
base_eff.trainable = False
f1 = GlobalAveragePooling2D()(base_eff.output)

# -------- MobileNetV2 branch --------
x2 = mob_preprocess(input_layer)
base_mob = MobileNetV2(weights='imagenet', include_top=False, input_tensor=x2)
base_mob.trainable = False
f2 = GlobalAveragePooling2D()(base_mob.output)

# -------- ResNet50 branch --------
x3 = res_preprocess(input_layer)
base_res = ResNet50(weights='imagenet', include_top=False, input_tensor=x3)
base_res.trainable = False
f3 = GlobalAveragePooling2D()(base_res.output)

# -------- Merge features --------
merged = Concatenate()([f1, f2, f3])

x = Dense(512, activation='relu')(merged)
x = Dropout(0.5)(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=input_layer, outputs=output)

# ------------------------------
# Compile (Stage 1 – frozen backbones)
# ------------------------------
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss='binary_crossentropy',
    metrics=[
        'accuracy',
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="auc")
    ]
)

model.summary()

# ------------------------------
# Callbacks
# ------------------------------
checkpoint = ModelCheckpoint(
    "best_hybrid_model.h5",
    save_best_only=True,
    monitor='val_loss',
    verbose=1
)

earlystop = EarlyStopping(
    monitor='val_loss',
    patience=6,
    restore_best_weights=True,
    verbose=1
)

# ------------------------------
# Stage 1 Training (feature extractor only)
# ------------------------------
print("\n===== STAGE 1 TRAINING (Frozen Backbones) =====\n")

history = model.fit(
    train_data,
    epochs=EPOCHS_STAGE1,
    validation_data=val_data,
    callbacks=[checkpoint, earlystop],
    class_weight=class_weights
)

# ------------------------------
# Stage 2 – Fine-tuning (VERY IMPORTANT)
# ------------------------------
print("\n===== STAGE 2 FINE-TUNING =====\n")

# Unfreeze last layers of each backbone
for layer in base_eff.layers[-20:]:
    layer.trainable = True

for layer in base_mob.layers[-20:]:
    layer.trainable = True

for layer in base_res.layers[-30:]:
    layer.trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),  # low LR
    loss='binary_crossentropy',
    metrics=[
        'accuracy',
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="auc")
    ]
)

history_finetune = model.fit(
    train_data,
    epochs=EPOCHS_STAGE2,
    validation_data=val_data,
    callbacks=[checkpoint, earlystop],
    class_weight=class_weights
)

# ------------------------------
# Evaluate (Basic)
# ------------------------------
test_loss, test_acc, test_prec, test_rec, test_auc = model.evaluate(test_data)

print("\n===== BASIC TEST METRICS =====")
print("Accuracy  :", test_acc)
print("Precision :", test_prec)
print("Recall    :", test_rec)
print("ROC-AUC   :", test_auc)

# ------------------------------
# Advanced Metrics
# ------------------------------
y_true = test_data.classes
y_probs = model.predict(test_data).ravel()

# Medical threshold
y_pred = (y_probs >= 0.3).astype(int)

print("\n===== ADVANCED METRICS =====")
print("F1-score :", f1_score(y_true, y_pred))
print("ROC-AUC  :", roc_auc_score(y_true, y_probs))

print("\nClassification Report:\n")
print(classification_report(y_true, y_pred))

print("Confusion Matrix:\n")
print(confusion_matrix(y_true, y_pred))
'''






'''
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

# ==============================
# Paths
# ==============================
BASE_DIR = "data"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
TEST_DIR  = os.path.join(BASE_DIR, "test")

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ==============================
# Image Parameters
# ==============================
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 15

# ==============================
# Data Generator (Load All Classes)
# ==============================
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=25,
    zoom_range=0.25,
    width_shift_range=0.15,
    height_shift_range=0.15,
    horizontal_flip=True,
    validation_split=0.2
)

test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

train_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',   # IMPORTANT
    subset='training'
)

val_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

test_data = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

print("Original Class Indices:", train_data.class_indices)

# ==============================
# Identify benign class index
# ==============================
benign_index = train_data.class_indices.get("benign")

if benign_index is None:
    raise ValueError("Folder named 'benign' not found!")

print("Benign class index:", benign_index)

# ==============================
# Custom Wrapper to Convert Labels
# ==============================
def convert_to_binary(generator):
    while True:
        images, labels = next(generator)
        binary_labels = (np.argmax(labels, axis=1) != benign_index).astype(int)
        yield images, binary_labels

train_binary = convert_to_binary(train_data)
val_binary   = convert_to_binary(val_data)
test_binary  = convert_to_binary(test_data)

# ==============================
# ResNet50 Model
# ==============================
base_model = ResNet50(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base_model.trainable = False

x = GlobalAveragePooling2D()(base_model.output)
x = BatchNormalization()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
x = Dense(64, activation='relu')(x)
x = Dropout(0.3)(x)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='binary_crossentropy',
    metrics=[
        'accuracy',
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

model.summary()

# ==============================
# Callbacks
# ==============================
checkpoint = ModelCheckpoint(
    os.path.join(RESULTS_DIR, "best_resnet50_binary.h5"),
    monitor='val_loss',
    save_best_only=True,
    mode='min',
    verbose=1
)

earlystop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.3,
    patience=2,
    verbose=1
)

# ==============================
# Train
# ==============================
history = model.fit(
    train_binary,
    steps_per_epoch=len(train_data),
    validation_data=val_binary,
    validation_steps=len(val_data),
    epochs=EPOCHS,
    callbacks=[checkpoint, earlystop, reduce_lr]
)

# ==============================
# Evaluate
# ==============================
test_loss, test_acc, test_prec, test_rec = model.evaluate(
    test_binary,
    steps=len(test_data)
)

print("\nTest Accuracy:", test_acc)

# ==============================
# Predictions
# ==============================
y_pred_prob = model.predict(test_binary, steps=len(test_data))
y_pred = (y_pred_prob > 0.5).astype(int).ravel()

# True labels conversion
y_true_multi = test_data.classes
y_true = (y_true_multi != benign_index).astype(int)

# ==============================
# Classification Report
# ==============================
report = classification_report(y_true, y_pred, output_dict=True)
report_df = pd.DataFrame(report).transpose()
report_df.to_csv(os.path.join(RESULTS_DIR, "classification_report.csv"))

print("\nClassification Report:\n")
print(classification_report(y_true, y_pred))

# ==============================
# Confusion Matrix
# ==============================
cm = confusion_matrix(y_true, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"))
plt.close()

# ==============================
# ROC Curve
# ==============================
fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
plt.plot([0, 1], [0, 1])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig(os.path.join(RESULTS_DIR, "roc_curve.png"))
plt.close()

print("\nAll results saved inside 'results/' folder ✅")
'''



'''
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

# ==============================
# Paths
# ==============================
BASE_DIR = "data_balanced"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
TEST_DIR  = os.path.join(BASE_DIR, "test")

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 15

# ==============================
# Data Generators
# ==============================
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

train_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training'
)

val_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation'
)

test_data = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

print("Class indices:", train_data.class_indices)

# ==============================
# Model
# ==============================
base_model = ResNet50(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base_model.trainable = False

x = GlobalAveragePooling2D()(base_model.output)
x = BatchNormalization()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
x = Dense(64, activation='relu')(x)
x = Dropout(0.3)(x)
output = Dense(1, activation='sigmoid')(x)

model = Model(base_model.input, output)

model.compile(
    optimizer=Adam(1e-4),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ==============================
# Callbacks
# ==============================
checkpoint = ModelCheckpoint(
    os.path.join(RESULTS_DIR, "best_model.h5"),
    save_best_only=True,
    monitor='val_loss'
)

earlystop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.3,
    patience=2
)

# ==============================
# Train
# ==============================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=[checkpoint, earlystop, reduce_lr]
)

# ==============================
# Evaluate
# ==============================
test_loss, test_acc = model.evaluate(test_data)
print("Test Accuracy:", test_acc)

# ==============================
# Predictions & Metrics
# ==============================
y_pred_prob = model.predict(test_data)
y_pred = (y_pred_prob > 0.5).astype(int).ravel()
y_true = test_data.classes

print(classification_report(y_true, y_pred))

cm = confusion_matrix(y_true, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"))
plt.close()

fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr)
plt.plot([0,1],[0,1])
plt.savefig(os.path.join(RESULTS_DIR, "roc_curve.png"))
plt.close()
'''





import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

# ==============================
# Paths
# ==============================
BASE_DIR = "data_balanced"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
TEST_DIR  = os.path.join(BASE_DIR, "test")

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ==============================
# Parameters
# ==============================
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 15

# ==============================
# Data Generators
# ==============================
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

train_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training'
)

val_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation'
)

test_data = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

print("Class indices:", train_data.class_indices)

# ==============================
# Model
# ==============================
base_model = ResNet50(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base_model.trainable = False

x = GlobalAveragePooling2D()(base_model.output)
x = BatchNormalization()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
x = Dense(64, activation='relu')(x)
x = Dropout(0.3)(x)
output = Dense(1, activation='sigmoid')(x)

model = Model(base_model.input, output)

model.compile(
    optimizer=Adam(1e-4),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ==============================
# Callbacks
# ==============================
checkpoint = ModelCheckpoint(
    os.path.join(RESULTS_DIR, "best_model.h5"),
    save_best_only=True,
    monitor='val_loss',
    verbose=1
)

earlystop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.3,
    patience=2,
    verbose=1
)

# ==============================
# Train
# ==============================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=[checkpoint, earlystop, reduce_lr]
)

# ==============================
# Save Training History
# ==============================
history_df = pd.DataFrame(history.history)
history_df.to_csv(os.path.join(RESULTS_DIR, "training_history.csv"), index=False)

# ==============================
# Evaluate
# ==============================
test_loss, test_acc = model.evaluate(test_data)
print("Test Accuracy:", test_acc)

# ==============================
# Predictions
# ==============================
y_pred_prob = model.predict(test_data)
y_pred = (y_pred_prob > 0.5).astype(int).ravel()
y_true = test_data.classes

# ==============================
# Classification Report
# ==============================
report = classification_report(y_true, y_pred, output_dict=True)
report_df = pd.DataFrame(report).transpose()
report_df.to_csv(os.path.join(RESULTS_DIR, "classification_report.csv"))

print("\nClassification Report:\n")
print(classification_report(y_true, y_pred))

# ==============================
# Extract Final Metrics
# ==============================
accuracy  = report['accuracy']
precision = report['weighted avg']['precision']
recall    = report['weighted avg']['recall']
f1        = report['weighted avg']['f1-score']

fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
roc_auc = auc(fpr, tpr)

metrics_dict = {
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-Score": f1,
    "ROC-AUC": roc_auc
}

metrics_df = pd.DataFrame([metrics_dict])
metrics_df.to_csv(os.path.join(RESULTS_DIR, "final_metrics.csv"), index=False)

print("\nMetrics saved to results/final_metrics.csv ✅")

# ==============================
# Confusion Matrix
# ==============================
cm = confusion_matrix(y_true, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"))
plt.close()

# ==============================
# ROC Curve
# ==============================
plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
plt.plot([0,1],[0,1])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig(os.path.join(RESULTS_DIR, "roc_curve.png"))
plt.close()

print("\nAll results saved inside 'results/' folder ✅")


