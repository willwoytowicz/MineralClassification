import tensorflow as tf
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input, Dropout, concatenate
from keras.models import Model
import os
import pandas as pd
import numpy as np
import cv2
from keras.preprocessing import image
from keras.preprocessing.image import img_to_array
from keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from keras.regularizers import l2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from tensorflow.keras.callbacks import ModelCheckpoint
from sklearn.utils.class_weight import compute_class_weight
import tensorflow.keras.backend as K
from matplotlib.colors import LinearSegmentedColormap

# CUSTOM LOSS FUNCTION
def focal_loss(gamma=2.0, alpha=0.25):
    def loss(y_true, y_pred):
        y_pred = K.clip(y_pred, K.epsilon(), 1.0 - K.epsilon())
        cross_entropy = -y_true * K.log(y_pred)
        weight = alpha * K.pow(1 - y_pred, gamma)
        loss = weight * cross_entropy
        return K.sum(loss, axis=1)
    return loss

# KERNEL REGULARIZATION VARIABLE
kernel_reg_value = 1e-7

# GPU ACCELERATION
physical_devices = tf.config.list_physical_devices('GPU')
print("Num GPUs Available: ", len(physical_devices))
for device in physical_devices:
    tf.config.experimental.set_memory_growth(device, True)
with tf.device('/GPU:0'):
    print("Using GPU for computation")

# BUILD CNN FOR IMAGE DATA PROCESSING
def build_cnn(input_shape):
    image_input = Input(shape=input_shape, name="image_input")
    
    x = Conv2D(32, (3, 3), activation="relu", kernel_regularizer=l2(kernel_reg_value), padding="same")(image_input)
    x = MaxPooling2D((2, 2))(x)
    x = Dropout(0.4)(x)

    x = Conv2D(64, (3, 3), activation="relu", kernel_regularizer=l2(kernel_reg_value), padding="same")(x)
    x = MaxPooling2D((2, 2))(x)
    x = Dropout(0.4)(x)

    x = Conv2D(128, (3, 3), activation="relu", kernel_regularizer=l2(kernel_reg_value), padding="same")(x)
    x = MaxPooling2D((2, 2))(x)
    x = Dropout(0.4)(x)
    
    x = Flatten()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.6)(x)
    
    output = Dense(num_classes, activation="softmax")(x)
    
    model = Model(inputs=image_input, outputs=output, name="cnn_branch")
    model.compile(optimizer='adam', loss=focal_loss(gamma=2.0, alpha=0.25), metrics=['accuracy'])
    return model

# NORMALIZE Y VALUES
def normalize_y(df):
    df.columns = df.columns.str.strip()
    df = df.map(lambda x: str(x).strip() if isinstance(x, str) else x)
    df["y"] = df["y"].apply(lambda x: str(x).rstrip('.'))
    df["y"] = pd.to_numeric(df["y"], errors='coerce')
    if df["y"].max() != 0:
        df["y"] = df["y"] / df["y"].max()
    return df

# NORMALIZE X AXIS
def pad_or_truncate(sequence, target_length):
    if len(sequence) < target_length:
        return np.pad(sequence, (0, target_length - len(sequence)), mode='constant')
    else:
        return sequence[:target_length]

# LOAD AND NORMALIZE DATA
image_shape = (128, 128, 3)
max_length = 0

BASE_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "mineral_classification_data")
IMAGE_DIR = os.path.join(BASE_DIR, "images")
RAMAN_DIR = os.path.join(BASE_DIR, "raman_spectra")
XRD_DIR = os.path.join(BASE_DIR, "xrd_spectra")

LABELS_FILE = os.path.join(BASE_DIR, "labels.csv")
labels_df = pd.read_csv(LABELS_FILE)
labels_dict = dict(zip(labels_df["sample_id"], labels_df["mineral_class"]))

for sample_id, mineral_class in labels_dict.items():
    raman_path = os.path.join(RAMAN_DIR, f"{sample_id}_raman.csv")
    if os.path.exists(raman_path):
        raman_df = pd.read_csv(raman_path, skipinitialspace=True)
        raman_df = normalize_y(raman_df)
        raman_values = raman_df["y"].values
        max_length = max(max_length, len(raman_values))
    
    xrd_path = os.path.join(XRD_DIR, f"{sample_id}_xrd.csv")
    if os.path.exists(xrd_path):
        xrd_df = pd.read_csv(xrd_path, skipinitialspace=True)
        xrd_df = normalize_y(xrd_df)
        xrd_values = xrd_df["y"].values
        max_length = max(max_length, len(xrd_values))

spectral_length = max_length

BASE_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "mineral_classification_data")
IMAGE_DIR = os.path.join(BASE_DIR, "images")
RAMAN_DIR = os.path.join(BASE_DIR, "raman_spectra")
XRD_DIR = os.path.join(BASE_DIR, "xrd_spectra")

LABELS_FILE = os.path.join(BASE_DIR, "labels.csv")
labels_df = pd.read_csv(LABELS_FILE)
labels_dict = dict(zip(labels_df["sample_id"], labels_df["mineral_class"]))

dataset = []
for sample_id, mineral_class in labels_dict.items():
    image_path = os.path.join(IMAGE_DIR, f"{sample_id}.jpg")
    if os.path.exists(image_path):
        image = cv2.imread(image_path)
        image = cv2.resize(image, (128, 128))
        image = img_to_array(image) / 255.0
    else:
        print(f"Warning: Missing image {image_path}")
        continue
    
    raman_path = os.path.join(RAMAN_DIR, f"{sample_id}_raman.csv")
    if os.path.exists(raman_path):
        raman_df = pd.read_csv(raman_path, skipinitialspace=True)
        raman_df = normalize_y(raman_df)
        raman_values = raman_df["y"].values
        raman_values = raman_values[~np.isnan(raman_values)]
        raman_values = pad_or_truncate(raman_values, spectral_length)
    else:
        print(f"Warning: Missing Raman data {raman_path}")
        continue

    xrd_path = os.path.join(XRD_DIR, f"{sample_id}_xrd.csv")
    if os.path.exists(xrd_path):
        xrd_df = pd.read_csv(xrd_path, skipinitialspace=True)
        xrd_df = normalize_y(xrd_df)
        xrd_values = xrd_df["y"].values
        xrd_values = xrd_values[~np.isnan(xrd_values)]
        xrd_values = pad_or_truncate(xrd_values, spectral_length)
    else:
        print(f"Warning: Missing XRD data {xrd_path}")
        continue

    dataset.append({
        "image": image,
        "raman": raman_values,
        "xrd": xrd_values,
        "label": mineral_class
    })

images = np.array([d["image"] for d in dataset])
raman_data = np.array([d["raman"] for d in dataset])
xrd_data = np.array([d["xrd"] for d in dataset])

labels = np.array([d["label"] for d in dataset])
label_encoder = LabelEncoder()
labels_int = label_encoder.fit_transform(labels)
num_classes = len(label_encoder.classes_)
labels_one_hot = to_categorical(labels_int, num_classes)

X_train_images, X_test_images, X_train_raman, X_test_raman, X_train_xrd, X_test_xrd, y_train, y_test = train_test_split(images, raman_data, xrd_data, labels_one_hot, test_size=0.25, stratify=labels_one_hot)

y_train_labels = np.argmax(y_train, axis=1)
class_weights_array = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train_labels),
    y=y_train_labels)
class_weights = dict(enumerate(class_weights_array))

# BUILD AND TRAIN CNN
cnn_model = build_cnn(image_shape)

datagen = ImageDataGenerator(rotation_range=20, width_shift_range=0.2, height_shift_range=0.2)
datagen.fit(X_train_images)

checkpoint_cnn = ModelCheckpoint(
    filepath='best_model.weights.h5',
    monitor='val_accuracy',
    mode='max',
    save_best_only=True,
    save_weights_only=True,
    verbose=1)
cnn_model.fit(datagen.flow(X_train_images, y_train, batch_size=32), validation_data=(X_test_images, y_test), epochs=300, callbacks=[checkpoint_cnn], class_weight=class_weights)
cnn_model.load_weights('best_model.weights.h5')

cnn_feature_extractor = Model(inputs=cnn_model.input, outputs=cnn_model.get_layer(index=-2).output)

X_train_cnn_feats = cnn_feature_extractor.predict(X_train_images)
X_test_cnn_feats = cnn_feature_extractor.predict(X_test_images)

# BUILD AND TRAIN RAMAN SVM
raman_train_flat = X_train_raman.reshape(len(X_train_raman), -1)
raman_test_flat = X_test_raman.reshape(len(X_test_raman), -1)

y_train_labels = np.argmax(y_train, axis=1)
y_test_labels = np.argmax(y_test, axis=1)

pca_raman = PCA(n_components=70)
raman_train_pca = pca_raman.fit_transform(raman_train_flat)
raman_test_pca = pca_raman.transform(raman_test_flat)

svm_raman = SVC(kernel='rbf', probability=True, random_state=42)
svm_raman.fit(raman_train_pca, y_train_labels)

svm_raman_train_scores = svm_raman.decision_function(raman_train_pca)
svm_raman_test_scores = svm_raman.decision_function(raman_test_pca)

# BUILD AND TRAIN XRD SVM
xrd_train_flat = X_train_xrd.reshape(len(X_train_xrd), -1)
xrd_test_flat = X_test_xrd.reshape(len(X_test_xrd), -1)

y_train_labels = np.argmax(y_train, axis=1)
y_test_labels = np.argmax(y_test, axis=1)

pca_xrd = PCA(n_components=30)
xrd_train_pca = pca_xrd.fit_transform(xrd_train_flat)
xrd_test_pca = pca_xrd.transform(xrd_test_flat)

svm_xrd = SVC(kernel='rbf', probability=True, random_state=42)
svm_xrd.fit(xrd_train_pca, y_train_labels)

svm_xrd_train_scores = svm_xrd.decision_function(xrd_train_pca)
svm_xrd_test_scores = svm_xrd.decision_function(xrd_test_pca)

# BUILD FUSION MODEL FOR FINAL CLASSIFICATION
image_input = Input(shape=(X_train_cnn_feats.shape[1],))
image_dense = Dense(128, activation='relu')(image_input)

raman_input = Input(shape=(svm_raman_train_scores.shape[1],))
raman_dense = Dense(64, activation='relu')(raman_input)

xrd_input = Input(shape=(svm_xrd_train_scores.shape[1],))
xrd_dense = Dense(64, activation='relu')(xrd_input)

fusion = concatenate([image_dense, raman_dense, xrd_dense])

fusion = Dense(64, activation='relu', kernel_regularizer=l2(kernel_reg_value))(fusion)
fusion = Dropout(0.6)(fusion)

fusion = Dense(32, activation='relu', kernel_regularizer=l2(kernel_reg_value))(fusion)
fusion = Dropout(0.3)(fusion)

output = Dense(num_classes, activation='softmax')(fusion)

checkpoint_fusion = ModelCheckpoint(
    filepath='best_fusion_model.weights.h5',
    monitor='val_accuracy',
    save_best_only=True,
    save_weights_only=True,
    verbose=1)
fusion_model = Model(inputs=[image_input, raman_input, xrd_input], outputs=output)
fusion_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
fusion_model.fit([X_train_cnn_feats, svm_raman_train_scores, svm_xrd_train_scores],
                  y_train,
                  validation_data=([X_test_cnn_feats, svm_raman_test_scores, svm_xrd_test_scores], y_test),
                  epochs=150,
                  batch_size=32,
                  callbacks=[checkpoint_fusion])
fusion_model.load_weights('best_fusion_model.weights.h5')

fusion_acc = fusion_model.evaluate([X_test_cnn_feats, svm_raman_test_scores, svm_xrd_test_scores], y_test, verbose=0)[1]

# CONFUSION MATRICES
custom_cmap = LinearSegmentedColormap.from_list("blue_orange", ["#FFFFFF", "#579AB9"])

y_pred_probs = fusion_model.predict([X_test_cnn_feats, svm_raman_test_scores, svm_xrd_test_scores])
y_true_labels = np.argmax(y_test, axis=1)
y_pred_labels = np.argmax(y_pred_probs, axis=1)
cm = confusion_matrix(y_true_labels, y_pred_labels)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap=custom_cmap,
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix - Ensemble Model')
plt.tight_layout()
plt.savefig("midlevelsvmFUSION.png")

y_pred_probs = cnn_model.predict(X_test_images)
y_pred_labels = np.argmax(y_pred_probs, axis=1)
cm = confusion_matrix(y_true_labels, y_pred_labels)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap=custom_cmap,
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix - CNN Model')
plt.tight_layout()
plt.savefig("midlevelsvmCNN.png")

y_pred_probs = svm_raman.predict(raman_test_pca)
y_pred_labels = y_pred_probs
cm = confusion_matrix(y_true_labels, y_pred_labels)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap=custom_cmap,
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix - SVM Raman Model')
plt.tight_layout()
plt.savefig("midlevelsvmRAMAN.png")

y_pred_probs = svm_xrd.predict(xrd_test_pca)
y_pred_labels = y_pred_probs
cm = confusion_matrix(y_true_labels, y_pred_labels)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap=custom_cmap,
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix - SVM XRD Model')
plt.tight_layout()
plt.savefig("midlevelsvmXRD.png")
