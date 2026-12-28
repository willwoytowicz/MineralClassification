import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Dropout, Flatten, Dense
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelBinarizer
from tqdm import tqdm



# DEFINITIONS AND GPU ACCELERATION
def focal_loss(gamma=2.0, alpha=0.25):
    def loss(y_true, y_pred):
        y_pred = K.clip(y_pred, K.epsilon(), 1.0 - K.epsilon())
        cross_entropy = -y_true * K.log(y_pred)
        weight = alpha * K.pow(1 - y_pred, gamma)
        loss = weight * cross_entropy
        return K.sum(loss, axis=1)
    return loss

checkpoint = ModelCheckpoint(
    filepath='best_model.weights.h5',
    monitor='val_accuracy',
    mode='max',
    save_best_only=True,
    save_weights_only=True,
    verbose=1)

kernel_reg_value = 1e-7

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
    
    x = Flatten()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.6)(x)
    
    output = Dense(num_classes, activation="softmax")(x)
    
    model = Model(inputs=image_input, outputs=output, name="cnn_branch")
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model



# LOAD AND PREPROCESS DATA
train_ds = tf.keras.utils.image_dataset_from_directory('src/imageclassificationdata')
print(train_ds.class_names)
data_dir = 'src/imageclassificationdata'
class_names = sorted(os.listdir(data_dir))
num_classes = len(class_names)

images = []
labels = []

for class_name in class_names:
    class_path = os.path.join(data_dir, class_name)
    if not os.path.isdir(class_path):
        continue
    for img_name in tqdm(os.listdir(class_path), desc=f"Loading {class_name}"):
        img_path = os.path.join(class_path, img_name)
        try:
            img = load_img(img_path, target_size=(128, 128))
            img_array = img_to_array(img) / 255.0
            images.append(img_array)
            labels.append(class_name)
        except:
            print(f"Skipping file: {img_path}")

images = np.array(images)
label_binarizer = LabelBinarizer()
labels_one_hot = label_binarizer.fit_transform(labels)

if num_classes == 2:
    labels_one_hot = np.column_stack((1 - labels_one_hot, labels_one_hot))

image_shape = (128, 128, 3)
X_train, X_test, y_train, y_test = train_test_split(images, labels_one_hot, test_size=0.3, stratify=labels_one_hot)
y_train_labels = np.argmax(y_train, axis=1)



# TRAIN AND TEST CNN
class_weights_array = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train_labels),
    y=y_train_labels)
class_weights = dict(enumerate(class_weights_array))
cnn_model = build_cnn(image_shape)
datagen = ImageDataGenerator(rotation_range=20, width_shift_range=0.2, height_shift_range=0.2, horizontal_flip=True)
datagen.fit(X_train)
cnn_model.fit(datagen.flow(X_train, y_train, batch_size=32), validation_data=(X_test, y_test), epochs=200, callbacks=[checkpoint], class_weight=class_weights)
cnn_model.load_weights('best_model.weights.h5')



# PREDICT
y_pred_probs = cnn_model.predict(X_test)
y_pred_labels = np.argmax(y_pred_probs, axis=1)
y_true_labels = np.argmax(y_test, axis=1)
final_accuracy = accuracy_score(y_true_labels, y_pred_labels)
print(f"Final test accuracy: {final_accuracy * 100:.2f}%")
cnn_model.export('mobilecnn')
converter = tf.lite.TFLiteConverter.from_saved_model('mobilecnn')
tflite_model = converter.convert()
with open('mobilemodel.tflite', 'wb') as f:
  f.write(tflite_model)