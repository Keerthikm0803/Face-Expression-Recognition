import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint

# Path to dataset
train_dir = "Dataset/train"
test_dir = "Dataset/test"

# Image size
img_size = (48, 48)

# 1. DATA AUGMENTATION
train_datagen = ImageDataGenerator(
    rescale=1.0/255,
    rotation_range=20,
    zoom_range=0.2,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1.0/255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    color_mode="grayscale",
    batch_size=32,
    class_mode="categorical"
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=img_size,
    color_mode="grayscale",
    batch_size=32,
    class_mode="categorical"
)

# Confirm number of classes detected (should be 7)
print("\nDetected Classes:", train_generator.class_indices)

# 2. CNN MODEL (PERFECT FOR 7 EXPRESSIONS)
model = Sequential([
    Conv2D(64, (3,3), activation='relu', input_shape=(48, 48, 1)),
    MaxPooling2D((2,2)),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D((2,2)),

    Conv2D(256, (3,3), activation='relu'),
    MaxPooling2D((2,2)),

    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.4),
    Dense(7, activation='softmax')   # 7 expressions ✔
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# Save best model
checkpoint = ModelCheckpoint(
    "best_facial_expression_model.h5",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max"
)

# 3. TRAIN MODEL
history = model.fit(
    train_generator,
    validation_data=test_generator,
    epochs=40,
    callbacks=[checkpoint]
)

# Save final model
model.save("facial_expression_model.h5")
print("\nTraining complete!")
print("Models saved:")
print(" - best_facial_expression_model.h5")
print(" - facial_expression_model.h5")
