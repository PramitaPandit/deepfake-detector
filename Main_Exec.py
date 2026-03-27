import os
import cv2
import numpy as np
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, auc
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Dense, Flatten, LSTM, TimeDistributed, Input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import time
import pickle

#from google.colab import drive
#from google.colab import files

#drive.mount('/content/drive', force_remount=True)

def parse_video_labels(txt_file, base_dir):
    """
    Parse the list of testing videos to extract labels and video paths.

    Args:
        txt_file (str): Path to the .txt file.
        base_dir (str): Base directory of the dataset containing video folders.

    Returns:
        list of tuples: Each tuple contains (video_path, label).
    """
    video_labels = []
    with open(txt_file, 'r') as file:
        for line in file:
            label, relative_path = line.strip().split()
            video_path = os.path.join(base_dir, relative_path)
            video_labels.append((video_path, int(label)))
    return video_labels

def extract_and_organize_frames(video_labels, output_base_dir, frame_size=(224, 224), frames_per_video=40):
    """
    Extract frames from videos and organize them into directories based on labels.

    Args:
        video_labels (list): List of tuples containing (video_path, label).
        output_base_dir (str): Base directory to save extracted frames.
        frame_size (tuple): Desired size for the output frames (width, height).
        frames_per_video (int): Number of frames to extract per video.

    Returns:
        None
    """
    os.makedirs(output_base_dir, exist_ok=True)

    for video_path, label in video_labels:
        label_dir = os.path.join(output_base_dir, 'real' if label == 1 else 'fake')
        os.makedirs(label_dir, exist_ok=True)
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        video_frame_dir = os.path.join(label_dir, video_name)
        os.makedirs(video_frame_dir, exist_ok=True)

        cap = cv2.VideoCapture(video_path)
        frame_count = 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_interval = max(1, total_frames // frames_per_video)

        while frame_count < frames_per_video:
            frame_pos = frame_count * frame_interval
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_pos)
            ret, frame = cap.read()
            if not ret:
                break
            resized_frame = cv2.resize(frame, frame_size)
            frame_path = os.path.join(video_frame_dir, f"frame_{frame_count:04d}.jpg")
            cv2.imwrite(frame_path, resized_frame)
            frame_count += 1

        cap.release()
    print(f"Frames extracted and organized in {output_base_dir}")
import shutil
from sklearn.model_selection import train_test_split

def split_dataset(base_dir, output_base_dir, train_size=0.8, val_size=0.1):
    """
    Split the dataset into train, validation, and test sets.

    Args:
        base_dir (str): Directory containing 'real' and 'fake' subdirectories with video frames.
        output_base_dir (str): Base directory to save the splits.
        train_size (float): Proportion of training data.
        val_size (float): Proportion of validation data.

    Returns:
        None
    """
    categories = ['real', 'fake']
    os.makedirs(output_base_dir, exist_ok=True)

    for category in categories:
        category_path = os.path.join(base_dir, category)
        videos = os.listdir(category_path)
        train_videos, temp_videos = train_test_split(videos, train_size=train_size, random_state=42)
        val_videos, test_videos = train_test_split(temp_videos, train_size=val_size / (1 - train_size), random_state=42)

        for split, split_videos in zip(['train', 'validation', 'test'], [train_videos, val_videos, test_videos]):
            split_dir = os.path.join(output_base_dir, split, category)
            os.makedirs(split_dir, exist_ok=True)
            for video in split_videos:
                video_path = os.path.join(category_path, video)
                shutil.copytree(video_path, os.path.join(split_dir, video))
    print(f"Dataset split into train/validation/test in {output_base_dir}")


# Step 1: Dataset Upload and Preprocessing
import os
import cv2

def extract_frames(video_path, output_dir, frame_size=(224, 224)):
    """
    Extract frames from a video file and save them as images in the specified directory.

    Args:
        video_path (str): Path to the input video file.
        output_dir (str): Directory where extracted frames will be saved.
        frame_size (tuple): Desired size for the output frames (width, height).

    Returns:
        None
    """
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Attempt to open video file
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Unable to open video file {video_path}")
        return

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break  # Stop if no more frames are available

        # Resize and save the frame
        resized_frame = cv2.resize(frame, frame_size)
        frame_path = os.path.join(output_dir, f"frame_{frame_count:04d}.jpg")
        cv2.imwrite(frame_path, resized_frame)
        frame_count += 1

    cap.release()
    print(f"Extracted {frame_count} frames to {output_dir}")

# Step 2: Load Dataset

import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def prepare_data_generators(base_dir, target_size=(224, 224), batch_size=32):
    """
    Prepares data generators for training, validation, and testing datasets.

    Args:
        base_dir (str): Base directory containing 'train', 'validation', and 'test' subdirectories.
        target_size (tuple): Target size for resizing images (width, height).
        batch_size (int): Number of samples per batch.

    Returns:
        tuple: train_generator, val_generator, test_generator
    """
    train_dir = os.path.join(base_dir, 'train')
    val_dir = os.path.join(base_dir, 'validation')
    test_dir = os.path.join(base_dir, 'test')

    # Check directories exist
    for dir_path in [train_dir, val_dir, test_dir]:
        if not os.path.exists(dir_path):
            raise FileNotFoundError(f"Directory {dir_path} does not exist.")

    # Initialize data augmentation and preprocessing
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        horizontal_flip=True
    )
    val_test_datagen = ImageDataGenerator(rescale=1./255)

    # Create data generators
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True
    )
    val_generator = val_test_datagen.flow_from_directory(
        val_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )
    test_generator = val_test_datagen.flow_from_directory(
        test_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )

    # Log dataset details
    print(f"Train samples: {train_generator.samples}")
    print(f"Validation samples: {val_generator.samples}")
    print(f"Test samples: {test_generator.samples}")

    return train_generator, val_generator, test_generator

# Step 3: CNN Model Build

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.regularizers import l2

def build_cnn_model(input_shape=(224, 224, 3), num_classes=2):
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
    x = Flatten()(base_model.output)
    x = Dense(128, activation='relu', kernel_regularizer=l2(0.01))(x)
    #x = Dropout(0.5)(x)  # Add dropout layer
    output = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs=base_model.input, outputs=output)
    for layer in base_model.layers:
        layer.trainable = False
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# Step 4: Train CNN Model
def train_cnn(train_generator, val_generator, epochs=2):
    cnn_model = build_cnn_model()
    cnn_model.fit(train_generator, validation_data=val_generator, epochs=epochs)
    return cnn_model

# Step 5: Extract Features from CNN

from tensorflow.keras.utils import to_categorical

def extract_features(generator, model, sequence_length=10):
    """
    Extract features from a generator using the CNN model.

    Args:
        generator: The data generator (e.g., ImageDataGenerator).
        model: Pre-trained CNN model for feature extraction.
        sequence_length: Number of consecutive frames in each sequence.

    Returns:
        features: Extracted features of shape (num_sequences, sequence_length, feature_size).
        labels: Corresponding labels for each sequence.
    """
    features, labels = [], []
    total_samples = generator.samples  # Total number of images
    processed_samples = 0  # Counter for processed images

    for batch_images, batch_labels in generator:
        batch_features = model.predict(batch_images)

        # Process batch into sequences
        for i in range(0, len(batch_features) - sequence_length + 1, sequence_length):
            # Append a sequence of features
            features.append(batch_features[i:i + sequence_length])
            # Use the label of the first image in the sequence
            labels.append(batch_labels[i])
            processed_samples += sequence_length

            # Stop if we've processed all samples
            if processed_samples >= total_samples:
                break

        if processed_samples >= total_samples:
            break

    # Convert lists to numpy arrays
    features = np.array(features)
    labels = np.array(labels)

    print(f"Extracted feature shape: {features.shape}")
    print(f"Extracted labels shape: {labels.shape}")
    
    return features, labels

# Step 6: LSTM Model Build

from tensorflow.keras.layers import Dropout

def build_lstm_model(input_shape, num_classes=2):
    """
    Build an LSTM model for sequence classification.

    Args:
        input_shape: Tuple representing (sequence_length, feature_dimension).
        num_classes: Number of output classes.

    Returns:
        Compiled LSTM model.
    """
    model = Sequential([
        Input(shape=input_shape),
        LSTM(64, return_sequences=True),
        LSTM(64),
        Dense(128, activation='relu'),
        Dropout(0.5),  # Added dropout to reduce overfitting
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# Step 7: Train LSTM Model

def train_lstm(train_features, train_labels, val_features, val_labels, epochs=5):
    """
    Train an LSTM model on the given features and labels.

    Args:
        train_features: Numpy array of shape (num_samples, sequence_length, feature_dim).
        train_labels: One-hot encoded labels for training data.
        val_features: Validation features of the same shape as train_features.
        val_labels: One-hot encoded labels for validation data.
        epochs: Number of training epochs.

    Returns:
        Trained LSTM model.
    """
    input_shape = (train_features.shape[1], train_features.shape[2])  # Sequence length, feature dimension
    print("LSTM input shape:", input_shape)

    lstm_model = build_lstm_model(input_shape=input_shape, num_classes=train_labels.shape[1])

    history = lstm_model.fit(
        train_features,
        train_labels,
        validation_data=(val_features, val_labels),
        epochs=epochs
    )
    return lstm_model, history

# Step 8: Hybrid Model Build

def build_hybrid_model(cnn, num_classes=2):
    """
    Build a hybrid model combining CNN features with LSTM for classification.

    Args:
        cnn: Pre-trained CNN model for feature extraction.
        num_classes: Number of output classes.

    Returns:
        Compiled hybrid model.
    """
    cnn.trainable = False  # Freeze CNN layers during training

    # Assuming extracted features have shape (None, sequence_length, feature_dim)
    inputs = Input(shape=(None, cnn.output_shape[-1]))  # (sequence_length, feature_dim)
    lstm = LSTM(64, return_sequences=True)(inputs)
    lstm = LSTM(64)(lstm)
    dense = Dense(128, activation='relu')(lstm)
    outputs = Dense(num_classes, activation='softmax')(dense)

    model = Model(inputs, outputs)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# Step 9: Train Hybrid Model

from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

def train_hybrid(hybrid_model, train_features, train_labels, val_features, val_labels, epochs=5):
    """
    Train the hybrid model on the given features and labels.

    Args:
        hybrid_model: Prebuilt hybrid model.
        train_features: Features for training (e.g., extracted from CNN).
        train_labels: Labels corresponding to training features.
        val_features: Features for validation.
        val_labels: Labels corresponding to validation features.
        epochs: Number of epochs for training.
    """
    # Compile the model with a lower learning rate
    hybrid_model.compile(optimizer=Adam(learning_rate=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])

    # Add EarlyStopping callback
    early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

    # Train the model and capture history
    history = hybrid_model.fit(train_features, train_labels, validation_data=(val_features, val_labels), epochs=epochs, callbacks=[early_stopping])

    # Save Training and Validation Loss Plot
        # Plot Training and Validation Loss
    plt.figure(figsize=(8, 6))
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    save_path_loss = "/Users/pramitapandit/Desktop/deepfake-detector 3/loss_plot.png"
    plt.savefig(save_path_loss)  # Save the plot to a file
    print(f"Training and Validation Loss plot saved to {save_path_loss}")

# Save Training and Validation Accuracy Plot
    # Plot Training and Validation Accuracy
    plt.figure(figsize=(8, 6))
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    save_path_accuracy = "/Users/pramitapandit/Desktop/deepfake-detector 3/accuracy_plot.png"
    plt.savefig(save_path_accuracy)  # Save the plot to a file
    print(f"Training and Validation Accuracy plot saved to {save_path_accuracy}")

    return hybrid_model

# Step 10: Evaluate Model

def evaluate_model(model, test_generator, cnn_model, sequence_length=10):
    print("Extracting features for test set...")
    test_features, test_labels = extract_features(test_generator, cnn_model, sequence_length)

    # Ensure shapes are correct
    print(f"Test features shape: {test_features.shape}")
    print(f"Test labels shape: {test_labels.shape}")

    # Predict on extracted features
    y_pred = model.predict(test_features)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = np.argmax(test_labels, axis=1)

    # Classification Report
    print("Classification Report:")
    print(classification_report(y_true, y_pred_classes))

    # AUC-ROC
    fpr, tpr, _ = roc_curve(y_true, y_pred[:, 1])
    roc_auc = auc(fpr, tpr)
    print(f"AUC-ROC: {roc_auc}")

    # Plot ROC Curve
    plt.figure()
    plt.plot(fpr, tpr, color="blue", lw=2, label=f"ROC Curve (area = {roc_auc:.2f})")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic")
    plt.legend(loc="lower right")
    save_path_ROC = "/Users/pramitapandit/Desktop/deepfake-detector 3/ROC_plot.png"
    plt.savefig(save_path_ROC)  # Save the plot to a file
    print(f"Training and Validation Accuracy plot saved to {save_path_ROC}")
    plt.show()

# Step 11: Main Execution

# Function: predict_on_video
def predict_on_video(video_path, cnn_model, hybrid_model, sequence_length=10):
    """
    Predict whether a video is real or fake using the hybrid model.

    Args:
        video_path (str): Path to the uploaded video file.
        cnn_model (Model): Pre-trained CNN model for feature extraction.
        hybrid_model (Model): Pre-trained hybrid model (CNN + LSTM).
        sequence_length (int): Number of frames per sequence.

    Returns:
        str: "Real" or "Fake" based on the prediction.
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (224, 224))  # Resize to CNN input size
        frame = frame / 255.0  # Normalize pixel values
        frames.append(frame)
    cap.release()

    if len(frames) < sequence_length:
        return "Error: Not enough frames in the video for prediction.", 0.0

    # Convert frames to a NumPy array
    frames = np.array(frames)
    print(f"Frames shape: {frames.shape}")

    # Extract CNN features
    cnn_features = cnn_model.predict(frames, batch_size=32)
    print(f"CNN features shape: {cnn_features.shape}")

    # Create sequences for the LSTM
    sequences = []
    for i in range(0, len(cnn_features) - sequence_length + 1, sequence_length):
        sequences.append(cnn_features[i:i + sequence_length])
    sequences = np.array(sequences)
    print(f"Sequences shape: {sequences.shape}")

    # Predict using the hybrid model
    predictions = hybrid_model.predict(sequences)
    avg_prediction = np.mean(predictions, axis=0)  # Average predictions across sequences
    print(f"Prediction probabilities: {avg_prediction}")

    predicted_class = np.argmax(avg_prediction)
    confidence_score = avg_prediction[predicted_class] * 100  # Confidence as a percentage

    return ("Fake" if predicted_class == 1 else "Real", confidence_score)

# Main function: main()

def main():
    #base_dir = "/Users/pramitapandit/Downloads/1000_videos"
    base_dir = "/Users/pramitapandit/Downloads/Celeb-DF-v2"
    txt_file = "/Users/pramitapandit/Downloads/Celeb-DF-v2/List_of_testing_videos.txt"
    output_frames_dir = "/Users/pramitapandit/Downloads/Celeb-DF-v2/extracted_frames"
    split_output_dir = "/Users/pramitapandit/Downloads/Celeb-DF-v2/dataset_split"

    # Step 1: Parse video labels
    video_labels = parse_video_labels(txt_file, base_dir)

    # Step 2: Extract and organize frames
    extract_and_organize_frames(video_labels, output_frames_dir)

    # Step 3: Split dataset
    split_dataset(output_frames_dir, split_output_dir)

    # Step 4: Prepare data generators
    train_generator, val_generator, test_generator = prepare_data_generators(split_output_dir)

    #train_generator, val_generator, test_generator = prepare_data_generators(base_dir)

    print("Class distribution in training dataset:")
    print(train_generator.class_indices)
    print(f"Training samples: {train_generator.samples}")
    print(f"Validation samples: {val_generator.samples}")
    print(f"Test samples: {test_generator.samples}")

    # Step 1: Train CNN Model
    cnn_model = train_cnn(train_generator, val_generator)
    
    # Save the trained CNN model
    cnn_model_save_path = "/Users/pramitapandit/Desktop/deepfake-detector 3/cnn_model.h5"
    print(f"Saving the CNN model to {cnn_model_save_path}...")
    cnn_model.save(cnn_model_save_path)
    print(f"CNN model saved as {cnn_model_save_path}")

    # Step 2: Feature Extraction
    train_features, train_labels = extract_features(train_generator, cnn_model)
    val_features, val_labels = extract_features(val_generator, cnn_model)

    # Step 3: Train LSTM Model
    lstm_model, _ = train_lstm(train_features, train_labels, val_features, val_labels, epochs=5)

    # Step 4: Build and Train Hybrid Model
    hybrid_model = build_hybrid_model(cnn_model)
    train_hybrid(hybrid_model, train_features, train_labels, val_features, val_labels, epochs=5)

    # Save the Hybrid Model
    hybrid_model_save_path = "/Users/pramitapandit/Desktop/deepfake-detector 3/hybrid_model.h5"
    print(f"Saving the hybrid model to {hybrid_model_save_path}...")
    hybrid_model.save(hybrid_model_save_path)
    print(f"Hybrid model saved as {hybrid_model_save_path}")

    # Step 5: Evaluate the Hybrid Model
    evaluate_model(hybrid_model, test_generator, cnn_model, sequence_length=10)

    # Step 6: Predict on a single video
    video_path1 = "/Users/pramitapandit/Downloads/test_video1.mp4"  # Update with your video path
    result, confidence = predict_on_video(video_path1, cnn_model, hybrid_model, sequence_length=10)
    print(f"The video is predicted to be: {result} with confidence {confidence:.2f}%")

    video_path2 = "/Users/pramitapandit/Downloads/test_video2.mp4"  # Update with your video path
    result, confidence = predict_on_video(video_path2, cnn_model, hybrid_model, sequence_length=10)
    print(f"The video is predicted to be: {result} with confidence {confidence:.2f}%")


if __name__ == "__main__":
    main()