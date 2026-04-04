# --------------------------------------------------------------------- IMPORTS

import os
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Prevent tensorflow imports from spitting out junk
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# Disable GPU recognition, force CPU use:
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import BatchNormalization, ReLU
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, f1_score

# Limit logging level of tensorflow
tf.get_logger().setLevel("ERROR")

# --------------------------------------------------------------------- DATASET

# Import, normalize and add a channel dimension
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = (x_train.astype("float32") / 255.0)[..., None]
x_test = (x_test.astype("float32") / 255.0)[..., None]

# Create TensorFlow datasets for efficient batch processing
test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test))
test_ds = test_ds.batch(64)

# ----------------------------------------------------- ENSEMBLE IMPLEMENTATION

def load_ensemble_models():
    paths = [os.path.join("models", f) for f in os.listdir("models")]
    print(f"\n[INFO] Loading {len(paths)} models...")
    
    loaded = []
    for path in paths:
        loaded.append(load_model(path))
    return loaded

def predict_ensemble(test_ds, ensemble_models):
    print("\n[INFO] Starting ensemble prediction...")
    all_predictions = []
    
    for x_batch, y_batch in test_ds:
        batch_probabilities = []
        
        for model in ensemble_models:
            logits = model(x_batch, training=False)
            probabilities = tf.nn.softmax(logits)
            batch_probabilities.append(probabilities.numpy())
        
        stacked_probs = np.stack(batch_probabilities, axis=0)
        average_probabilities = np.mean(stacked_probs, axis=0)
        batch_predictions = np.argmax(average_probabilities, axis=1)
        all_predictions.append(batch_predictions)

    final_predictions = np.concatenate(all_predictions)
    return final_predictions.astype(np.uint8)

# ------------------------------------------------------ EVALUATION AND DISPLAY

def evaluate_metrics(y_true, y_pred):
    print("=======================================================")
    print("           ENSEMBLE PERFORMANCE METRICS")
    print("=======================================================")
    
    # 1. Accuracy
    accuracy = accuracy_score(y_true, y_pred)
    print(f"✅ Overall Accuracy: {accuracy:.4f}")
    
    # 2. Recall (Macro average is generally best for multi-class)
    recall = recall_score(y_true, y_pred, average='macro')
    print(f"✅ Macro Recall: {recall:.4f}")
    
    # 3. F1 Score (Macro average)
    f1 = f1_score(y_true, y_pred, average='macro')
    print(f"✅ Macro F1 Score: {f1:.4f}")
    
    # 4. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=np.arange(10), yticklabels=np.arange(10))
    plt.title('Confusion Matrix (Ensemble)')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.show()


# -------------------------------------------------------------- MAIN EXECUTION

if __name__ == "__main__":
    ensemble_models = load_ensemble_models()
    ensemble_predictions = predict_ensemble(test_ds, ensemble_models)
    evaluate_metrics(y_test, ensemble_predictions)