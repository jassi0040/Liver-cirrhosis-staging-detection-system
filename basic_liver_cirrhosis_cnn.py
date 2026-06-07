
import argparse
import glob
import io
import json
import os
import zipfile
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models, Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import seaborn as sns

STAGE_LABELS = ['F0', 'F1', 'F2', 'F3', 'F4']


class MultimodalLiverDataset:
    """Handles loading and preprocessing of multimodal liver imaging data."""

    def __init__(self, data_path: str, metadata_path: Optional[str] = None):
        self.data_path = data_path
        self.metadata_path = metadata_path
        self.modalities = ['CT', 'MRI', 'Ultrasound']
        self.volume_shape = None
        self.patients = []
        self.metadata = None

        if metadata_path:
            self._load_metadata()

    def _load_metadata(self):
        """Load patient metadata from CSV or JSON."""
        if self.metadata_path.endswith('.csv'):
            self.metadata = pd.read_csv(self.metadata_path)
        elif self.metadata_path.endswith('.json'):
            with open(self.metadata_path, 'r') as f:
                self.metadata = json.load(f)
        print(f"Loaded metadata for {len(self.metadata)} patients")

    def load_patient_data(self, patient_id: str, modalities: List[str] = None) -> Dict[str, np.ndarray]:
        """Load imaging data for a specific patient."""
        if modalities is None:
            modalities = self.modalities

        patient_data = {}
        for modality in modalities:
            filename = f"PAT_{patient_id}_{modality}.npy"
            filepath = os.path.join(self.data_path, filename)

            if os.path.exists(filepath):
                data = np.load(filepath)
                # Expand grayscale images/volumes to include channel dimension
                if data.ndim == 2:
                    data = data[..., np.newaxis]
                elif data.ndim == 3:
                    data = data[..., np.newaxis]

                if self.volume_shape is not None and data.shape != self.volume_shape:
                    print(f"Warning: {filename} shape {data.shape} != expected {self.volume_shape}")
                if data.dtype != np.float32:
                    data = data.astype(np.float32)
                if data.max() > 1.0:  # Assume not normalized
                    data = data / 255.0
                patient_data[modality.lower()] = data
            else:
                print(f"Warning: {filename} not found")

        return patient_data

    def load_all_patients(self, modalities: List[str] = None, max_patients: int = None, label_type: str = 'binary') -> Tuple[Dict, np.ndarray]:
        """Load all patient data and corresponding labels."""
        if modalities is None:
            modalities = self.modalities

        all_data = {mod.lower(): [] for mod in modalities}
        labels = []
        patient_ids = []

        # Find all patient files
        pattern = os.path.join(self.data_path, "PAT_*.npy")
        files = glob.glob(pattern)

        # Extract unique patient IDs
        patient_set = set()
        for file in files:
            filename = os.path.basename(file)
            if filename.startswith('PAT_') and filename.endswith('.npy'):
                patient_id = filename.split('_')[1]
                patient_set.add(patient_id)

        patients = sorted(list(patient_set))
        if max_patients:
            patients = patients[:max_patients]

        print(f"Loading data for {len(patients)} patients...")

        for patient_id in patients:
            patient_data = self.load_patient_data(patient_id, modalities)

            # Only include patients with all requested modalities
            if len(patient_data) == len(modalities):
                for mod in modalities:
                    all_data[mod].append(patient_data[mod])
                patient_ids.append(patient_id)

                # Get labels from metadata if available
                if self.metadata is not None:
                    patient_meta = self.metadata[self.metadata['patient_id'] == patient_id]
                    if not patient_meta.empty:
                        fibrosis_stage = patient_meta['fibrosis_stage'].iloc[0]
                        if label_type == 'stage':
                            stage_value = 0
                            if isinstance(fibrosis_stage, str) and fibrosis_stage.startswith('F'):
                                try:
                                    stage_value = min(max(int(fibrosis_stage[1:]), 0), len(STAGE_LABELS) - 1)
                                except ValueError:
                                    stage_value = 0
                            labels.append(stage_value)
                        else:
                            cirrhosis_label = 1 if fibrosis_stage == 'F4' else 0
                            labels.append(cirrhosis_label)
                    else:
                        labels.append(0)  # Default label
                else:
                    labels.append(0)  # Default label

        # Convert to numpy arrays
        for mod in modalities:
            all_data[mod] = np.array(all_data[mod])

        labels = np.array(labels)

        print(f"Loaded {len(labels)} complete patient cases")
        for mod in modalities:
            print(f"  {mod}: {all_data[mod].shape}")

        return all_data, labels

    def get_train_val_split(self, test_size: float = 0.2) -> Tuple[List, List]:
        """Get train/validation split based on metadata or random."""
        if self.metadata is not None and 'split' in self.metadata.columns:
            train_patients = self.metadata[self.metadata['split'] == 'train']['patient_id'].tolist()
            val_patients = self.metadata[self.metadata['split'] == 'validation']['patient_id'].tolist()
            return train_patients, val_patients
        else:
            # Random split
            patients = [f"{i:04d}" for i in range(len(self.patients))]
            train_pats, val_pats = train_test_split(patients, test_size=test_size, random_state=42)
            return train_pats, val_pats


class ModalitySpecificModel:
    """CNN model for individual imaging modalities."""

    def __init__(self, input_shape: Tuple[int, ...], name: str = "modality_model", num_classes: int = 1):
        self.input_shape = input_shape
        self.name = name
        self.num_classes = num_classes
        self.model = None

    def build_model(self) -> Model:
        """Build a CNN for volumetric or 2D image data."""
        inputs = layers.Input(shape=self.input_shape)
        spatial_dims = len(self.input_shape) - 1

        if spatial_dims == 2:
            conv = layers.Conv2D
            pool = layers.MaxPooling2D
            kernel = (3, 3)
            pool_size = (2, 2)
        elif spatial_dims == 3:
            conv = layers.Conv3D
            pool = layers.MaxPooling3D
            kernel = (3, 3, 3)
            pool_size = (2, 2, 2)
        else:
            raise ValueError(f"Unsupported input shape {self.input_shape}")

        x = conv(32, kernel, activation='relu', padding='same')(inputs)
        x = layers.BatchNormalization()(x)
        x = pool(pool_size)(x)
        x = layers.Dropout(0.25)(x)

        x = conv(64, kernel, activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = pool(pool_size)(x)
        x = layers.Dropout(0.25)(x)

        x = conv(128, kernel, activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = pool(pool_size)(x)
        x = layers.Dropout(0.25)(x)

        # Flatten and dense layers
        x = layers.Flatten()(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)

        # Output layer
        if self.num_classes == 1:
            outputs = layers.Dense(1, activation='sigmoid')(x)
            loss = 'binary_crossentropy'
            metrics = ['accuracy', tf.keras.metrics.AUC(name='auc')]
        else:
            outputs = layers.Dense(self.num_classes, activation='softmax')(x)
            loss = 'sparse_categorical_crossentropy'
            metrics = ['accuracy']

        self.model = Model(inputs=inputs, outputs=outputs, name=self.name)

        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
            loss=loss,
            metrics=metrics
        )

        return self.model


class MultimodalFusionModel:
    """Fusion model combining multiple imaging modalities."""

    def __init__(self, input_shapes: Dict[str, Tuple], fusion_type: str = "concat", num_classes: int = 1):
        self.input_shapes = input_shapes
        self.fusion_type = fusion_type  # 'concat', 'attention', 'cross_attention'
        self.num_classes = num_classes
        self.model = None
        self.modality_models = {}

    def build_fusion_model(self) -> Model:
        """Build multimodal fusion architecture."""
        inputs = {}
        features = []

        # Build modality-specific feature extractors
        for modality, shape in self.input_shapes.items():
            modality_input = layers.Input(shape=shape, name=f"{modality}_input")
            inputs[modality] = modality_input

            if len(shape) == 3:
                conv = layers.Conv2D
                pool = layers.MaxPooling2D
                kernel = (3, 3)
                pool_size = (2, 2)
            elif len(shape) == 4:
                conv = layers.Conv3D
                pool = layers.MaxPooling3D
                kernel = (3, 3, 3)
                pool_size = (2, 2, 2)
            else:
                raise ValueError(f"Unsupported input shape {shape}")

            # Feature extraction (shared across modalities)
            x = conv(32, kernel, activation='relu', padding='same')(modality_input)
            x = layers.BatchNormalization()(x)
            x = pool(pool_size)(x)

            x = conv(64, kernel, activation='relu', padding='same')(x)
            x = layers.BatchNormalization()(x)
            x = pool(pool_size)(x)

            x = conv(128, kernel, activation='relu', padding='same')(x)
            x = layers.BatchNormalization()(x)
            x = pool(pool_size)(x)

            x = layers.Flatten()(x)
            x = layers.Dense(128, activation='relu')(x)
            x = layers.BatchNormalization()(x)

            features.append(x)

        # Fusion mechanism
        if self.fusion_type == "concat":
            # Simple concatenation
            fused = layers.Concatenate()(features)
        elif self.fusion_type == "attention":
            # Multi-head attention fusion on flat features
            fused_features = layers.Concatenate()(features)
            fused_seq = layers.Lambda(lambda x: tf.expand_dims(x, axis=1))(fused_features)
            attention = layers.MultiHeadAttention(num_heads=8, key_dim=64)(fused_seq, fused_seq)
            attention = layers.Lambda(lambda x: tf.squeeze(x, axis=1))(attention)
            fused = layers.Add()([fused_features, attention])
        else:
            # Default to concatenation
            fused = layers.Concatenate()(features)

        # Classification head
        x = layers.Dense(256, activation='relu')(fused)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        outputs = layers.Dense(1, activation='sigmoid')(x)

        self.model = Model(inputs=list(inputs.values()), outputs=outputs, name="multimodal_fusion")

        if self.num_classes == 1:
            loss = 'binary_crossentropy'
            metrics = ['accuracy', tf.keras.metrics.AUC(name='auc')]
        else:
            loss = 'sparse_categorical_crossentropy'
            metrics = ['accuracy']

        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
            loss=loss,
            metrics=metrics
        )

        return self.model


def create_data_generator(data: Dict[str, np.ndarray], labels: np.ndarray, batch_size: int = 32):
    """Create data generator for multimodal training."""
    def generator():
        n_samples = len(labels)
        indices = np.arange(n_samples)

        while True:
            np.random.shuffle(indices)
            for i in range(0, n_samples, batch_size):
                batch_indices = indices[i:i + batch_size]
                batch_data = {mod: data[mod][batch_indices] for mod in data.keys()}
                batch_labels = labels[batch_indices]
                yield batch_data, batch_labels

    return generator()


def plot_training_history(history, save_path: str = None):
    """Plot training curves."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))

    # Accuracy
    ax1.plot(history.history['accuracy'], label='Train')
    ax1.plot(history.history['val_accuracy'], label='Validation')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()

    # Loss
    ax2.plot(history.history['loss'], label='Train')
    ax2.plot(history.history['val_loss'], label='Validation')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()

    # AUC
    if 'auc' in history.history:
        ax3.plot(history.history['auc'], label='Train')
        ax3.plot(history.history['val_auc'], label='Validation')
        ax3.set_title('Model AUC')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('AUC')
        ax3.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def load_input_image(image_path: str) -> np.ndarray:
    """Load an image file from .npy or standard image formats."""
    if image_path.lower().endswith('.npy'):
        image = np.load(image_path)
    elif image_path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
        image = np.array(Image.open(image_path).convert('L'), dtype=np.float32)
    else:
        raise ValueError(f"Unsupported image format: {image_path}")

    if image.ndim == 2:
        image = image[..., np.newaxis]
    elif image.ndim == 3 and image.shape[-1] not in (1, 3):
        image = image[..., np.newaxis]

    if image.dtype != np.float32:
        image = image.astype(np.float32)
    if image.max() > 1.0:
        image = image / 255.0

    return image


def prepare_prediction_inputs(image_paths: List[str], modalities: List[str]) -> Tuple[dict, List[str]]:
    """Prepare model inputs from image file paths for single or multimodal prediction."""
    inputs = {}
    assigned = {}
    candidates = list(image_paths)

    for modality in modalities:
        for path in candidates:
            if modality in os.path.basename(path).lower():
                assigned[modality] = path
                break

    if len(assigned) == len(modalities):
        for modality in modalities:
            inputs[modality] = load_input_image(assigned[modality])
        return inputs, modalities

    if len(image_paths) == len(modalities):
        for modality, path in zip(modalities, image_paths):
            inputs[modality] = load_input_image(path)
        return inputs, modalities

    raise ValueError("Unable to match images to modalities. Provide filenames containing 'ct', 'mri', or 'ultrasound', or pass exactly one image per modality.")


def interpret_prediction(prediction: np.ndarray, task: str):
    """Interpret model output as a label string."""
    if task == 'stage':
        if prediction.ndim == 1 or prediction.shape[-1] > 1:
            idx = int(np.argmax(prediction, axis=-1))
            return STAGE_LABELS[idx] if idx < len(STAGE_LABELS) else 'Not applicable'
        return 'Not applicable'
    else:
        score = float(prediction) if np.ndim(prediction) == 0 else float(prediction[0])
        return 'Cirrhosis' if score > 0.5 else 'No Cirrhosis'


def plot_confusion_matrix(y_true, y_pred, save_path: str = None, target_names: List[str] = None):
    """Plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    if target_names is None:
        target_names = ['No Cirrhosis', 'Cirrhosis']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names,
                yticklabels=target_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Multimodal Liver Cirrhosis Detection")
    parser.add_argument('--mode', choices=['train', 'predict', 'evaluate'],
                       default='train', help='Operation mode')
    parser.add_argument('--data-path', required=True,
                       help='Path to directory containing .npy files or ZIP archive')
    parser.add_argument('--metadata-path', help='Path to metadata CSV/JSON file')
    parser.add_argument('--modalities', nargs='+',
                       choices=['ct', 'mri', 'ultrasound'],
                       default=['ct', 'mri', 'ultrasound'],
                       help='Modalities to use')
    parser.add_argument('--model-type', choices=['single', 'multimodal'],
                       default='multimodal', help='Model type')
    parser.add_argument('--task', choices=['binary', 'stage'],
                       default='binary', help='Prediction task type')
    parser.add_argument('--fusion-type', choices=['concat', 'attention'],
                       default='concat', help='Fusion type for multimodal')
    parser.add_argument('--batch-size', type=int, default=8, help='Batch size')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--learning-rate', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--model-save-path', default='liver_cirrhosis_model.h5',
                       help='Path to save trained model')
    parser.add_argument('--images', nargs='+', help='Paths to images for prediction')
    parser.add_argument('--max-patients', type=int, help='Maximum number of patients to load')

    args = parser.parse_args()

    # Initialize dataset
    dataset = MultimodalLiverDataset(args.data_path, args.metadata_path)

    if args.mode == 'train':
        print("Loading training data...")
        data, labels = dataset.load_all_patients(args.modalities, args.max_patients, label_type=args.task)

        if len(labels) == 0:
            print("No labeled data found. Use unsupervised mode or provide metadata.")
            return

        print(f"Training on {len(labels)} samples")
        print(f"Class distribution: {np.bincount(labels)}")

        if args.model_type == 'single':
            # Train single-modality models
            num_classes = 1 if args.task == 'binary' else len(STAGE_LABELS)
            for modality in args.modalities:
                print(f"\nTraining {modality.upper()} model...")

                model = ModalitySpecificModel(
                    input_shape=data[modality].shape[1:],
                    name=f"{modality}_model",
                    num_classes=num_classes
                )
                model.build_model()

                # Split data
                X_train, X_val, y_train, y_val = train_test_split(
                    data[modality], labels, test_size=0.2, random_state=42, stratify=labels
                )

                callbacks = [
                    ModelCheckpoint(
                        f'liver_cirrhosis_{modality}.h5',
                        save_best_only=True,
                        monitor='val_auc' if args.task == 'binary' else 'val_accuracy',
                        mode='max'
                    ),
                    EarlyStopping(
                        monitor='val_loss',
                        patience=10,
                        restore_best_weights=True
                    ),
                    ReduceLROnPlateau(
                        monitor='val_loss',
                        factor=0.5,
                        patience=5,
                        min_lr=1e-6
                    )
                ]

                history = model.model.fit(
                    X_train, y_train,
                    validation_data=(X_val, y_val),
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    callbacks=callbacks
                )

                # Save training plots
                plot_training_history(history, f'training_history_{modality}.png')

                # Evaluate
                preds = model.model.predict(X_val)
                if args.task == 'binary':
                    y_pred = (preds > 0.5).astype(int).flatten()
                    target_names = ['No Cirrhosis', 'Cirrhosis']
                else:
                    y_pred = np.argmax(preds, axis=-1)
                    target_names = STAGE_LABELS

                print(f"\n{modality.upper()} Model Results:")
                print(classification_report(y_val, y_pred, target_names=target_names))

                plot_confusion_matrix(y_val, y_pred, f'confusion_matrix_{modality}.png', target_names=target_names)

        else:
            # Train multimodal fusion model
            print("\nTraining multimodal fusion model...")

            input_shapes = {mod: data[mod].shape[1:] for mod in args.modalities}
            num_classes = 1 if args.task == 'binary' else len(STAGE_LABELS)
            fusion_model = MultimodalFusionModel(input_shapes, args.fusion_type, num_classes=num_classes)
            fusion_model.build_fusion_model()
            fusion_model.model.summary()

            # Prepare data for multimodal training
            train_data = {}
            val_data = {}
            y_train_list, y_val_list = [], []

            for mod in args.modalities:
                X_train_mod, X_val_mod, y_train_mod, y_val_mod = train_test_split(
                    data[mod], labels, test_size=0.2, random_state=42, stratify=labels
                )
                train_data[f"{mod}_input"] = X_train_mod
                val_data[f"{mod}_input"] = X_val_mod
                if mod == args.modalities[0]:  # Labels are the same for all modalities
                    y_train_list = y_train_mod
                    y_val_list = y_val_mod

            callbacks = [
                ModelCheckpoint(
                    args.model_save_path,
                    save_best_only=True,
                    monitor='val_auc' if args.task == 'binary' else 'val_accuracy',
                    mode='max'
                ),
                EarlyStopping(
                    monitor='val_loss',
                    patience=10,
                    restore_best_weights=True
                ),
                ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=5,
                    min_lr=1e-6
                )
            ]

            history = fusion_model.model.fit(
                train_data, y_train_list,
                validation_data=(val_data, y_val_list),
                epochs=args.epochs,
                batch_size=args.batch_size,
                callbacks=callbacks
            )

            # Save training plots
            plot_training_history(history, 'training_history_multimodal.png')

            # Evaluate
            preds = fusion_model.model.predict(val_data)
            if args.task == 'binary':
                y_pred = (preds > 0.5).astype(int).flatten()
                target_names = ['No Cirrhosis', 'Cirrhosis']
            else:
                y_pred = np.argmax(preds, axis=-1)
                target_names = STAGE_LABELS

            print("\nMultimodal Model Results:")
            print(classification_report(y_val_list, y_pred, target_names=target_names))

            plot_confusion_matrix(y_val_list, y_pred, 'confusion_matrix_multimodal.png', target_names=target_names)

    elif args.mode == 'predict':
        if not args.images:
            print("Please provide image paths for prediction")
            return

        # Load trained model
        if not os.path.exists(args.model_save_path):
            print(f"Model not found: {args.model_save_path}")
            return

        model = tf.keras.models.load_model(args.model_save_path)

        try:
            input_data, input_modalities = prepare_prediction_inputs(args.images, args.modalities)
        except ValueError as ex:
            print(str(ex))
            return

        # Add batch dimension for each modality
        if args.model_type == 'single':
            modality = input_modalities[0]
            image = np.expand_dims(input_data[modality], axis=0)
            preds = model.predict(image)
            output = interpret_prediction(preds[0], args.task)
            print(f"{os.path.basename(args.images[0])}: {output}")
        else:
            batch_data = {f"{mod}_input": np.expand_dims(input_data[mod], axis=0) for mod in input_modalities}
            preds = model.predict(batch_data)
            output = interpret_prediction(preds[0], args.task)
            print(f"Multimodal prediction: {output}")

    elif args.mode == 'evaluate':
        print("Evaluation mode - implement cross-validation and comprehensive metrics")


if __name__ == "__main__":
    main()
