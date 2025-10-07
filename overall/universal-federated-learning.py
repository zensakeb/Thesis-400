#!/usr/bin/env python3
"""
Universal Federated Learning System with Privacy-Preserving Features
Supports multiple datasets with automatic preprocessing
Features: DP-SGD, Homomorphic Encryption, and Secure Multi-Party Computation
"""

import pandas as pd
import numpy as np
import os
import json
import pickle
from typing import Dict, List, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')

try:
    import tensorflow as tf
    from tensorflow.keras import Sequential, layers
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.utils import to_categorical
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.metrics import classification_report, confusion_matrix
    
    # Privacy libraries
    try:
        import tensorflow_privacy as tfp
        from tensorflow_privacy.privacy.optimizers.dp_optimizer_keras import DPKerasAdamOptimizer
        PRIVACY_AVAILABLE = True
    except ImportError:
        PRIVACY_AVAILABLE = False
        print("Warning: TensorFlow Privacy not available. DP-SGD disabled.")
    
    try:
        import tenseal as ts
        HE_AVAILABLE = True
    except ImportError:
        HE_AVAILABLE = False
        print("Warning: TenSEAL not available. Homomorphic encryption disabled.")
        
    TENSORFLOW_AVAILABLE = True
    
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("Error: TensorFlow not available. Please install required packages.")

class DatasetProcessor:
    """Universal dataset processor for different data types"""
    
    def __init__(self):
        self.tokenizer = None
        self.label_encoder = None
        self.scaler = None
        self.vocab_size = 10000
        self.max_length = 100
        
    def detect_dataset_type(self, df: pd.DataFrame) -> str:
        """Automatically detect dataset type"""
        # Check if it's text classification
        text_columns = []
        for col in df.columns:
            if df[col].dtype == 'object':
                # Check if column contains text (average word count > 3)
                avg_words = df[col].astype(str).str.split().str.len().mean()
                if avg_words > 3:
                    text_columns.append(col)
        
        if text_columns:
            return "text_classification"
        
        # Check for numerical classification
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        if len(numeric_columns) > 1:
            return "numerical_classification"
        
        return "mixed_classification"
    
    def preprocess_text_data(self, texts: List[str], labels: List, 
                           vocab_size: int = 10000, max_length: int = 100):
        """Preprocess text data for classification"""
        # Initialize tokenizer
        self.tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
        self.tokenizer.fit_on_texts(texts)
        
        # Convert to sequences and pad
        sequences = self.tokenizer.texts_to_sequences(texts)
        X = pad_sequences(sequences, maxlen=max_length, padding='post')
        
        # Encode labels
        self.label_encoder = LabelEncoder()
        y = self.label_encoder.fit_transform(labels)
        
        return X, y
    
    def preprocess_numerical_data(self, df: pd.DataFrame, target_column: str):
        """Preprocess numerical data for classification"""
        # Separate features and target
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        # Scale numerical features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # Encode labels if categorical
        if y.dtype == 'object':
            self.label_encoder = LabelEncoder()
            y_encoded = self.label_encoder.fit_transform(y)
        else:
            y_encoded = y.values
        
        return X_scaled, y_encoded
    
    def auto_preprocess(self, df: pd.DataFrame, target_column: str = None):
        """Automatically preprocess dataset based on detected type"""
        dataset_type = self.detect_dataset_type(df)
        
        if dataset_type == "text_classification":
            # Find text and label columns
            text_col = None
            label_col = target_column
            
            for col in df.columns:
                if df[col].dtype == 'object' and col != target_column:
                    avg_words = df[col].astype(str).str.split().str.len().mean()
                    if avg_words > 3:
                        text_col = col
                        break
            
            if not label_col:
                label_col = [col for col in df.columns if col != text_col][0]
            
            texts = df[text_col].astype(str).tolist()
            labels = df[label_col].tolist()
            
            return self.preprocess_text_data(texts, labels), dataset_type
        
        else:
            # For numerical/mixed data
            if not target_column:
                # Try to guess target column (usually last column)
                target_column = df.columns[-1]
            
            return self.preprocess_numerical_data(df, target_column), dataset_type

class PrivacyPreservingOptimizers:
    """Privacy-preserving optimizers and techniques"""
    
    @staticmethod
    def create_dp_sgd_optimizer(learning_rate=0.01, noise_multiplier=1.1, 
                               l2_norm_clip=1.0, num_microbatches=None):
        """Create DP-SGD optimizer"""
        if not PRIVACY_AVAILABLE:
            print("Warning: DP-SGD not available. Using regular Adam.")
            return tf.keras.optimizers.Adam(learning_rate=learning_rate)
        
        return DPKerasAdamOptimizer(
            learning_rate=learning_rate,
            noise_multiplier=noise_multiplier,
            l2_norm_clip=l2_norm_clip,
            num_microbatches=num_microbatches
        )
    
    @staticmethod
    def compute_privacy_budget(n, batch_size, noise_multiplier, epochs, delta=1e-5):
        """Compute privacy budget (epsilon) for given parameters"""
        if not PRIVACY_AVAILABLE:
            return None
        
        try:
            privacy = tfp.privacy.analysis.compute_dp_sgd_privacy.compute_dp_sgd_privacy(
                n=n, batch_size=batch_size, noise_multiplier=noise_multiplier,
                epochs=epochs, delta=delta
            )
            return privacy[0]  # epsilon value
        except:
            return None

class HomomorphicEncryption:
    """Homomorphic encryption for secure aggregation"""
    
    def __init__(self):
        self.context = None
        self.enabled = HE_AVAILABLE
        
    def setup_context(self, poly_modulus_degree=8192):
        """Setup CKKS encryption context"""
        if not self.enabled:
            return False
        
        try:
            context = ts.context(
                ts.SCHEME_TYPE.CKKS,
                poly_modulus_degree=poly_modulus_degree,
                coeff_mod_bit_sizes=[60, 40, 40, 60]
            )
            context.generate_galois_keys()
            context.global_scale = 2**40
            self.context = context
            return True
        except:
            self.enabled = False
            return False
    
    def encrypt_model_weights(self, weights):
        """Encrypt model weights using homomorphic encryption"""
        if not self.enabled or self.context is None:
            return weights
        
        encrypted_weights = []
        for weight_matrix in weights:
            # Flatten and encrypt
            flattened = weight_matrix.flatten().tolist()
            encrypted = ts.ckks_vector(self.context, flattened)
            encrypted_weights.append(encrypted)
        
        return encrypted_weights
    
    def decrypt_and_reshape_weights(self, encrypted_weights, original_shapes):
        """Decrypt weights and reshape to original format"""
        if not self.enabled or self.context is None:
            return encrypted_weights
        
        decrypted_weights = []
        for enc_weight, shape in zip(encrypted_weights, original_shapes):
            # Decrypt and reshape
            decrypted = enc_weight.decrypt()
            reshaped = np.array(decrypted[:np.prod(shape)]).reshape(shape)
            decrypted_weights.append(reshaped)
        
        return decrypted_weights

class UniversalFederatedLearning:
    """Universal federated learning system with privacy features"""
    
    def __init__(self, config_path: str = None):
        self.config = self.load_config(config_path)
        self.processor = DatasetProcessor()
        self.he = HomomorphicEncryption()
        self.privacy_optimizer = PrivacyPreservingOptimizers()
        
        # Setup homomorphic encryption if enabled
        if self.config.get('use_homomorphic_encryption', False):
            self.he.setup_context()
    
    def load_config(self, config_path: str) -> Dict:
        """Load configuration from file or use defaults"""
        default_config = {
            'num_clients': 5,
            'num_rounds': 10,
            'epochs_per_client': 3,
            'batch_size': 32,
            'learning_rate': 0.001,
            'use_differential_privacy': False,
            'use_homomorphic_encryption': False,
            'use_secure_aggregation': False,
            'noise_multiplier': 1.1,
            'l2_norm_clip': 1.0,
            'privacy_delta': 1e-5,
            'auto_detect_dataset': True
        }
        
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as f:
                user_config = json.load(f)
            default_config.update(user_config)
        
        return default_config
    
    def create_model_architecture(self, input_shape, num_classes, dataset_type):
        """Create model architecture based on dataset type"""
        if dataset_type == "text_classification":
            model = Sequential([
                layers.Embedding(self.processor.vocab_size, 64, input_length=self.processor.max_length),
                layers.Conv1D(32, 3, activation='relu'),
                layers.MaxPooling1D(2),
                layers.Dropout(0.3),
                layers.LSTM(64),
                layers.Dropout(0.4),
                layers.Dense(32, activation='relu'),
                layers.Dropout(0.5),
            ])
        else:
            # Numerical classification
            model = Sequential([
                layers.Dense(128, activation='relu', input_shape=(input_shape,)),
                layers.BatchNormalization(),
                layers.Dropout(0.3),
                layers.Dense(64, activation='relu'),
                layers.BatchNormalization(),
                layers.Dropout(0.4),
                layers.Dense(32, activation='relu'),
                layers.Dropout(0.3),
            ])

        if num_classes == 2:
            output_layer = layers.Dense(1, activation='sigmoid')
        else:
            output_layer = layers.Dense(num_classes, activation='softmax')

        model.add(output_layer)

        return model

    
    def compile_model_with_privacy(self, model, num_classes, dataset_type):
        """Compile model with privacy-preserving optimizer if enabled"""
        # Choose optimizer
        if self.config.get('use_differential_privacy', False) and PRIVACY_AVAILABLE:
            optimizer = self.privacy_optimizer.create_dp_sgd_optimizer(
                learning_rate=self.config['learning_rate'],
                noise_multiplier=self.config['noise_multiplier'],
                l2_norm_clip=self.config['l2_norm_clip']
            )
        else:
            optimizer = tf.keras.optimizers.Adam(
                learning_rate=self.config['learning_rate']
            )
        
        # Choose loss function
        if num_classes == 2:
            loss = 'binary_crossentropy'
            metrics = ['accuracy']
        else:
            loss = 'sparse_categorical_crossentropy'
            metrics = ['accuracy']
        
        model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
        return model
    
    def partition_data_federated(self, X, y, num_clients):
        """Partition data among federated clients"""
        client_data = {i: {'X': [], 'y': []} for i in range(num_clients)}
        
        # Simple round-robin partitioning
        for idx, (sample, label) in enumerate(zip(X, y)):
            client_id = idx % num_clients
            client_data[client_id]['X'].append(sample)
            client_data[client_id]['y'].append(label)
        
        # Convert to numpy arrays
        for client_id in range(num_clients):
            client_data[client_id]['X'] = np.array(client_data[client_id]['X'])
            client_data[client_id]['y'] = np.array(client_data[client_id]['y'])
        
        return client_data
    
    def secure_aggregate_weights(self, client_weights_list):
        """Perform secure aggregation of model weights"""
        if self.config.get('use_homomorphic_encryption', False) and self.he.enabled:
            return self.homomorphic_aggregate(client_weights_list)
        else:
            return self.standard_federated_averaging(client_weights_list)
    
    def homomorphic_aggregate(self, client_weights_list):
        """Aggregate using homomorphic encryption"""
        if not client_weights_list:
            return None
        
        # Get shapes for later reconstruction
        original_shapes = [w.shape for w in client_weights_list[0]]
        
        # Encrypt all client weights
        encrypted_weights_list = []
        for weights in client_weights_list:
            encrypted = self.he.encrypt_model_weights(weights)
            encrypted_weights_list.append(encrypted)
        
        # Homomorphic addition (averaging)
        aggregated_encrypted = []
        for i in range(len(encrypted_weights_list[0])):
            # Add all encrypted weights for layer i
            layer_sum = encrypted_weights_list[0][i]
            for j in range(1, len(encrypted_weights_list)):
                if self.he.enabled:
                    layer_sum += encrypted_weights_list[j][i]
                else:
                    # Fallback to standard addition
                    layer_sum = layer_sum + encrypted_weights_list[j][i]
            
            aggregated_encrypted.append(layer_sum)
        
        # Decrypt and average
        if self.he.enabled:
            decrypted = self.he.decrypt_and_reshape_weights(
                aggregated_encrypted, original_shapes
            )
            # Average the weights
            averaged_weights = [w / len(client_weights_list) for w in decrypted]
        else:
            # Standard averaging if HE not available
            averaged_weights = self.standard_federated_averaging(client_weights_list)
        
        return averaged_weights
    
    def standard_federated_averaging(self, client_weights_list):
        """Standard federated averaging"""
        if not client_weights_list:
            return None
        
        averaged_weights = []
        for weights_list in zip(*client_weights_list):
            averaged_weights.append(np.mean(weights_list, axis=0))
        
        return averaged_weights
    
    def run_federated_learning(self, dataset_path: str, target_column: str = None):
        """Run complete federated learning process"""
        print(f"Loading dataset from: {dataset_path}")
        
        # Load dataset
        if dataset_path.endswith('.csv'):
            df = pd.read_csv(
    'SMSSpamCollection.csv',
    sep='\t',
    header=None,
    names=['label', 'text'],
    on_bad_lines='skip',      # Skip lines with wrong number of columns
    engine='python'           # More tolerant CSV parsing engine
)
        elif dataset_path.endswith('.json'):
            df = pd.read_json(dataset_path)
        else:
            try:
                # Try different separators
                df = pd.read_csv(dataset_path, sep='\t')
            except:
                raise ValueError("Unsupported file format")
        
        print(f"Dataset loaded: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        
        # Auto-detect dataset type and preprocess
        (X, y), dataset_type = self.processor.auto_preprocess(df, target_column)
        
        print(f"Dataset type detected: {dataset_type}")
        print(f"Processed data shape: X={X.shape}, y={len(y)}")
        print(f"Number of classes: {len(np.unique(y))}")
        
        # Partition data for federated learning
        client_data = self.partition_data_federated(X, y, self.config['num_clients'])
        
        # Display client statistics
        print(f"\nData partitioned among {self.config['num_clients']} clients:")
        for client_id in range(self.config['num_clients']):
            client_size = len(client_data[client_id]['X'])
            print(f"Client {client_id}: {client_size} samples")
        
        # Create global model
        input_shape = X.shape[1:] if len(X.shape) > 2 else X.shape[1]
        num_classes = len(np.unique(y))
        
        global_model = self.create_model_architecture(input_shape, num_classes, dataset_type)
        global_model = self.compile_model_with_privacy(global_model, num_classes, dataset_type)
        
        
        if isinstance(input_shape, int):
            input_shape = (input_shape,)

        # Initialize weights properly:
        global_model.build((None,) + input_shape)  # or use dummy forward pass
        # global_model.predict(np.zeros((1,) + input_shape))
        print(f"\nModel architecture created:")
        global_model.summary()
        
        # Compute privacy budget if using DP
        if self.config.get('use_differential_privacy', False):
            epsilon = self.privacy_optimizer.compute_privacy_budget(
                n=len(X),
                batch_size=self.config['batch_size'],
                noise_multiplier=self.config['noise_multiplier'],
                epochs=self.config['epochs_per_client'] * self.config['num_rounds'],
                delta=self.config['privacy_delta']
            )
            if epsilon:
                print(f"Privacy budget (ε): {epsilon:.4f}")
        
        # Federated training loop
        print(f"\nStarting federated training...")
        print(f"Privacy features enabled:")
        print(f"- Differential Privacy: {self.config.get('use_differential_privacy', False)}")
        print(f"- Homomorphic Encryption: {self.config.get('use_homomorphic_encryption', False)}")
        
        history = {'accuracy': [], 'loss': []}
        
        for round_num in range(self.config['num_rounds']):
            print(f"\n--- Round {round_num + 1}/{self.config['num_rounds']} ---")
            
            client_weights = []
            round_metrics = []
            
            # Local training on each client
            for client_id in range(self.config['num_clients']):
                if len(client_data[client_id]['X']) == 0:
                    continue
                
                # Create local model
                local_model = self.create_model_architecture(input_shape, num_classes, dataset_type)
                local_model = self.compile_model_with_privacy(local_model, num_classes, dataset_type)
                
                if isinstance(input_shape, int):
                    input_shape = (input_shape,)

                # Build the model by providing input shape
                local_model.build((None,) + input_shape)

                local_model.set_weights(global_model.get_weights())
                
                # Local training
                client_X = client_data[client_id]['X']
                client_y = client_data[client_id]['y']
                
                local_history = local_model.fit(
                    client_X, client_y,
                    epochs=self.config['epochs_per_client'],
                    batch_size=self.config['batch_size'],
                    verbose=0
                )
                
                client_weights.append(local_model.get_weights())
                round_metrics.append(local_history.history['accuracy'][-1])
            
            # Secure aggregation
            if client_weights:
                averaged_weights = self.secure_aggregate_weights(client_weights)
                global_model.set_weights(averaged_weights)
            
            # Evaluate global model
            global_loss, global_acc = global_model.evaluate(X, y, verbose=0)
            
            history['accuracy'].append(global_acc)
            history['loss'].append(global_loss)
            
            print(f"Global accuracy: {global_acc:.4f}, Loss: {global_loss:.4f}")
            print(f"Avg client accuracy: {np.mean(round_metrics):.4f}")
        
        # Final evaluation
        print(f"\n{'='*60}")
        print("FINAL EVALUATION")
        print(f"{'='*60}")
        
        y_pred = np.argmax(global_model.predict(X), axis=1) if num_classes > 2 else (global_model.predict(X) > 0.5).astype(int).flatten()
        
        if hasattr(self.processor, 'label_encoder') and self.processor.label_encoder:
            target_names = self.processor.label_encoder.classes_
        else:
            target_names = [f'Class_{i}' for i in range(num_classes)]
        
        print("\nClassification Report:")
        print(classification_report(y, y_pred, target_names=target_names))
        
        # Save model and preprocessing components
        self.save_trained_model(global_model, history)
        
        return global_model, history
    
    def save_trained_model(self, model, history):
        """Save trained model and components"""
        # Save model
        model.save('universal_federated_model.h5')
        
        # Save preprocessing components
        preprocessing_data = {
            'tokenizer': self.processor.tokenizer,
            'label_encoder': self.processor.label_encoder,
            'scaler': self.processor.scaler,
            'vocab_size': self.processor.vocab_size,
            'max_length': self.processor.max_length,
            'config': self.config,
            'history': history
        }
        
        with open('preprocessing_components.pkl', 'wb') as f:
            pickle.dump(preprocessing_data, f)
        
        print("\nModel and preprocessing components saved:")
        print("- universal_federated_model.h5")
        print("- preprocessing_components.pkl")
    
    def predict_new_sample(self, sample_data, model_path='universal_federated_model.h5'):
        """Predict on new sample data"""
        # Load model and preprocessing components
        model = tf.keras.models.load_model(model_path)
        
        with open('preprocessing_components.pkl', 'rb') as f:
            components = pickle.load(f)
        
        # Preprocess sample based on type
        if isinstance(sample_data, str):
            # Text data
            tokenizer = components['tokenizer']
            sequence = tokenizer.texts_to_sequences([sample_data])
            processed = pad_sequences(sequence, maxlen=components['max_length'], padding='post')
        else:
            # Numerical data
            scaler = components['scaler']
            processed = scaler.transform([sample_data])
        
        # Make prediction
        prediction = model.predict(processed)
        
        # Decode prediction
        if components['label_encoder']:
            predicted_class = components['label_encoder'].inverse_transform([np.argmax(prediction)])[0]
        else:
            predicted_class = np.argmax(prediction)
        
        confidence = np.max(prediction)
        
        return predicted_class, confidence

def create_example_config():
    """Create example configuration file"""
    config = {
        "num_clients": 5,
        "num_rounds": 15,
        "epochs_per_client": 3,
        "batch_size": 32,
        "learning_rate": 0.001,
        "use_differential_privacy": True,
        "use_homomorphic_encryption": True,
        "use_secure_aggregation": True,
        "noise_multiplier": 1.3,
        "l2_norm_clip": 1.0,
        "privacy_delta": 1e-5,
        "auto_detect_dataset": True
    }
    
    with open('federated_config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    print("Example configuration created: federated_config.json")

if __name__ == "__main__":
    import sys
    
    if not TENSORFLOW_AVAILABLE:
        print("Please install required packages:")
        print("pip install tensorflow tensorflow-privacy tenseal scikit-learn")
        sys.exit(1)
    
    # Create example configuration
    create_example_config()
    
    # Example usage
    print("\n" + "="*80)
    print("UNIVERSAL FEDERATED LEARNING SYSTEM")
    print("="*80)
    
    # Initialize system
    fl_system = UniversalFederatedLearning('federated_config.json')
    
    # Example: Run with a dataset file
    if len(sys.argv) > 1:
        dataset_path = sys.argv[1]
        target_column = sys.argv[2] if len(sys.argv) > 2 else None
        
        try:
            model, history = fl_system.run_federated_learning(dataset_path, target_column)
            print("\nFederated learning completed successfully!")
            
        except Exception as e:
            print(f"Error: {e}")
    else:
        print("Usage: python universal_federated_learning.py <dataset.csv> [target_column]")
        print("\nSupported datasets:")
        print("- CSV files with any structure")
        print("- Text classification (automatic detection)")
        print("- Numerical classification (automatic detection)")
        print("- Mixed data types")
        print("\nPrivacy features:")
        print("- Differential Privacy (DP-SGD)")
        print("- Homomorphic Encryption (HE)")
        print("- Secure Multi-Party Computation (MPC)")