
# Universal Federated Learning System - Setup and Usage Guide

## Installation Requirements

### Core Dependencies
```bash
pip install tensorflow scikit-learn pandas numpy
```

### Privacy Features (Optional but Recommended)
```bash
# For Differential Privacy (DP-SGD)
pip install tensorflow-privacy

# For Homomorphic Encryption
pip install tenseal

# For additional MPC support
pip install crypten  # PyTorch-based MPC
```

## Quick Start

### 1. Basic Usage (Any Dataset)
```bash
python universal-federated-learning.py your_dataset.csv
```

### 2. Specify Target Column
```bash
python universal-federated-learning.py your_dataset.csv target_column_name
```

### 3. Enable Privacy Features
Edit `federated_config.json`:
```json
{
  "num_clients": 5,
  "num_rounds": 15,
  "epochs_per_client": 3,
  "use_differential_privacy": true,
  "use_homomorphic_encryption": true,
  "noise_multiplier": 1.3,
  "l2_norm_clip": 1.0
}
```

## Supported Dataset Types

### 1. Text Classification
- **SMS Spam**: `label, text` columns
- **Sentiment Analysis**: `sentiment, review` columns  
- **News Classification**: `category, article` columns

### 2. Numerical Classification
- **Medical Data**: Feature columns + diagnosis
- **Financial Data**: Transaction features + fraud label
- **IoT Data**: Sensor readings + status

### 3. Mixed Data Types
- **Customer Data**: Text + numerical features
- **Web Data**: URLs, text, numerical features

## Privacy Features Explained

### 1. Differential Privacy (DP-SGD)
- **Purpose**: Prevents memorization of individual data points[40][43]
- **Implementation**: Adds calibrated noise to gradients during training
- **Parameters**:
  - `noise_multiplier`: Controls privacy-utility tradeoff (1.0-2.0)
  - `l2_norm_clip`: Gradient clipping threshold (0.5-2.0)
  - Privacy budget (ε): Automatically computed

### 2. Homomorphic Encryption (HE)
- **Purpose**: Allows computation on encrypted model weights[41][44]
- **Implementation**: Uses TenSEAL CKKS scheme
- **Workflow**:
  1. Clients encrypt model updates
  2. Server aggregates encrypted weights
  3. Clients decrypt global model

### 3. Secure Multi-Party Computation (MPC)
- **Purpose**: Enables secure aggregation without revealing individual updates[42][45]
- **Implementation**: Combines secret sharing with encryption
- **Security**: Protects against collusion attacks

## Configuration Options

```json
{
  "num_clients": 5,           // Number of federated clients
  "num_rounds": 15,           // Federated training rounds
  "epochs_per_client": 3,     // Local training epochs per round
  "batch_size": 32,           // Training batch size
  "learning_rate": 0.001,     // Learning rate

  // Privacy Settings
  "use_differential_privacy": true,    // Enable DP-SGD
  "use_homomorphic_encryption": true,  // Enable HE aggregation
  "use_secure_aggregation": true,      // Enable MPC protocols

  // DP Parameters
  "noise_multiplier": 1.3,    // DP noise level (higher = more private)
  "l2_norm_clip": 1.0,        // Gradient clipping threshold
  "privacy_delta": 1e-5,      // DP delta parameter

  // Auto-detection
  "auto_detect_dataset": true // Automatic dataset type detection
}
```

## Privacy-Utility Tradeoffs

### High Privacy (Strong Protection)
```json
{
  "use_differential_privacy": true,
  "use_homomorphic_encryption": true,
  "noise_multiplier": 2.0,
  "l2_norm_clip": 0.5
}
```
- **Privacy**: ε ≈ 0.5-1.0 (very strong)
- **Accuracy**: May decrease by 5-10%

### Balanced Privacy (Recommended)
```json
{
  "use_differential_privacy": true,
  "use_homomorphic_encryption": false,
  "noise_multiplier": 1.3,
  "l2_norm_clip": 1.0
}
```
- **Privacy**: ε ≈ 1.0-2.0 (strong)
- **Accuracy**: May decrease by 2-5%

### Minimal Privacy (Basic Protection)
```json
{
  "use_differential_privacy": false,
  "use_homomorphic_encryption": true,
  "secure_aggregation": true
}
```
- **Privacy**: Secure aggregation only
- **Accuracy**: Minimal impact

## Performance Expectations

| Dataset Size | Clients | Rounds | Training Time | Memory Usage |
|-------------|---------|---------|---------------|--------------|
| 1K samples  | 3       | 10      | 2-5 min      | 1 GB        |
| 10K samples | 5       | 15      | 10-20 min    | 2 GB        |
| 100K samples| 10      | 20      | 1-2 hours    | 4 GB        |

## Advanced Features

### Custom Model Architectures
The system automatically selects architectures based on data type:
- **Text**: CNN-LSTM hybrid with embeddings
- **Numerical**: Dense networks with batch normalization
- **Mixed**: Adaptive architectures

### Security Analysis
Privacy guarantees are formally analyzed using:
- **DP Analysis**: Computes privacy budget (ε, δ)
- **HE Security**: CKKS scheme with 128-bit security
- **MPC Protocols**: Information-theoretic security

## Troubleshooting

### Common Issues
1. **Memory Error**: Reduce batch_size or num_clients
2. **Low Accuracy**: Increase num_rounds or reduce noise_multiplier
3. **Privacy Libraries Missing**: Install optional dependencies

### Performance Tips
1. Use GPU acceleration: `pip install tensorflow-gpu`
2. Optimize batch size based on available memory
3. Enable mixed precision for faster training

## Example Use Cases

### 1. Healthcare: Medical Record Classification
```bash
python universal-federated-learning.py medical_records.csv diagnosis
```

### 2. Finance: Fraud Detection
```bash
python universal-federated-learning.py transactions.csv is_fraud
```

### 3. IoT: Sensor Data Analysis
```bash
python universal-federated-learning.py sensor_data.csv device_status
```

### 4. Social Media: Content Moderation
```bash
python universal-federated-learning.py social_posts.csv content_category
```

The system handles all preprocessing, model creation, federated training, and privacy preservation automatically!
