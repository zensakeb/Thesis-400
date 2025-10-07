import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle

def load_model_and_components(model_path='universal_federated_model.h5',
                              preprocessor_path='preprocessing_components.pkl'):
    # Load the trained model
    model = tf.keras.models.load_model(model_path)
    
    # Load tokenizer and label encoder
    with open(preprocessor_path, 'rb') as f:
        components = pickle.load(f)
    
    tokenizer = components.get('tokenizer', None)
    label_encoder = components.get('label_encoder', None)
    max_length = components.get('max_length', 100)
    
    return model, tokenizer, label_encoder, max_length

def predict_sms(text, model, tokenizer, label_encoder, max_length=100):
    # Preprocess input text
    sequence = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(sequence, maxlen=max_length, padding='post')
    
    # Make prediction (sigmoid for binary classification)
    prediction = model.predict(padded)[0][0]
    
    # Interpret prediction
    predicted_label = None
    confidence = None
    if label_encoder is not None:
        if prediction > 0.5:
            predicted_label = label_encoder.inverse_transform([1])[0]  # spam
            confidence = prediction
        else:
            predicted_label = label_encoder.inverse_transform([0])[0]  # ham
            confidence = 1 - prediction
    else:
        predicted_label = 'spam' if prediction > 0.5 else 'ham'
        confidence = prediction if prediction > 0.5 else 1 - prediction
    
    return predicted_label, confidence

if __name__ == "__main__":
    # Load model and preprocessing objects
    model, tokenizer, label_encoder, max_length = load_model_and_components()
    
    # Example SMS messages
    test_messages = [
        "Free entry in 2 a wkly comp to win FA Cup final tkts",
        "Hey, how are you doing today?",
        "URGENT! Your Mobile No was awarded £2000 bonus caller",
        "Can you pick up some milk on your way home?"
    ]
    
    # Predict and print results
    for message in test_messages:
        label, conf = predict_sms(message, model, tokenizer, label_encoder, max_length)
        print(f"Message: '{message}'")
        print(f"Prediction: {label} (Confidence: {conf:.3f})")
        print("-" * 40)
