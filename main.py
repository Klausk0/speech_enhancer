import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Bidirectional
import soundfile as sf
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# 1. Load audio

def load_audio(file):
    audio, sr = librosa.load(file, sr=16000, duration=2)
    return audio, sr


# 2. Add noise

def add_noise(audio):
    noise = np.random.normal(0, 0.05, audio.shape)
    return audio + noise


# 3. Convert to spectrogram

def audio_to_spectrogram(audio):
    stft = librosa.stft(audio, n_fft=256)
    magnitude = np.abs(stft)
    return magnitude.T   # shape: (time, freq)


# 4. Convert spectrogram back to audio

def spectrogram_to_audio(magnitude):
    magnitude = magnitude.T
    return librosa.istft(magnitude)


# 5. Build BiLSTM (RNN)

def build_model(freq_bins):
    model = Sequential([
        Bidirectional(LSTM(16, return_sequences=True), input_shape=(None, freq_bins)),
        Bidirectional(LSTM(4, return_sequences=True)),
        Dense(freq_bins)
    ])

    model.compile(optimizer='adam', loss='mse')
    return model


# MAIN

def main():
    os.makedirs("output", exist_ok=True)

    print("Loading audio...")
    clean, sr = load_audio("input.wav")

    print("Adding noise...")
    noisy = add_noise(clean)

    print("Converting to spectrogram...")
    X = audio_to_spectrogram(noisy)
    y = audio_to_spectrogram(clean)

    
    # IMPORTANT SHAPE FIX
    
    # LSTM expects: (batch, time, features)
    X = np.expand_dims(X, axis=0)  # (1, time, freq)
    y = np.expand_dims(y, axis=0)

    print("Building BiLSTM model...")
    model = build_model(X.shape[2])

    print("Training...")
    model.fit(X, y, epochs=5, batch_size=1)

    print("Saving model...")
    model.save("model.h5")

    print("Enhancing audio...")
    pred = model.predict(X)[0]  # remove batch dim

    enhanced = spectrogram_to_audio(pred)

    print("Saving outputs...")
    sf.write("output/noisy.wav", noisy, sr)
    sf.write("output/enhanced.wav", enhanced, sr)

    print("Done! Check output folder.")


if __name__ == "__main__":
    main()