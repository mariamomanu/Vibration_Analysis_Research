# Code Documentation: Vibration-Based Liquid Level Detection System

## Overview

The system consists of three Python scripts that form a complete pipeline:

1. **`experiment.py`** - Data acquisition (signal generation and recording)
2. **`feature_extraction.py`** - Feature extraction from audio recordings
3. **`ml_pipeline.py`** - Machine learning model training and evaluation

---

## 1. Experiment Script (`experiment.py`)

### Purpose
Generates frequency sweep signals, plays them through the transducer, and records the vibration response from the piezoelectric sensors.

### Key Parameters
```python
SAMPLE_RATE = 44100  # Hz
START_FREQ = 70      # Hz
END_FREQ = 5000      # Hz
DURATION = 5         # seconds
```

### Sweep Generation
The logarithmic sweep is generated using:
```python
def generate_sweep(start_freq, end_freq, duration, sample_rate):
    t = np.linspace(0, duration, int(sample_rate * duration))
    k = (end_freq / start_freq) ** (1 / duration)
    phase = 2 * np.pi * start_freq * (k ** t - 1) / np.log(k)
    sweep = 0.3 * np.sin(phase)
    return sweep.astype(np.float32), t
```

This corresponds to Equation (1) in the thesis:
$$s(t) = A \sin\left( \frac{2\pi f_0 (k^t - 1)}{\ln k} \right), \quad k = \left(\frac{f_1}{f_0}\right)^{1/T}$$

### Output Files
- `recordings/recording_YYYYMMDD_HHMMSS.wav` - Audio recordings
- `experiment_data.csv` - Metadata (liquid level, container type, liquid type, timestamps)

---

## 2. Feature Extraction Script (`feature_extraction.py`)

### Purpose
Extracts 55 numerical features from each audio recording across five feature groups.

### Feature Groups

| Group | Count | Features |
|-------|-------|----------|
| Time-domain | 7 | RMS energy, peak amplitude, mean amplitude, std, skewness, kurtosis, dynamic range |
| Spectral | 10 | Spectral centroid (mean/std), rolloff (mean/std), bandwidth (mean/std), flatness (mean/std), ZCR (mean/std) |
| MFCC | 26 | 13 coefficients × 2 statistics (mean/std) |
| Frequency bands | 12 | 6 bands × 2 (absolute energy + ratio) |
| Resonance peaks | 10 | 5 peaks × 2 (frequency + amplitude) |

### Key Methods

#### Time-Domain Features
```python
def extract_time_domain_features(self, y):
    features = {}
    features['rms_energy'] = np.sqrt(np.mean(y**2))
    features['peak_amplitude'] = np.max(np.abs(y))
    features['mean_amplitude'] = np.mean(np.abs(y))
    features['std_amplitude'] = np.std(y)
    features['skewness'] = stats.skew(y)
    features['kurtosis'] = stats.kurtosis(y)
    features['dynamic_range'] = 20 * np.log10(np.max(np.abs(y)) / (np.mean(np.abs(y)) + 1e-10))
    return features
```

#### Spectral Features (using librosa)
```python
def extract_spectral_features(self, y):
    features = {}
    centroid = librosa.feature.spectral_centroid(y=y, sr=self.sample_rate)
    features['spectral_centroid_mean'] = np.mean(centroid)
    features['spectral_centroid_std'] = np.std(centroid)
    # rolloff, bandwidth, flatness, zero-crossing rate
    return features
```

#### Resonance Peak Detection (using scipy)
```python
def extract_resonance_peaks(self, y, n_peaks=5):
    freqs, psd = signal.welch(y, self.sample_rate, nperseg=2048)
    peaks, properties = signal.find_peaks(psd, height=np.mean(psd), distance=10)
    # Sort by height and extract top n_peaks
    ...
```

### Signal Preprocessing
```python
# Normalize to [-1, 1]
y = y.astype(np.float32)
if np.max(np.abs(y)) > 0:
    y = y / np.max(np.abs(y))
```

### Output Files
- `extracted_features.csv`

---

## 3. Machine Learning Pipeline (`ml_pipeline.py`)

### Purpose
Trains and evaluates three regression models for liquid level prediction.

### Models

#### Random Forest
```python
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=20,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)
```

#### Support Vector Machine (SVM)
```python
model = SVR(
    kernel='rbf',
    C=100,
    gamma='scale',
    epsilon=0.1
)
```

#### Neural Network
```python
model = MLPRegressor(
    hidden_layer_sizes=(100, 50, 25),  # 3 hidden layers
    activation='relu',
    solver='adam',
    alpha=0.001,
    max_iter=1000,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.2
)
```

### Data Preparation
```python
# Train/test split (80/20) with stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=random_state, stratify=y
)

# Feature scaling (StandardScaler)
X_train_scaled = self.scaler.fit_transform(X_train)
X_test_scaled = self.scaler.transform(X_test)
```

### Evaluation Metrics
```python
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

# tolerance-based accuracy
errors = np.abs(predictions - y_test)
within_5 = np.mean(errors <= 5) * 100
within_10 = np.mean(errors <= 10) * 100
within_15 = np.mean(errors <= 15) * 100
```

### Output Files
- `best_model.pkl` - Saved model with scaler
- `model_results.png` - Performance visualizations

---

## Dependencies

```
numpy
pandas
scipy
librosa
sounddevice
matplotlib
scikit-learn
tqdm
```

---

## Usage

### Step 1: Collect Data
```bash
python experiment.py
# Set experiment metadata (water / water-oil, liquid level, sweep range and duration)
```

### Step 2: Extract Features
```bash
python feature_extraction.py
# Modify csv_file parameter for water vs water-oil experiments
```

### Step 3: Train Models
```bash
python ml_pipeline.py
# Outputs best model and performance plots
```