# Parkinson's Eye

A hardware + software system that detects Parkinson's disease indicators by analyzing hand tremor data from a wrist-worn accelerometer. An Arduino collects 10 seconds of XYZ motion data, a 1D CNN classifies it per-second, and a real-time GUI displays live probability readings and a final movement graph.

<img width="1192" height="690" alt="Screenshot 2025-11-23 at 5 20 39 PM" src="https://github.com/user-attachments/assets/e142cba7-274d-43bc-bd6f-050c75ac20f1" />
<img width="1192" height="690" alt="Screenshot 2025-11-23 at 5 20 39 PM" src="https://github.com/user-attachments/assets/93e64cc4-fc35-4f65-8ccc-c20cdf7cdc8d" />
<img width="798" height="546" alt="Screenshot 2025-12-27 at 9 06 44 AM" src="https://github.com/user-attachments/assets/cf75e57c-04e4-4bba-8781-dd490df98f3f" />

## How It Works

1. **Hardware** — An Adafruit ItsyBitsy nRF52840 with a SparkFun ADXL362 accelerometer samples hand movement at 100 Hz. Pressing a button triggers a 10-second collection session and streams data over serial.
2. **Model** — A 1D CNN trained on labeled accelerometer data classifies each second of motion as Parkinson's-positive or Parkinson's-negative, outputting a probability.
3. **App** — A `cmu_graphics` GUI connects to the device over serial, shows live per-second probabilities during collection, and displays a final XYZ movement graph alongside an average probability and diagnosis.

## Project Structure

```
Parkinson's Eye/
├── app.py                          # Main GUI application
├── parkinsonsTrainer.py            # CNN training pipeline
├── parkinsonsMLDataCollection/
│   └── parkinsonsMLDataCollection.ino  # Arduino data collection firmware
├── parkinsonsEye.keras             # Trained model
├── labelEncoder.pkl                # Saved label encoder
├── parkinsonsData.json             # Training dataset
├── plotParkinsonsData.py           # Data visualization utility
├── fullPipeline.py                 # End-to-end pipeline script
└── Extra/                          # Experimental scripts
```

## Hardware

| Component | Part |
|---|---|
| Microcontroller | Adafruit ItsyBitsy nRF52840 |
| Accelerometer | SparkFun ADXL362 (SPI, ±2g, 100 Hz) |
| Button | Momentary push button |

**Wiring (ADXL362 SPI):**
- VDD → 3.3V, GND → GND
- CS → Pin 2, MOSI → Pin 11, MISO → Pin 12, SCLK → Pin 13
- Button: one side → Pin A3, other side → GND (internal pullup enabled)

**Arduino library required:** SparkFun ADXL362

## Setup

### 1. Flash the Arduino

Open `parkinsonsMLDataCollection/parkinsonsMLDataCollection.ino` in the Arduino IDE and upload it to the ItsyBitsy nRF52840.

### 2. Install Python Dependencies

```bash
pip install tensorflow scikit-learn numpy pyserial cmu-graphics
```

### 3. Train the Model (optional — pretrained model included)

```bash
python parkinsonsTrainer.py
```

This reads `parkinsonsData.json`, trains a 1D CNN, and saves `parkinsonsEye.keras` and `labelEncoder.pkl`.

### 4. Run the App

```bash
python app.py
```

Make sure the Arduino is connected via USB. The default port is `/dev/cu.usbmodem101` — update `app.py` line 254 if your port differs.

## Using the App

1. Launch `app.py`. The app connects to the Arduino automatically.
2. Click **BEGIN** to start waiting for the Arduino button press.
3. Press the physical button on the device. The app collects 10 seconds of data, predicting Parkinson's probability each second.
4. After collection, a result screen shows average probability, standard deviation, a final diagnosis, and a full XYZ movement graph.
5. Click **BEGIN AGAIN** to run another session.

If the device fails to connect, a red error indicator is displayed.

## Model Architecture

3-block 1D CNN with batch normalization and dropout, compiled with Adam and categorical cross-entropy:

| Block | Layers |
|---|---|
| Conv Block 1 | Conv1D(64, k=5) → BN → MaxPool → Dropout(0.3) |
| Conv Block 2 | Conv1D(128, k=5) → BN → MaxPool → Dropout(0.3) |
| Conv Block 3 | Conv1D(256, k=3) → BN → MaxPool → Dropout(0.4) |
| Dense Head | Dense(128) → BN → Dropout(0.5) → Dense(64) → Dropout(0.4) → Softmax |

Input shape: `(100, 3)` — 100 samples × (X, Y, Z). Training uses an 80/20 stratified split with early stopping (patience=15) and model checkpointing.

## Data Format

Training data in `parkinsonsData.json` follows this schema per sample:

```json
{
  "label": "True",
  "data": {
    "x": [...],
    "y": [...],
    "z": [...]
  }
}
```

Labels are `"True"` (Parkinson's) or `"False"` (normal). Sequences shorter than 100 samples are zero-padded; longer ones are truncated.
