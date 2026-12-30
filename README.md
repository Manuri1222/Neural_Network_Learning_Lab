# Neural Network Learning Lab

## Project overview
An interactive Streamlit dashboard that demonstrates a fully connected neural network for two independent machine-alert predictions.

Required architecture: **3–5–4–2**
- Inputs: `temperature_c`, `vibration_mm_s`, `pressure_kpa`
- Hidden layers: 5 and 4 neurons
- Outputs: `overheat_alert`, `fault_alert`
- Hidden activation: ReLU or sigmoid
- Output activation: sigmoid
- Loss: binary cross-entropy
- Optimizer: stochastic gradient descent (SGD)

The supplied data are synthetic classroom data. Do not use the model for real industrial safety decisions.

## Requirements
- Python 3.11 or 3.12 recommended
- `sensor_dataset.csv` supplied with the assignment
- Packages listed in `requirements.txt`

## Setup on macOS

1. Install Python 3 if it is not already installed: https://www.python.org/downloads/
2. Open Terminal.
3. Create and enter the project folder (or open the folder you extracted):
   ```bash
   cd ~/Desktop/Neural_Network_Learning_Lab
   ```
4. Create a virtual environment:
   ```bash
   python3 -m venv venv
   ```
5. Activate it:
   ```bash
   source venv/bin/activate
   ```
6. Install dependencies:
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
7. Place `sensor_dataset.csv` in the same folder as `app.py`.
8. Start the dashboard:
   ```bash
   streamlit run app.py
   ```
9. Streamlit will open a browser tab. If it does not, copy the local URL printed in Terminal (usually `http://localhost:8501`) into your browser.

## How to use the dashboard

1. Upload `sensor_dataset.csv` in the left sidebar.
2. Open the Dataset tab to inspect rows, feature distributions, target frequencies and split sizes.
3. Open Network to view the required 3–5–4–2 architecture.
4. In the sidebar choose a learning rate, epoch count and hidden activation.
5. Open Training and click **Train / Retrain model**. The dashboard records actual training and validation binary cross-entropy after each epoch.
6. Open Live prediction, enter the three sensor readings and click **Predict alerts**.
7. Open Experiments and click **Run three learning-rate experiments**. Download the comparison table if needed.

## Data handling
- `machine_id` is not used as a model input.
- The data are split reproducibly into 70% training, 15% validation and 15% test using random seed 42.
- The standard scaler is fitted only on training inputs; its transformation is reused for validation, test and manual prediction inputs.
- The two targets are independent. Two sigmoid outputs and binary cross-entropy are used, not softmax.

## Notes
Each training run starts with newly initialized weights using the same seed, making parameter comparisons more controlled. The experiment panel compares learning rates 0.001, 0.01 and 0.1 for 100 epochs using ReLU. The test set is not used to select experiment settings.
