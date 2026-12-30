import streamlit as st
import pandas as pd
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import plotly.graph_objects as go
from io import BytesIO


# ============================================================
# NEURAL NETWORK LEARNING LAB
# Architecture: 3 -> 5 -> 4 -> 2
# Two independent binary outputs: Sigmoid + BCE
# ============================================================

st.set_page_config(
    page_title="Neural Network Learning Lab",
    page_icon="🧠",
    layout="wide"
)

SEED = 42

FEATURES = [
    "temperature_c",
    "vibration_mm_s",
    "pressure_kpa"
]

TARGETS = [
    "overheat_alert",
    "fault_alert"
]

EXPECTED_COLUMNS = ["machine_id"] + FEATURES + TARGETS

torch.set_num_threads(1)


# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================
# 2. NEURAL NETWORK MODEL
# Architecture: 3 -> 5 -> 4 -> 2
# ============================================================

class SensorNet(nn.Module):

    def __init__(self, activation="ReLU"):

        super().__init__()

        self.fc1 = nn.Linear(3, 5)
        self.fc2 = nn.Linear(5, 4)
        self.fc3 = nn.Linear(4, 2)

        self.activation_name = activation

        if activation == "ReLU":
            self.hidden_activation = nn.ReLU()
        else:
            self.hidden_activation = nn.Sigmoid()

        self.output_activation = nn.Sigmoid()

    def forward(self, x):

        a1 = self.hidden_activation(self.fc1(x))
        a2 = self.hidden_activation(self.fc2(a1))

        return self.output_activation(self.fc3(a2))

    def forward_details(self, x):

        z1 = self.fc1(x)
        a1 = self.hidden_activation(z1)

        z2 = self.fc2(a1)
        a2 = self.hidden_activation(z2)

        z3 = self.fc3(a2)
        yhat = self.output_activation(z3)

        return {
            "z1": z1,
            "a1": a1,
            "z2": z2,
            "a2": a2,
            "z3": z3,
            "prediction": yhat
        }


# ============================================================
# 3. LOAD AND PREPROCESS DATASET
# ============================================================

@st.cache_data
def load_and_split(file_bytes):

    df = pd.read_csv(BytesIO(file_bytes))

    missing = [
        column for column in EXPECTED_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            "The CSV is missing these required columns: "
            + ", ".join(missing)
        )

    if df[EXPECTED_COLUMNS].isnull().any().any():
        raise ValueError(
            "The supplied dataset contains missing values. "
            "Please inspect the CSV before training."
        )

    df = df[EXPECTED_COLUMNS].copy()

    for column in FEATURES + TARGETS:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

    if not set(np.unique(df[TARGETS].values)).issubset({0, 1}):
        raise ValueError(
            "Both target columns must contain only 0 and 1."
        )

    # 70% training, 15% validation, 15% testing

    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=SEED,
        shuffle=True
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=SEED,
        shuffle=True
    )

    # Fit scaler using training data only

    scaler = StandardScaler()

    X_train = scaler.fit_transform(train_df[FEATURES])
    X_val = scaler.transform(val_df[FEATURES])
    X_test = scaler.transform(test_df[FEATURES])

    y_train = train_df[TARGETS].to_numpy(dtype=np.float32)
    y_val = val_df[TARGETS].to_numpy(dtype=np.float32)
    y_test = test_df[TARGETS].to_numpy(dtype=np.float32)

    return (
        df,
        train_df,
        val_df,
        test_df,
        scaler,
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    )


# ============================================================
# 4. ACCURACY CALCULATION
# ============================================================

def accuracy_two_labels(
    probabilities,
    targets,
    threshold=0.5
):

    predicted = (probabilities >= threshold).astype(int)

    return float(
        (predicted == targets).mean()
    )


# ============================================================
# 5. TRAINING FUNCTION
# ============================================================

def train_network(
    X_train,
    y_train,
    X_val,
    y_val,
    learning_rate,
    epochs,
    activation,
    seed=SEED
):

    set_seed(seed)

    model = SensorNet(activation)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate
    )

    loss_fn = nn.BCELoss()

    tx = torch.tensor(
        X_train,
        dtype=torch.float32
    )

    ty = torch.tensor(
        y_train,
        dtype=torch.float32
    )

    vx = torch.tensor(
        X_val,
        dtype=torch.float32
    )

    vy = torch.tensor(
        y_val,
        dtype=torch.float32
    )

    history = []

    for epoch in range(1, epochs + 1):

        model.train()

        optimizer.zero_grad()

        train_prob = model(tx)

        train_loss = loss_fn(
            train_prob,
            ty
        )

        train_loss.backward()
        optimizer.step()

        model.eval()

        with torch.no_grad():

            train_eval_loss = loss_fn(
                model(tx),
                ty
            ).item()

            val_loss = loss_fn(
                model(vx),
                vy
            ).item()

        history.append({
            "epoch": epoch,
            "training_loss": train_eval_loss,
            "validation_loss": val_loss
        })

    return model, pd.DataFrame(history)


# ============================================================
# 6. MODEL EVALUATION
# ============================================================

def evaluate(model, X, y):

    model.eval()

    with torch.no_grad():

        probs = model(
            torch.tensor(
                X,
                dtype=torch.float32
            )
        ).detach().cpu().numpy()

    loss_value = nn.BCELoss()(
        torch.tensor(probs, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32)
    ).item()

    return {
        "loss": float(loss_value),

        "accuracy": accuracy_two_labels(
            probs,
            y
        ),

        "probabilities": probs,

        "predictions": (
            probs >= 0.5
        ).astype(int)
    }


# ============================================================
# 7. NETWORK DIAGRAM
# ============================================================

def network_diagram():

    fig = go.Figure()

    layers = [
        (
            "Input",
            3,
            ["Temperature", "Vibration", "Pressure"]
        ),
        (
            "Hidden 1",
            5,
            [f"H1-{i}" for i in range(1, 6)]
        ),
        (
            "Hidden 2",
            4,
            [f"H2-{i}" for i in range(1, 5)]
        ),
        (
            "Output",
            2,
            ["Overheat", "Fault"]
        )
    ]

    xs = [0, 1, 2, 3]
    positions = []

    for x, (name, count, labels) in zip(xs, layers):

        ys = np.linspace(0.15, 0.85, count)

        positions.append([
            (x, y, labels[i])
            for i, y in enumerate(ys)
        ])

    # Draw connections

    for left, right in zip(
        positions[:-1],
        positions[1:]
    ):

        for x1, y1, _ in left:

            for x2, y2, _ in right:

                fig.add_trace(
                    go.Scatter(
                        x=[x1, x2],
                        y=[y1, y2],
                        mode="lines",
                        line=dict(
                            color="lightgray",
                            width=1
                        ),
                        hoverinfo="skip",
                        showlegend=False
                    )
                )

    # Draw neurons

    for layer_idx, (
        name,
        count,
        labels
    ) in enumerate(layers):

        for x, y, label in positions[layer_idx]:

            fig.add_trace(
                go.Scatter(
                    x=[x],
                    y=[y],
                    mode="markers+text",
                    text=[label],
                    textposition="middle right",
                    marker=dict(
                        size=22,
                        color=[
                            "#4C78A8",
                            "#F2A541",
                            "#F2A541",
                            "#54A24B"
                        ][layer_idx]
                    ),
                    name=name,
                    showlegend=False,
                    hovertemplate=(
                        f"{name}: {label}<extra></extra>"
                    )
                )
            )

        fig.add_annotation(
            x=xs[layer_idx],
            y=1.02,
            text=f"<b>{name}<br>{count} neurons</b>",
            showarrow=False,
            xanchor="center"
        )

    fig.update_layout(
        height=420,
        margin=dict(l=10, r=10, t=65, b=10),
        xaxis=dict(
            visible=False,
            range=[-0.25, 3.7]
        ),
        yaxis=dict(
            visible=False,
            range=[0, 1.12]
        ),
        title="Required fully connected architecture: 3–5–4–2"
    )

    return fig


# ============================================================
# 8. APPLICATION TITLE
# ============================================================

st.title("🧠 Neural Network Learning Lab")

st.caption(
    "Explore how a 3–5–4–2 neural network learns "
    "to predict two independent machine alerts."
)


# ============================================================
# 9. SIDEBAR TRAINING CONTROLS
# ============================================================

with st.sidebar:

    st.header("Training controls")

    uploaded = st.file_uploader(
        "Upload sensor_dataset.csv",
        type=["csv"]
    )

    st.markdown("---")

    learning_rate = st.select_slider(
        "Learning rate",
        options=[
            0.001,
            0.005,
            0.01,
            0.02,
            0.05,
            0.1
        ],
        value=0.01
    )

    epochs = st.slider(
        "Number of epochs",
        min_value=20,
        max_value=500,
        value=100,
        step=10
    )

    activation = st.radio(
        "Hidden-layer activation",
        ["ReLU", "Sigmoid"],
        horizontal=True
    )

    train_button = st.button(
        "Train / Retrain model",
        type="primary",
        use_container_width=True
    )

    reset_button = st.button(
        "Reset trained model",
        use_container_width=True
    )

    st.caption(
        "Every training run starts with fresh weights "
        "and the same fixed random seed (42). "
        "Optimizer: SGD."
    )


# ============================================================
# 10. DATASET UPLOAD CHECK
# ============================================================

if uploaded is None:

    st.info(
        "To begin, upload the supplied sensor_dataset.csv "
        "file using the button in the left sidebar."
    )

    st.markdown("""
    **What this dashboard will show**

    - Dataset preview, distributions and the 70% / 15% / 15% split.
    - The 3–5–4–2 neural network structure.
    - Training and validation loss recorded during real training.
    - Test-set performance and live predictions.
    - Learning-rate, activation and epoch experiments.
    """)

    st.stop()


# ============================================================
# 11. LOAD DATASET
# ============================================================

try:

    (
        df,
        train_df,
        val_df,
        test_df,
        scaler,
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = load_and_split(uploaded.getvalue())

except Exception as exc:

    st.error(
        f"Could not load the dataset: {exc}"
    )

    st.stop()


st.success(
    f"Dataset loaded: {len(df)} observations "
    f"and {len(df.columns)} columns."
)


# ============================================================
# 12. APPLICATION TABS
# ============================================================

(
    tab_data,
    tab_network,
    tab_training,
    tab_prediction,
    tab_experiments
) = st.tabs([
    "1. Dataset",
    "2. Network",
    "3. Training",
    "4. Live prediction",
    "5. Experiments"
])


# ============================================================
# 13. DATASET TAB
# ============================================================

with tab_data:

    st.subheader("Dataset preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total observations", len(df))
    c2.metric("Training rows", len(train_df))
    c3.metric("Validation rows", len(val_df))
    c4.metric("Testing rows", len(test_df))

    st.caption(
        "machine_id is an identifier and is excluded "
        "from the neural-network inputs."
    )

    st.subheader("Input feature distributions")

    dist_cols = st.columns(3)

    for col, container in zip(FEATURES, dist_cols):

        fig = px.histogram(
            df,
            x=col,
            title=col,
            nbins=20
        )

        container.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Alert frequencies")

    freq = pd.DataFrame({
        "Alert": [
            "Overheat = 0",
            "Overheat = 1",
            "Fault = 0",
            "Fault = 1"
        ],
        "Count": [
            int((df.overheat_alert == 0).sum()),
            int((df.overheat_alert == 1).sum()),
            int((df.fault_alert == 0).sum()),
            int((df.fault_alert == 1).sum())
        ]
    })

    st.plotly_chart(
        px.bar(
            freq,
            x="Alert",
            y="Count",
            title="Frequency of each target value"
        ),
        use_container_width=True
    )

    combos = (
        df.groupby(TARGETS)
        .size()
        .reset_index(name="count")
    )

    combos["Combination"] = combos.apply(
        lambda r: (
            f"({int(r.overheat_alert)}, "
            f"{int(r.fault_alert)})"
        ),
        axis=1
    )

    st.write(
        "Counts for the four possible pairs of alerts:"
    )

    st.dataframe(
        combos[["Combination", "count"]],
        hide_index=True
    )

    st.info(
        "The scaler is fitted only on the training records. "
        "The same training means and standard deviations "
        "are then applied to validation, test and manual inputs."
    )


# ============================================================
# 14. NETWORK TAB
# ============================================================

with tab_network:

    st.subheader("Network architecture")

    st.plotly_chart(
        network_diagram(),
        use_container_width=True
    )

    st.write(
        "Hidden activation:",
        activation,
        "| Output activation: Sigmoid",
        "| Loss: Binary cross-entropy",
        "| Optimizer: SGD"
    )

    st.markdown("""
    **Weight matrix shapes**

    - Input → Hidden 1: 3 × 5
    - Hidden 1 → Hidden 2: 5 × 4
    - Hidden 2 → Output: 4 × 2

    There are two sigmoid outputs because overheating
    and fault are independent alerts. Both may be
    predicted as positive at the same time.
    """)


# ============================================================
# 15. TRAINING TAB
# ============================================================

with tab_training:

    st.subheader("Train the network")

    if reset_button:

        st.session_state.pop("trained_model", None)
        st.session_state.pop("training_history", None)
        st.session_state.pop("run_settings", None)
        st.session_state.pop("live_prediction", None)

        st.success(
            "The trained model has been reset."
        )

    if train_button:

        with st.spinner(
            "Training the neural network. Please wait..."
        ):

            model, history = train_network(
                X_train,
                y_train,
                X_val,
                y_val,
                float(learning_rate),
                int(epochs),
                activation
            )

            st.session_state["trained_model"] = model
            st.session_state["training_history"] = history

            st.session_state["run_settings"] = {
                "learning_rate": learning_rate,
                "epochs": epochs,
                "activation": activation
            }

            st.session_state.pop("live_prediction", None)

        st.success("Training completed.")

    if "trained_model" not in st.session_state:

        st.warning(
            "No trained model yet. Choose the settings "
            "in the sidebar and click Train / Retrain model."
        )

    else:

        model = st.session_state["trained_model"]
        hist = st.session_state["training_history"]
        settings = st.session_state["run_settings"]

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=hist.epoch,
                y=hist.training_loss,
                mode="lines",
                name="Training loss"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=hist.epoch,
                y=hist.validation_loss,
                mode="lines",
                name="Validation loss"
            )
        )

        fig.update_layout(
            title="Actual training history",
            xaxis_title="Epoch",
            yaxis_title="Binary cross-entropy loss"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        train_eval = evaluate(
            model,
            X_train,
            y_train
        )

        val_eval = evaluate(
            model,
            X_val,
            y_val
        )

        test_eval = evaluate(
            model,
            X_test,
            y_test
        )

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "Final training loss",
            f"{hist.training_loss.iloc[-1]:.4f}"
        )

        m2.metric(
            "Final validation loss",
            f"{hist.validation_loss.iloc[-1]:.4f}"
        )

        m3.metric(
            "Validation accuracy",
            f"{val_eval['accuracy']:.3f}"
        )

        st.write(
            f"Run settings: learning rate = "
            f"{settings['learning_rate']}, "
            f"epochs = {settings['epochs']}, "
            f"activation = {settings['activation']}, "
            f"seed = {SEED}."
        )

        st.subheader("Held-out test-set performance")

        t1, t2 = st.columns(2)

        t1.metric(
            "Test binary cross-entropy",
            f"{test_eval['loss']:.4f}"
        )

        t2.metric(
            "Test binary accuracy",
            f"{test_eval['accuracy']:.3f}"
        )

        if (
            hist.validation_loss.iloc[-1]
            > hist.validation_loss.min() + 0.02
        ):

            st.warning(
                "Validation loss reached a lower value earlier "
                "and later increased. This may indicate overfitting."
            )

        elif (
            hist.validation_loss.iloc[-1]
            < hist.validation_loss.iloc[0]
        ):

            st.success(
                "Validation loss decreased overall, suggesting "
                "that the model learned useful patterns "
                "on the validation data."
            )

        else:

            st.info(
                "Validation loss did not decrease substantially. "
                "Try another learning rate or activation "
                "and compare the curves."
            )

        st.caption(
            "Binary accuracy is the fraction of all individual "
            "target labels correctly classified at the 0.5 threshold."
        )


# ============================================================
# 16. LIVE PREDICTION TAB
# ============================================================

with tab_prediction:

    st.subheader(
        "Predict alerts for a new machine reading"
    )

    if "trained_model" not in st.session_state:

        st.warning(
            "Train a model first in the Training tab."
        )

    else:

        defaults = df[FEATURES].median()
        mins = df[FEATURES].min()
        maxs = df[FEATURES].max()

        vals = []

        for feature, label in zip(
            FEATURES,
            [
                "Temperature (°C)",
                "Vibration (mm/s)",
                "Pressure (kPa)"
            ]
        ):

            vals.append(
                st.number_input(
                    label,
                    min_value=float(mins[feature]),
                    max_value=float(maxs[feature]),
                    value=float(defaults[feature]),
                    format="%.3f",
                    key=f"prediction_{feature}"
                )
            )

        if st.button(
            "Predict alerts",
            type="primary"
        ):

            raw = np.array(
                vals,
                dtype=np.float32
            ).reshape(1, -1)

            scaled = scaler.transform(raw)

            model = st.session_state["trained_model"]
            model.eval()

            with torch.no_grad():

                details = model.forward_details(
                    torch.tensor(
                        scaled,
                        dtype=torch.float32
                    )
                )

            probabilities = (
                details["prediction"]
                .detach()
                .cpu()
                .numpy()[0]
            )

            # Save results so they remain visible after reruns

            st.session_state["live_prediction"] = {
                "raw": raw[0].copy(),
                "scaled": scaled[0].copy(),
                "probabilities": probabilities.copy(),
                "details": {
                    key: value.detach().cpu().numpy()[0].copy()
                    for key, value in details.items()
                }
            }

        # Display stored prediction if available

        if "live_prediction" in st.session_state:

            result = st.session_state["live_prediction"]

            raw_values = result["raw"]
            input_values = result["scaled"]
            probabilities = result["probabilities"]
            detail_values = result["details"]

            model = st.session_state["trained_model"]

            # --------------------------------------------
            # PREDICTION RESULTS
            # --------------------------------------------

            st.subheader("Prediction results")

            p1, p2 = st.columns(2)

            p1.metric(
                "Overheat probability",
                f"{probabilities[0] * 100:.1f}%"
            )

            p2.metric(
                "Fault probability",
                f"{probabilities[1] * 100:.1f}%"
            )

            st.write("Decision threshold: 0.50 (50%).")

            st.write(
                "**Overheat alert:**",
                "YES" if probabilities[0] >= 0.5 else "NO"
            )

            st.write(
                "**Fault alert:**",
                "YES" if probabilities[1] >= 0.5 else "NO"
            )

            # --------------------------------------------
            # NUMERICAL FORWARD PROPAGATION
            # --------------------------------------------

            st.divider()

            st.subheader(
                "Numerical Forward Propagation Calculation"
            )

            st.write(
                "This section demonstrates how the three "
                "sensor inputs pass through the neural network "
                "using weights, biases and activation functions."
            )

            # Actual values from the trained network

            z1_values = detail_values["z1"]
            a1_values = detail_values["a1"]

            z2_values = detail_values["z2"]
            a2_values = detail_values["a2"]

            z3_values = detail_values["z3"]

            # --------------------------------------------
            # 1. INPUT VALUES
            # --------------------------------------------

            st.markdown("#### 1. Original and standardized input values")

            input_table = pd.DataFrame({
                "Sensor feature": FEATURES,
                "Original input": raw_values,
                "Standardized input": input_values
            })

            st.dataframe(
                input_table.round(4),
                hide_index=True,
                use_container_width=True
            )

            # --------------------------------------------
            # 2. FIRST HIDDEN NEURON WEIGHTS
            # --------------------------------------------

            st.markdown(
                "#### 2. First hidden neuron's weights and contributions"
            )

            first_neuron_weights = (
                model.fc1.weight[0]
                .detach()
                .cpu()
                .numpy()
            )

            first_neuron_bias = float(
                model.fc1.bias[0]
                .detach()
                .cpu()
                .item()
            )

            weighted_inputs = (
                input_values * first_neuron_weights
            )

            weight_table = pd.DataFrame({
                "Input feature": FEATURES,
                "Standardized input": input_values,
                "Weight": first_neuron_weights,
                "Weighted contribution": weighted_inputs
            })

            st.dataframe(
                weight_table.round(4),
                hide_index=True,
                use_container_width=True
            )

            st.write(
                "**First hidden neuron bias:**",
                round(first_neuron_bias, 4)
            )

            # --------------------------------------------
            # 3. WEIGHTED SUM
            # --------------------------------------------

            st.markdown("#### 3. Weighted sum calculation")

            calculated_z1 = float(
                np.sum(weighted_inputs) + first_neuron_bias
            )

            formula = (
                f"z1 = ({input_values[0]:.4f} × "
                f"{first_neuron_weights[0]:.4f}) + "
                f"({input_values[1]:.4f} × "
                f"{first_neuron_weights[1]:.4f}) + "
                f"({input_values[2]:.4f} × "
                f"{first_neuron_weights[2]:.4f}) + "
                f"({first_neuron_bias:.4f})"
            )

            st.code(formula)

            st.metric(
                "Calculated weighted sum (z1)",
                f"{calculated_z1:.4f}"
            )

            st.caption(
                "The weighted sum is calculated by multiplying "
                "each standardized input by its corresponding "
                "weight, then adding the bias."
            )

            # --------------------------------------------
            # 4. ACTIVATION FUNCTION
            # --------------------------------------------

            st.markdown("#### 4. Activation function")

            if model.activation_name == "ReLU":

                activation_formula = (
                    f"a1 = max(0, {calculated_z1:.4f})"
                )

            else:

                activation_formula = (
                    f"a1 = 1 / (1 + exp(-({calculated_z1:.4f})))"
                )

            st.code(activation_formula)

            st.metric(
                f"First neuron activation ({model.activation_name})",
                f"{float(a1_values[0]):.4f}"
            )

            # --------------------------------------------
            # 5. FIRST HIDDEN LAYER
            # --------------------------------------------

            st.markdown(
                "#### 5. First hidden layer: 5 neurons"
            )

            hidden1_table = pd.DataFrame({
                "Neuron": [
                    f"H1-{i}" for i in range(1, 6)
                ],
                "Weighted sum (z)": z1_values,
                "Activation (a)": a1_values
            })

            st.dataframe(
                hidden1_table.round(4),
                hide_index=True,
                use_container_width=True
            )

            # --------------------------------------------
            # 6. SECOND HIDDEN LAYER
            # --------------------------------------------

            st.markdown(
                "#### 6. Second hidden layer: 4 neurons"
            )

            hidden2_table = pd.DataFrame({
                "Neuron": [
                    f"H2-{i}" for i in range(1, 5)
                ],
                "Weighted sum (z)": z2_values,
                "Activation (a)": a2_values
            })

            st.dataframe(
                hidden2_table.round(4),
                hide_index=True,
                use_container_width=True
            )

            # --------------------------------------------
            # 7. OUTPUT LAYER
            # --------------------------------------------

            st.markdown("#### 7. Final output layer")

            output_table = pd.DataFrame({
                "Output": [
                    "Overheat alert",
                    "Fault alert"
                ],
                "Weighted sum (z)": z3_values,
                "Sigmoid probability": probabilities,
                "Decision": [
                    "YES" if probabilities[0] >= 0.5 else "NO",
                    "YES" if probabilities[1] >= 0.5 else "NO"
                ]
            })

            st.dataframe(
                output_table.round(4),
                hide_index=True,
                use_container_width=True
            )

            st.info(
                "All displayed numerical values come from the "
                "trained network's actual forward pass. The hidden "
                "layers use the selected activation function, "
                "either ReLU or Sigmoid. The output layer uses Sigmoid."
            )

            st.caption(
                "These predictions are generated from the supplied "
                "synthetic dataset and are intended for learning "
                "and demonstration, not real machine-safety decisions."
            )


# ============================================================
# 17. EXPERIMENTS TAB
# ============================================================

with tab_experiments:

    st.subheader("Neural Network Experiments")

    st.write(
        "All experiments use the same training, validation "
        "and test split, fixed seed (42), 3–5–4–2 architecture "
        "and SGD optimizer. Each experiment starts with "
        "fresh model weights."
    )

    # --------------------------------------------
    # EXPERIMENT 1: LEARNING RATE
    # --------------------------------------------

    st.subheader(
        "Experiment 1: Learning-rate comparison"
    )

    st.write(
        "Compare learning rates 0.001, 0.01 and 0.1 "
        "using ReLU activation and 100 epochs."
    )

    if st.button(
        "Run three learning-rate experiments",
        type="primary"
    ):

        rows = []

        progress = st.progress(0)

        for i, lr in enumerate([0.001, 0.01, 0.1]):

            exp_model, exp_hist = train_network(
                X_train,
                y_train,
                X_val,
                y_val,
                lr,
                100,
                "ReLU",
                seed=SEED
            )

            val_result = evaluate(
                exp_model,
                X_val,
                y_val
            )

            rows.append({
                "Learning rate": lr,
                "Epochs": 100,
                "Activation": "ReLU",
                "Training loss": round(
                    float(exp_hist.training_loss.iloc[-1]), 4
                ),
                "Validation loss": round(
                    float(exp_hist.validation_loss.iloc[-1]), 4
                ),
                "Validation accuracy": round(
                    float(val_result["accuracy"]), 4
                )
            })

            progress.progress((i + 1) / 3)

        st.session_state["experiment_results"] = pd.DataFrame(rows)

        st.success(
            "Learning-rate experiments completed."
        )

    if "experiment_results" in st.session_state:

        st.dataframe(
            st.session_state["experiment_results"],
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            st.session_state["experiment_results"].set_index(
                "Learning rate"
            )[
                ["Training loss", "Validation loss"]
            ]
        )

        st.download_button(
            "Download learning-rate results (CSV)",
            st.session_state["experiment_results"].to_csv(index=False),
            file_name="learning_rate_results.csv",
            mime="text/csv"
        )

    # --------------------------------------------
    # EXPERIMENT 2: ACTIVATION FUNCTION
    # --------------------------------------------

    st.divider()

    st.subheader(
        "Experiment 2: Activation-function comparison"
    )

    st.write(
        "Compare ReLU and Sigmoid using a learning rate "
        "of 0.01 and 100 epochs."
    )

    if st.button(
        "Run activation-function experiments"
    ):

        rows = []

        progress = st.progress(0)

        for i, act in enumerate(["ReLU", "Sigmoid"]):

            exp_model, exp_hist = train_network(
                X_train,
                y_train,
                X_val,
                y_val,
                0.01,
                100,
                act,
                seed=SEED
            )

            val_result = evaluate(
                exp_model,
                X_val,
                y_val
            )

            rows.append({
                "Activation": act,
                "Learning rate": 0.01,
                "Epochs": 100,
                "Training loss": round(
                    float(exp_hist.training_loss.iloc[-1]), 4
                ),
                "Validation loss": round(
                    float(exp_hist.validation_loss.iloc[-1]), 4
                ),
                "Validation accuracy": round(
                    float(val_result["accuracy"]), 4
                )
            })

            progress.progress((i + 1) / 2)

        st.session_state["activation_results"] = pd.DataFrame(rows)

        st.success(
            "Activation-function experiments completed."
        )

    if "activation_results" in st.session_state:

        st.dataframe(
            st.session_state["activation_results"],
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            st.session_state["activation_results"].set_index(
                "Activation"
            )[
                ["Training loss", "Validation loss"]
            ]
        )

        st.download_button(
            "Download activation results (CSV)",
            st.session_state["activation_results"].to_csv(index=False),
            file_name="activation_results.csv",
            mime="text/csv"
        )

    # --------------------------------------------
    # EXPERIMENT 3: EPOCH COMPARISON
    # --------------------------------------------

    st.divider()

    st.subheader(
        "Experiment 3: Epoch comparison"
    )

    st.write(
        "Compare 20, 100 and 300 epochs using "
        "a learning rate of 0.01 and ReLU activation."
    )

    if st.button(
        "Run epoch experiments"
    ):

        rows = []

        progress = st.progress(0)

        for i, epoch_count in enumerate([20, 100, 300]):

            exp_model, exp_hist = train_network(
                X_train,
                y_train,
                X_val,
                y_val,
                0.01,
                epoch_count,
                "ReLU",
                seed=SEED
            )

            val_result = evaluate(
                exp_model,
                X_val,
                y_val
            )

            rows.append({
                "Epochs": epoch_count,
                "Learning rate": 0.01,
                "Activation": "ReLU",
                "Training loss": round(
                    float(exp_hist.training_loss.iloc[-1]), 4
                ),
                "Validation loss": round(
                    float(exp_hist.validation_loss.iloc[-1]), 4
                ),
                "Validation accuracy": round(
                    float(val_result["accuracy"]), 4
                )
            })

            progress.progress((i + 1) / 3)

        st.session_state["epoch_results"] = pd.DataFrame(rows)

        st.success(
            "Epoch experiments completed."
        )

    if "epoch_results" in st.session_state:

        st.dataframe(
            st.session_state["epoch_results"],
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            st.session_state["epoch_results"].set_index(
                "Epochs"
            )[
                ["Training loss", "Validation loss"]
            ]
        )

        st.download_button(
            "Download epoch results (CSV)",
            st.session_state["epoch_results"].to_csv(index=False),
            file_name="epoch_results.csv",
            mime="text/csv"
        )

    st.info(
        "Compare validation loss and validation accuracy. "
        "More epochs do not always improve performance on unseen data. "
        "Check whether validation loss starts increasing while "
        "training loss decreases."
    )