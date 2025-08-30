# Text Classification with TensorFlow

This project demonstrates how to build a text classification model using **TensorFlow**, **TensorFlow Hub**, and **TensorFlow Datasets**.  
The model is trained on the **IMDB Reviews dataset** for sentiment analysis (positive/negative review classification).

---

## 📌 Features
- Uses **pre-trained text embeddings** from [TensorFlow Hub](https://tfhub.dev/) (`gnews-swivel-20dim` or `nnlm-en-dim50`).
- Loads and preprocesses the **IMDB Reviews** dataset via `tensorflow-datasets`.
- Builds a **Sequential neural network**:
  - Embedding Layer (from TF-Hub)
  - Dense hidden layer with ReLU activation
  - Dense output layer for binary classification
- Trains and evaluates the model with training, validation, and test splits.

---

## 📂 Project Structure
```
.
├── b7240b9e-5e22-49b0-a35f-f78b67bf40fe.ipynb   # Jupyter Notebook with full workflow
├── README.md                                   # Project documentation
└── requirements.txt                            # Dependencies (TensorFlow 2.15, TF-Hub, TFDS, etc.)
```

---

## 🚀 Setup & Installation

### 1. Create Virtual Environment
```bash
python -m venv .venv
source .venv/bin/activate    # Linux / macOS
.venv\Scripts\activate       # Windows
```

### 2. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**requirements.txt** (recommended versions for compatibility):
```
tensorflow==2.15.0
keras==2.15.0
tensorflow-hub==0.16.1
tensorflow-datasets==4.9.4
protobuf==3.20.*
numpy
matplotlib
```

---

## 📝 Usage

### Run the Notebook
1. Open Jupyter or VSCode and load the notebook:
   ```bash
   jupyter notebook b7240b9e-5e22-49b0-a35f-f78b67bf40fe.ipynb
   ```
2. Execute the cells step by step:
   - **Data Exploration**
   - **Embedding**
   - **Sequential Model Creation**
   - **Training & Evaluation**

---

## 📊 Example Workflow

```python
import tensorflow as tf
import tensorflow_hub as hub
import tensorflow_datasets as tfds

# Load dataset
train_data, val_data, test_data = tfds.load(
    name="imdb_reviews",
    split=('train[:60%]', 'train[60%:]', 'test'),
    as_supervised=True
)

# Load embedding from TF-Hub
embedding = "https://tfhub.dev/google/tf2-preview/gnews-swivel-20dim/1"
hub_layer = hub.KerasLayer(embedding, input_shape=[], dtype=tf.string, trainable=True)

# Build Sequential model
model = tf.keras.Sequential([
    hub_layer,
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(1)
])

model.compile(optimizer='adam',
              loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
              metrics=['accuracy'])

history = model.fit(train_data.batch(512),
                    validation_data=val_data.batch(512),
                    epochs=5)
```

---

## ✅ Results
- Trains on **60% of IMDB dataset**
- Validates on **20%**
- Tests on **20%**
- Achieves **~85–90% accuracy** with pretrained embeddings

---

## 📌 Notes
- Works best with **TensorFlow 2.15.x** + **Keras 2.15.x** (due to TF-Hub compatibility).
- If using newer TensorFlow (2.19+), patching may be needed due to API changes in `add_weight`.

---

## 📜 License
This project is for educational purposes only.
