# Emotion Classification from Text using LSTM (Deep Learning)

A Deep Learning-based Natural Language Processing (NLP) project that classifies human emotions from textual input.

The model is trained on labeled sentences and predicts one of the following emotions:

* sadness
* joy
* anger
* fear

---

## Project Overview

This project builds an emotion detection system using:

* Text preprocessing
* Tokenization
* Sequence padding
* Label encoding
* LSTM-based neural network
* Softmax multi-class classification

The model learns emotional patterns from text and predicts the emotional category of unseen input.

---

## Dataset Description

The dataset consists of short text sentences labeled with emotions.

Format:

text ; emotion_label

Example entries:

im feeling rather rotten so im not very ambitious right now;sadness
i left with my bouquet of red and yellow tulips under my arm feeling slightly more optimistic than when i arrived;joy
i felt anger when at the end of a telephone call;anger
i cant walk into a shop anywhere where i do not feel uncomfortable;fear

---

## Model Architecture

The neural network architecture includes:

* Embedding layer
* LSTM layer
* Dense hidden layer
* Softmax output layer

Loss Function:

* Categorical Crossentropy

Optimizer:

* Adam

Evaluation Metric:

* Accuracy

---

## Workflow

### 1. Data Preprocessing

* Load dataset
* Split text and labels
* Encode labels using LabelEncoder
* Convert text to sequences using Tokenizer
* Apply padding to maintain uniform sequence length

### 2. Model Training

* Train LSTM model on padded sequences
* Validate on test split
* Save trained model

### 3. Prediction Phase

Example inference:

```python
input_text = "he died"

input_sequence = tokenizer.texts_to_sequences([input_text])
padded_input_sequence = pad_sequences(input_sequence, maxlen=max_length)

prediction = model.predict(padded_input_sequence)
predicted_label = label_encoder.inverse_transform(
    [np.argmax(prediction[0])]
)

print(predicted_label)
```

---

## Project Structure

Emotion-Detection/
│
├── Untitled.ipynb          # Complete notebook (training + evaluation)
├── dataset.csv             # Emotion dataset
├── model.h5                # Trained model (after training)
├── tokenizer.pkl           # Saved tokenizer
├── label_encoder.pkl       # Saved label encoder
├── requirements.txt
└── README.md

---

## Installation

Clone the repository:

git clone https://github.com/harisawan115/emotion-classification.git
cd emotion-classification

Install dependencies:

pip install -r requirements.txt

Run the notebook:

jupyter notebook

Open `project.ipynb` and execute all cells.

---

## Performance

* Multi-class classification
* Uses LSTM for sequence learning
* Suitable for short-text emotion prediction
* Performs well on simple conversational inputs

---

## Limitations

* Limited dataset size affects generalization
* Struggles with sarcasm and complex context
* Not production-deployed (research prototype)

---

## Future Improvements

* Replace LSTM with BERT or DistilBERT
* Increase dataset size
* Deploy as Streamlit web app
* Convert into REST API using Flask

---

## Author

Haris Awan
Portfolio: [https://haris-awan.vercel.app](https://haris-awan.vercel.app)

---
