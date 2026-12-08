# Healthcare Assistant

Project built with PyTorch and Streamlit. It looks at patient details, chest X-rays, glucose readings and clinical notes.


## How to run

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The trained models are already in each module's `saved/` folder, so you don't need to train anything first.

## Folder structure

```
app.py                  Home page
pages/                  One Streamlit page per feature
data/                   Framingham CSV, glucose readings and sample X-rays
module_1/               Risk prediction (ANN)
module_2/               X-ray classifier (basic CNN)
module_3/               Glucose trends (LSTM)
module_4/               Synthetic X-rays (cGAN)
module_5/               Clinical note summary (FLAN-T5)
module_6/               X-ray classifier (pretrained ResNet18)
```

Inside a module:

- `model.py`: the neural network
- `training/`: the notebook with preprocessing, training, evaluation and plots
- `saved/`: the trained model
- `inference.py`: loads the model and makes predictions (used by the app)

Module 5 uses a pretrained model without training, so it only has `inference.py`, the sample notes and a demo notebook. Module 6 is shown on the same page as Module 2 so the two models can be compared.

To train again, run the notebooks in order. Module 6 needs Module 2 first. On a laptop CPU, Module 4 takes about 30 minutes and Module 6 about 10 minutes. The others are much faster.

## How it works and results

All results are on test data that was not used for training.

### 1. Risk prediction
- **Data:** Framingham, 4,240 patients. Missing values are filled with the median and features are scaled.
- **Model:** ANN with two hidden layers. It predicts the 10-year risk of heart disease.
- **Result:** ROC AUC 0.695. With a 21% risk threshold it finds 47% of the patients who get heart disease, and 28% of its warnings are correct.
- Only 15% of patients have heart disease, so accuracy (74%) is not a good measure here. Always answering "no" would score 85%.

### 2 and 6. X-ray classification
- **Data:** PneumoniaMNIST, 5,856 chest X-rays of 28x28 pixels.
- **Models:** a small CNN trained from zero, and a ResNet18 pretrained on ImageNet where only the last block and output layer are trained.

| Model | Accuracy | F1 score | ROC AUC | Pneumonia found | Normal found |
|---|---|---|---|---|---|
| Basic CNN | 0.857 | 0.896 | 0.933 | 0.985 | 0.645 |
| ResNet18 | 0.849 | 0.891 | 0.951 | 0.987 | 0.620 |

- ResNet18 has a better ROC AUC, so it ranks the images better. At the normal 50% cutoff its accuracy is about the same as the basic CNN (slightly lower).
- Both models find almost all pneumonia cases but call more than a third of normal X-rays pneumonia. The sample `normal_1.png` shows this mistake.
- A likely reason the pretrained model doesn't help more is that 28x28 images contain little detail.

### 3. Health trends
- **Data:** real glucose readings from people with diabetes (AIM-94 dataset, provided by Michael Kahn, MD, PhD, Washington University, St. Louis, MO). Broken rows are removed and the readings are averaged per day.
- The dataset has 70 files, but many overlap with identical readings, so they are the same person. We joined them into 20 likely people (3,625 days) and split by person: 12 training, 4 validation, 4 test. The joining is based on dates because the files have no patient IDs.
- **Model:** LSTM that uses the last 14 days to predict the next one, as a difference from the person's own 14-day average. A straight line gives the trend (rising, stable or falling). Small slopes that could be chance count as stable.
- **Result:** average error over 453 seven-day forecasts on the test people:

| Method | Average error (mg/dL) |
|---|---|
| LSTM | 32.15 |
| Repeat the last day | 40.86 |
| Average of the last 14 days | 31.81 |

- The LSTM is clearly better than repeating the last day, but about the same as a simple 14-day average (slightly worse).
- Our first version predicted the glucose value directly and had an error of 38.75. Its forecasts were far too high for people with low glucose, because it pulled them towards the training average. We changed the model after seeing this on the test people.
- Daily glucose also depends on food, insulin and exercise, which the model does not see.

### 4. Synthetic data
- **Data:** PneumoniaMNIST training images (1,214 normal and 3,494 pneumonia). Normal images are picked more often so both classes are seen equally.
- **Model:** a conditional GAN (cGAN). A generator turns random noise and a class label into a 28x28 X-ray, and a discriminator tries to tell real from generated images. The label lets us choose normal or pneumonia.
- **Result:** the images have the shape of a chest X-ray and the two classes look different, but they are grainier than real ones.
- The images are a little less varied than real ones (average pixel distance 8.3 to 8.6, real 9.5). They are not closer to the training images than real validation images are, so we found no sign of copying.
- We trained the basic CNN on each dataset and tested it on real X-rays (average of three runs):

| Training data | ROC AUC |
|---|---|
| Real only | 0.943 |
| Synthetic only | 0.915 |
| Real + synthetic | 0.947 |

The synthetic X-rays contain useful patterns. Adding them to the real data made almost no difference: 0.004 is about as much as the score changes between runs.

### 5. Clinical notes
- **Data:** five made-up notes.
- **Model:** pretrained FLAN-T5. It answers one question for each field (patient, symptoms, diagnosis, treatment, follow-up) and writes a short summary.
- **Result:** checked by reading the five outputs. Most fields are correct, but it sometimes leaves out details such as the dose.
