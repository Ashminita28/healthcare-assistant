# Healthcare Assistant

This is a healthcare assistant project built using PyTorch and Streamlit. It has six modules covering patient risk prediction, chest X-ray classification, glucose trends, synthetic X-ray generation and clinical note summarization.

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The trained models are already available in the `saved/` folders, so there is no need to train them before running the application.

## Project structure

```text
app.py                  Home page
pages/                  Streamlit pages
data/                   Datasets and sample images
module_1/               Risk prediction (ANN)
module_2/               X-ray classification (CNN)
module_3/               Glucose prediction (LSTM)
module_4/               Synthetic X-ray generation (cGAN)
module_5/               Clinical note summarization (FLAN-T5)
module_6/               X-ray classification (ResNet18)
```

Each module generally contains:

- `model.py` – Model architecture.
- `training/` – Notebook containing data preprocessing, training and evaluation.
- `saved/` – Trained model files.
- `inference.py` – Loads the trained model and makes predictions.

Module 5 uses a pretrained model, so it does not need a separate training step. It contains the inference code, sample notes and a demo notebook.

Modules 2 and 6 are available on the same Streamlit page to compare the basic CNN with ResNet18.

To train the models again, run the notebooks in order. Module 6 depends on Module 2.

## Modules and results

All evaluation results below are from test data that was kept separate from the training data.

### 1. Risk prediction (ANN)

- **Dataset:** Framingham dataset with 4,240 patient records.
- **Preprocessing:** Missing values are filled using the median, and features are scaled.
- **Model:** An ANN with two hidden layers that predicts the risk of developing heart disease within 10 years.

**Results:**

- ROC AUC: 0.695
- Accuracy: 74%
- At a 21% risk threshold, the model identifies 47% of patients who develop heart disease.
- Out of all the patients flagged as high risk, 28% actually develop heart disease.

The dataset is imbalanced, with only 15% of patients having heart disease. So accuracy alone does not tell us much. Even a model that always predicts "no heart disease" would get 85% accuracy.

### 2. Chest X-ray classification (CNN and ResNet18)

- **Dataset:** PneumoniaMNIST, containing 5,856 chest X-ray images of size 28x28 pixels.
- **Models:** A basic CNN trained from scratch and a pretrained ResNet18. For ResNet18, only the last block and output layer were trained.

**Results:**

| Model | Accuracy | F1 score | ROC AUC | Pneumonia found | Normal found |
|---|---|---|---|---|---|
| Basic CNN | 0.857 | 0.896 | 0.933 | 0.985 | 0.645 |
| ResNet18 | 0.849 | 0.891 | 0.951 | 0.987 | 0.620 |

ResNet18 has a slightly better ROC AUC, but the basic CNN performs slightly better in accuracy and F1 score.

Both models identify almost all pneumonia cases, but they also classify many normal X-rays as pneumonia. 


### 3. Glucose trend prediction (LSTM)

- **Dataset:** AIM-94 glucose dataset containing readings from people with diabetes.
- **Preprocessing:** Removed invalid rows and calculated daily average glucose readings.

The dataset contains 70 files. However, some files have overlapping dates and identical readings, so we combined them into 20 likely individuals. This was done using dates because patient IDs were not available.

Then split the data by person:
- Training: 12 people
- Validation: 4 people
- Testing: 4 people

**Model:** The LSTM uses the previous 14 days of glucose readings to predict the next day's value. Instead of predicting the full glucose value directly, it predicts the difference from the person's own 14-day average.

Also use a straight-line trend to identify whether glucose levels are rising, falling or staying stable.

**Results:**

Average error across 453 seven-day forecasts on the test data:

| Method | Average error (mg/dL) |
|---|---|
| LSTM | 32.15 |
| Repeat the last day | 40.86 |
| Average of the last 14 days | 31.81 |

The LSTM performs better than simply repeating the last reading, but its result is almost the same as using the average of the previous 14 days.
.

### 4. Synthetic X-ray generation (cGAN)

- **Dataset:** PneumoniaMNIST training images, containing 1,214 normal images and 3,494 pneumonia images.
- **Preprocessing:** Normal images are sampled more often so that the model gets an equal number of images from both classes.

**Model:** A conditional GAN (cGAN).

It has two parts:
- **Generator:** Takes random noise and a class label (normal or pneumonia) and generates a 28x28 X-ray image.
- **Discriminator:** Tries to identify whether an image is real or generated.

The class label allows us to generate images for either category.

**Results:**

The generated images look like chest X-rays, and the two classes have visible differences. However, the generated images are still grainier and less varied than real images.

Also compared the similarity between images. The average pixel distance for generated images was 8.3–8.6, compared to 9.5 for real images. Did not find evidence that the generator was simply copying training images.

Also checked whether adding synthetic images could improve the CNN's performance on real X-rays.

| Training data | ROC AUC |
|---|---|
| Real only | 0.943 |
| Synthetic only | 0.915 |
| Real + synthetic | 0.947 |

Synthetic images were able to provide useful training patterns, but adding them to real images made very little difference. The improvement of 0.004 is also within the variation seen across different runs.

### 5. Clinical note summarization (FLAN-T5)

- **Data:** Five sample clinical notes created for this project.
- **Model:** Pretrained FLAN-T5.

The model extracts information by answering separate questions about five fields:

- Patient details
- Symptoms
- Diagnosis
- Treatment
- Follow-up

It then uses the extracted information to generate a short summary.

**Results:**

Checked the five generated summaries manually. Most of the important information was extracted correctly, but some details, such as medication dosage, were occasionally missed.

### Running the notebooks again

The notebooks contain the preprocessing, model training, evaluation and result visualizations for each module.

