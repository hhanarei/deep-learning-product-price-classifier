# Product Image Classifier & Price Estimator

Deep learning project for recognizing grocery products from images and estimating the total basket price. The notebook trains and compares several convolutional neural networks on a custom image dataset of fruits and vegetables.

## Why This Project Is Interesting

Imagine a small self-checkout assistant: a user takes a product photo, the model recognizes the item, and the system returns the estimated price. This project combines computer vision classification with a simple pricing layer, turning image recognition into a practical retail workflow.

## Dataset

The dataset contains **424 custom product photos** across **18 classes**.

| Class | Images | Price |
| --- | ---: | ---: |
| apple | 20 | 400 |
| banana | 30 | 450 |
| bell pepper | 26 | 700 |
| broccoli | 26 | 900 |
| carrot | 34 | 120 |
| coconut | 12 | 1500 |
| cucumber | 25 | 350 |
| eggplant | 16 | 500 |
| kiwi | 31 | 350 |
| lemon | 30 | 300 |
| mandarin | 21 | 250 |
| onion | 17 | 120 |
| orange | 26 | 350 |
| pear | 26 | 450 |
| pineapple | 12 | 1800 |
| pomegranate | 15 | 900 |
| potato | 20 | 120 |
| tomato | 37 | 500 |

Example images from the dataset:

| Apple | Kiwi | Pomegranate | Tomato |
| --- | --- | --- | --- |
| <img src="dataset_dl/apple/IMG_7545.JPG" width="160"> | <img src="dataset_dl/kiwi/IMG_7343.jpg" width="160"> | <img src="dataset_dl/pomegranate/IMG_7308.JPG" width="160"> | <img src="dataset_dl/tomato/IMG_7505.JPG" width="160"> |

## Project Structure

```text
.
├── project.ipynb
├── prices.json
├── dataset_dl/
│   ├── apple/
│   ├── banana/
│   ├── ...
│   └── tomato/
├── requirements.txt
└── README.md
```

## Models Compared

The notebook trains and evaluates five CNN architectures:

- AlexNet
- VGG16
- ResNet50
- GoogLeNet
- MobileNetV2

The project reports accuracy, classification metrics, confusion matrices, and a final model comparison table.

## Workflow

1. Load product prices from `prices.json`.
2. Load images using `torchvision.datasets.ImageFolder`.
3. Apply resizing and data augmentation.
4. Split the dataset into train, validation, and test sets.
5. Train multiple CNN models.
6. Evaluate classification quality on the test set.
7. Predict product class from a new image.
8. Estimate product price from the predicted class.

## Run Locally

```bash
pip install -r requirements.txt
jupyter notebook project.ipynb
```

The notebook uses relative paths, so it can be run directly after cloning:

```python
dataset_path = "dataset_dl"
```

## Price Estimation

Product prices are stored in `prices.json`. After the model predicts a class, the predicted product name is used as a key in the price dictionary.

Example:

```python
product, price = predict_image(model, "dataset_dl/apple/IMG_7545.JPG")
```

## Notes About GitHub

The full image dataset is about **427 MB**. GitHub allows repositories of this size, but pushing many images can be slow. If the upload is blocked or too slow, use Git LFS or host the dataset separately on Google Drive/Kaggle and keep only a sample dataset in this repository.
