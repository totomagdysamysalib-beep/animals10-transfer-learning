# Animals-10 Image Classification

Transfer learning with a pretrained **EfficientNet-B0** in **PyTorch** to classify images of 10 animals.

## Results

| Metric   | Train  | Test       |
|----------|--------|------------|
| Accuracy | 94.32% | **95.93%** |
| Loss     | 0.1814 | 0.1409     |

*After 5 epochs, training only the classifier head.*

## Dataset

[Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10) from Kaggle, split 80/20 (train/test) with stratification.

**Classes:** Dog, Horse, Elephant, Butterfly, Chicken, Cat, Cow, Sheep, Spider, Squirrel

*The dataset folders use Italian class names.*

## Approach

1. Loaded EfficientNet-B0 with ImageNet weights
2. Froze the feature extractor
3. Replaced the classifier with `Dropout(0.2)` + `Linear(1280, 10)`
4. Trained with Adam (lr = 0.001), CrossEntropyLoss, batch size 32

## What I Learned

- Applying transfer learning: freezing a pretrained model and training a new classifier head
- Using ready-made Python modules, such as `engine.py` and `data_setup.py`, instead of rewriting the code in every notebook
- Organizing my own code into reusable modules like them

## How to Run

Open the notebook in Google Colab, enable a GPU (**Runtime > Change runtime type**), and run all cells.
