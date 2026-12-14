from pathlib import Path
import matplotlib.pyplot as plt

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "digit-recognizer"

dataset = pd.read_csv(DATA_DIR / "train.csv")
print (dataset. shape)

print (dataset.head() )

# Separating input values from labels.
y_train = dataset['label']
x_train = dataset.drop('label', axis=1)

image = x_train.iloc[8].values
image = image.reshape(28, 28)
plt.imshow(image, cmap='gray')
plt.title(f"Label: {y_train.iloc[8]}")
plt.show()