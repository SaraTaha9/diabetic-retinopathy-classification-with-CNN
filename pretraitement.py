import pandas as pd
import numpy as np
import matplotlib.pylab as plt

import os
from PIL import Image
from torch.utils.data import Dataset

class IDRiDDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name = self.data.iloc[idx, 0] + ".jpg"
        img_path = os.path.join(self.img_dir, img_name)

        image = Image.open(img_path).convert("RGB")

        label = self.data.iloc[idx, 1]  # DR grade

        if self.transform:
            image = self.transform(image)

        return image, label
    
from torchvision import transforms

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])



train_dataset = IDRiDDataset(
    csv_file="B. Disease Grading/B. Disease Grading/2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv",
    img_dir="B. Disease Grading/B. Disease Grading/1. Original Images/a. Training Set",
    transform=transform
)

from torch.utils.data import DataLoader

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)


#print(len(train_dataset))

image, label = train_dataset[0]

#print(image.shape)
#print(label)

import matplotlib.pyplot as plt

image, label = train_dataset[0]

# convert tensor to numpy
img = image.permute(1, 2, 0).numpy()

plt.imshow(img)
plt.title(f"Label: {label}")
plt.axis("off")
plt.show()

'''for images, labels in train_loader:
    print(images.shape)
    print(labels.shape)
    break'''


import pandas as pd

df = pd.read_csv("B. Disease Grading/B. Disease Grading/2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv")
print(df.iloc[:,1].value_counts())

