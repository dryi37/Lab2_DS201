import torch
from torch.utils.data import Dataset
import idx2numpy
import os
import numpy as np

def collate_fn(batch):
    images, labels = zip(*batch)
    images = torch.stack(images, dim=0)
    labels = torch.tensor(labels, dtype=torch.long)
    return images, labels

class MNISTDataset(Dataset):
    def __init__(self, root, train=True):
        
        self.root = root
        self.train = train

        if self.train:
            self.images_file = os.path.join(self.root, 'train-images-idx3-ubyte')
            self.labels_file = os.path.join(self.root, 'train-labels-idx1-ubyte')
        else:
            self.images_file = os.path.join(self.root, 't10k-images-idx3-ubyte')
            self.labels_file = os.path.join(self.root, 't10k-labels-idx1-ubyte')

        self.images = idx2numpy.convert_from_file(self.images_file)
        self.labels = idx2numpy.convert_from_file(self.labels_file)

    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, index):
        image = self.images[index]
        label = int(self.labels[index])

        image = torch.tensor(image, dtype=torch.float32).unsqueeze(0)
        
        return image, label