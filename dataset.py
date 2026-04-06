import random
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset


def extractPathMetadata(imagePath):
    parts = Path(imagePath).parts
    return {'lot': parts[-3], 'weather': 'Unknown'}


class ParkingSpaceDataset(Dataset):
    def __init__(self, rootDirectory, lots, transform=None, samplesPerClass=None, randomSeed=42, weatherFilter=None):
        self.transform = transform
        occupiedSamples = []
        emptySamples = []

        for lot in lots:
            lotPath = Path(rootDirectory) / lot
            if not lotPath.exists():
                raise FileNotFoundError(f"Split not found: {lotPath}")
            occupiedPath = lotPath / 'Occupied'
            emptyPath = lotPath / 'Empty'
            if occupiedPath.exists():
                for imagePath in occupiedPath.glob('*.jpg'):
                    occupiedSamples.append(str(imagePath))
            if emptyPath.exists():
                for imagePath in emptyPath.glob('*.jpg'):
                    emptySamples.append(str(imagePath))

        random.seed(randomSeed)
        random.shuffle(occupiedSamples)
        random.shuffle(emptySamples)

        if samplesPerClass is not None:
            occupiedSamples = occupiedSamples[:samplesPerClass]
            emptySamples = emptySamples[:samplesPerClass]

        self.samples = [(path, 1) for path in occupiedSamples] + [(path, 0) for path in emptySamples]
        random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        imagePath, label = self.samples[index]
        image = Image.open(imagePath).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label
