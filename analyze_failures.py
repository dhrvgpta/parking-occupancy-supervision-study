import os
import json
import torch
import torch.nn as nn
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import torchvision.transforms as transforms
import torchvision.models as models
from dataset import ParkingSpaceDataset


DATASET_ROOT = './PKLotSegmented'
TRAIN_LOTS = ['UFPR04', 'UFPR05']
TEST_LOTS = ['PUC']
OUTPUT_DIR = Path('./failure_cases')
MAX_FAILURES_PER_TYPE = 20


def getDevice():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def buildResNet18Classifier():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def trainQuickModel(device):
    trainTransform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    trainDataset = ParkingSpaceDataset(DATASET_ROOT, TRAIN_LOTS, transform=trainTransform, samplesPerClass=50)
    trainLoader = torch.utils.data.DataLoader(trainDataset, batch_size=64, shuffle=True, num_workers=0)

    model = buildResNet18Classifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossFunction = nn.CrossEntropyLoss()

    model.train()
    for _ in range(10):
        for images, labels in trainLoader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            lossFunction(model(images), labels).backward()
            optimizer.step()

    return model


def labelText(labelIndex):
    return 'Occupied' if labelIndex == 1 else 'Empty'


def addAnnotationBorder(image, isCorrect):
    borderColor = (0, 200, 0) if isCorrect else (220, 0, 0)
    bordered = Image.new('RGB', (image.width + 6, image.height + 6), borderColor)
    bordered.paste(image, (3, 3))
    return bordered


def collectFailureCases(model, device):
    testTransform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    testDataset = ParkingSpaceDataset(DATASET_ROOT, TEST_LOTS, transform=testTransform)

    falsePositives = []
    falseNegatives = []

    model.eval()
    with torch.no_grad():
        for index in range(len(testDataset)):
            imageTensor, trueLabel = testDataset[index]
            imagePath = testDataset.samples[index][0]

            prediction = model(imageTensor.unsqueeze(0).to(device)).argmax(dim=1).item()

            if prediction != trueLabel:
                originalImage = Image.open(imagePath).convert('RGB').resize((128, 128))
                failureRecord = {
                    'image': originalImage,
                    'path': imagePath,
                    'trueLabel': trueLabel,
                    'predicted': prediction
                }
                if prediction == 1 and trueLabel == 0:
                    falsePositives.append(failureRecord)
                else:
                    falseNegatives.append(failureRecord)

            if len(falsePositives) >= MAX_FAILURES_PER_TYPE and len(falseNegatives) >= MAX_FAILURES_PER_TYPE:
                break

    return falsePositives[:MAX_FAILURES_PER_TYPE], falseNegatives[:MAX_FAILURES_PER_TYPE]


def buildFailureGrid(failureRecords, title):
    if not failureRecords:
        return None

    columns = 5
    rows = (len(failureRecords) + columns - 1) // columns
    cellSize = 128
    padding = 8
    headerHeight = 40

    gridWidth = columns * (cellSize + padding) + padding
    gridHeight = rows * (cellSize + padding) + padding + headerHeight
    grid = Image.new('RGB', (gridWidth, gridHeight), (245, 245, 245))

    draw = ImageDraw.Draw(grid)
    draw.text((padding, 10), title, fill=(40, 40, 40))

    for position, record in enumerate(failureRecords):
        row = position // columns
        column = position % columns
        xOffset = padding + column * (cellSize + padding)
        yOffset = headerHeight + padding + row * (cellSize + padding)
        bordered = addAnnotationBorder(record['image'], isCorrect=False)
        bordered = bordered.resize((cellSize, cellSize))
        grid.paste(bordered, (xOffset, yOffset))

    return grid


def saveFailureSummaryJson(falsePositives, falseNegatives):
    summary = {
        'false_positives': [
            {'path': record['path'], 'true': labelText(record['trueLabel']), 'predicted': labelText(record['predicted'])}
            for record in falsePositives
        ],
        'false_negatives': [
            {'path': record['path'], 'true': labelText(record['trueLabel']), 'predicted': labelText(record['predicted'])}
            for record in falseNegatives
        ],
        'total_false_positives': len(falsePositives),
        'total_false_negatives': len(falseNegatives)
    }
    with open(OUTPUT_DIR / 'failure_summary.json', 'w') as outputFile:
        json.dump(summary, outputFile, indent=2)
    print(f"Saved: failure_summary.json")


if __name__ == '__main__':
    OUTPUT_DIR.mkdir(exist_ok=True)
    device = getDevice()
    print(f"Device: {device}")

    print("Training 50-shot model for failure analysis...")
    model = trainQuickModel(device)

    print("Collecting failure cases...")
    falsePositives, falseNegatives = collectFailureCases(model, device)

    print(f"False positives (predicted Occupied, actually Empty): {len(falsePositives)}")
    print(f"False negatives (predicted Empty, actually Occupied): {len(falseNegatives)}")

    falsePositiveGrid = buildFailureGrid(falsePositives, "Predicted: Occupied | Truth: Empty (False Positives)")
    falseNegativeGrid = buildFailureGrid(falseNegatives, "Predicted: Empty | Truth: Occupied (False Negatives)")

    if falsePositiveGrid:
        falsePositiveGrid.save(OUTPUT_DIR / 'false_positives.png')
        print("Saved: failure_cases/false_positives.png")

    if falseNegativeGrid:
        falseNegativeGrid.save(OUTPUT_DIR / 'false_negatives.png')
        print("Saved: failure_cases/false_negatives.png")

    saveFailureSummaryJson(falsePositives, falseNegatives)
    print("\nDone. Open the failure_cases/ folder to review images for the presentation.")
