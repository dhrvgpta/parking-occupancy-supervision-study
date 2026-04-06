import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import transforms, models
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tqdm import tqdm
from dataset import ParkingSpaceDataset, extractPathMetadata


def getDevice():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def buildDataLoaderKwargs(device):
    if device.type == 'cuda':
        return {'num_workers': 8, 'pin_memory': True}
    return {'num_workers': 0, 'pin_memory': False}


def buildResNet18Classifier():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def buildTestTransform():
    return transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


def collectPredictionsWithMetadata(model, testDataset, device, dataLoaderKwargs):
    testLoader = DataLoader(testDataset, batch_size=512, shuffle=False, **dataLoaderKwargs)
    allRecords = []
    sampleIndex = 0

    model.eval()
    with torch.no_grad():
        for images, labels in tqdm(testLoader, desc="    Eval", leave=False):
            logits = model(images.to(device))
            probabilities = torch.softmax(logits, dim=1)
            predictions = probabilities.argmax(dim=1).cpu()
            confidences = probabilities.max(dim=1).values.cpu()

            for batchIndex in range(len(labels)):
                imagePath = testDataset.samples[sampleIndex][0]
                metadata = extractPathMetadata(imagePath)
                allRecords.append({
                    'imagePath': imagePath,
                    'lot': metadata['lot'],
                    'weather': metadata['weather'],
                    'trueLabel': labels[batchIndex].item(),
                    'predictedLabel': predictions[batchIndex].item(),
                    'confidence': round(confidences[batchIndex].item(), 6)
                })
                sampleIndex += 1

    return allRecords


def computeMetricsFromRecords(records):
    trueLabels = [record['trueLabel'] for record in records]
    predictedLabels = [record['predictedLabel'] for record in records]
    return {
        'accuracy': accuracy_score(trueLabels, predictedLabels),
        'precision': precision_score(trueLabels, predictedLabels),
        'recall': recall_score(trueLabels, predictedLabels),
        'f1': f1_score(trueLabels, predictedLabels),
        'count': len(records)
    }


def trainOneEpoch(model, dataLoader, optimizer, lossFunction, device):
    model.train()
    totalLoss = 0.0
    for images, labels in tqdm(dataLoader, desc="    Batch", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = lossFunction(model(images), labels)
        loss.backward()
        optimizer.step()
        totalLoss += loss.item()
    return totalLoss / len(dataLoader)


def trainAndEvaluate(datasetRoot, trainLots, testLots, samplesPerClass=None,
                     numberOfEpochs=10, randomSeed=42, checkpointPath=None,
                     weatherConditions=None):
    device = getDevice()
    print(f"  Device: {device}")
    dataLoaderKwargs = buildDataLoaderKwargs(device)

    trainTransform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    trainDataset = ParkingSpaceDataset(
        datasetRoot, trainLots, transform=trainTransform,
        samplesPerClass=samplesPerClass, randomSeed=randomSeed
    )
    testDataset = ParkingSpaceDataset(datasetRoot, testLots, transform=buildTestTransform())
    print(f"  Train: {len(trainDataset)} | Test: {len(testDataset)}")

    trainLoader = DataLoader(trainDataset, batch_size=256, shuffle=True, **dataLoaderKwargs)

    model = buildResNet18Classifier().to(device)

    if device.type == 'cuda' and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    lossFunction = nn.CrossEntropyLoss()

    for epochIndex in range(numberOfEpochs):
        epochLoss = trainOneEpoch(model, trainLoader, optimizer, lossFunction, device)
        scheduler.step()
        print(f"  Epoch {epochIndex + 1}/{numberOfEpochs} — Loss: {epochLoss:.4f}")

    if checkpointPath is not None:
        Path(checkpointPath).parent.mkdir(parents=True, exist_ok=True)
        stateDict = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
        torch.save(stateDict, checkpointPath)
        print(f"  Checkpoint saved: {checkpointPath}")

    allRecords = collectPredictionsWithMetadata(model, testDataset, device, dataLoaderKwargs)
    overallMetrics = computeMetricsFromRecords(allRecords)

    return model, overallMetrics, None, allRecords
