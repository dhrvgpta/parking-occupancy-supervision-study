import torch
import open_clip
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tqdm import tqdm
from dataset import ParkingSpaceDataset, extractPathMetadata


def getDevice():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def evaluateClipZeroShot(datasetRoot, testLots, weatherFilter=None):
    device = getDevice()

    model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')
    model = model.to(device).eval()

    tokenizer = open_clip.get_tokenizer('ViT-B-32')
    textTokens = tokenizer([
        "a photo of an empty parking space with no car",
        "a photo of an occupied parking space with a car parked in it"
    ]).to(device)

    with torch.no_grad():
        textFeatures = model.encode_text(textTokens)
        textFeatures = textFeatures / textFeatures.norm(dim=-1, keepdim=True)

    testDataset = ParkingSpaceDataset(datasetRoot, testLots, transform=preprocess)
    if len(testDataset) == 0:
        return None, []

    testLoader = DataLoader(testDataset, batch_size=256, shuffle=False,
                            num_workers=4 if device.type == 'cuda' else 0,
                            pin_memory=device.type == 'cuda')

    allRecords = []
    sampleIndex = 0

    with torch.no_grad():
        for images, labels in tqdm(testLoader, desc="  CLIP inference"):
            imageFeatures = model.encode_image(images.to(device))
            imageFeatures = imageFeatures / imageFeatures.norm(dim=-1, keepdim=True)
            similarities = imageFeatures @ textFeatures.T
            probabilities = torch.softmax(similarities, dim=-1)
            predictions = probabilities.argmax(dim=-1).cpu()
            confidences = probabilities.max(dim=-1).values.cpu()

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

    trueLabels = [record['trueLabel'] for record in allRecords]
    predictedLabels = [record['predictedLabel'] for record in allRecords]

    metrics = {
        'accuracy': accuracy_score(trueLabels, predictedLabels),
        'precision': precision_score(trueLabels, predictedLabels),
        'recall': recall_score(trueLabels, predictedLabels),
        'f1': f1_score(trueLabels, predictedLabels),
        'count': len(allRecords)
    }

    return metrics, allRecords
