import json
import os
from pathlib import Path
from PIL import Image
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

SPLITS = {
    'train': './train',
    'valid': './valid',
    'test': './test'
}
OUTPUT_ROOT = Path('./PKLotSegmented')
EMPTY_CATEGORY_ID = 1
OCCUPIED_CATEGORY_ID = 2
MIN_CROP_SIZE = 20
NUM_WORKERS = max(1, os.cpu_count() - 2)


def processSingleAnnotation(args):
    annotationId, imageFileName, splitDirectory, categoryId, bbox, outputOccupied, outputEmpty = args

    imagePath = Path(splitDirectory) / imageFileName
    if not imagePath.exists():
        return 'skipped'

    x, y, width, height = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    if width < MIN_CROP_SIZE or height < MIN_CROP_SIZE:
        return 'skipped'

    try:
        image = Image.open(imagePath).convert('RGB')
        imageWidth, imageHeight = image.size
        x2 = min(x + width, imageWidth)
        y2 = min(y + height, imageHeight)
        crop = image.crop((x, y, x2, y2))

        outputFileName = f"{annotationId}_{imageFileName}"
        if categoryId == OCCUPIED_CATEGORY_ID:
            crop.save(Path(outputOccupied) / outputFileName)
            return 'occupied'
        else:
            crop.save(Path(outputEmpty) / outputFileName)
            return 'empty'
    except Exception:
        return 'skipped'


def convertSplit(splitName, splitDirectory):
    annotationPath = Path(splitDirectory) / '_annotations.coco.json'
    if not annotationPath.exists():
        print(f"  No annotations found at {annotationPath}, skipping.")
        return

    with open(annotationPath) as annotationFile:
        cocoData = json.load(annotationFile)

    imageIdToFileName = {image['id']: image['file_name'] for image in cocoData['images']}

    outputOccupied = str(OUTPUT_ROOT / splitName / 'Occupied')
    outputEmpty = str(OUTPUT_ROOT / splitName / 'Empty')
    Path(outputOccupied).mkdir(parents=True, exist_ok=True)
    Path(outputEmpty).mkdir(parents=True, exist_ok=True)

    tasks = []
    for annotation in cocoData['annotations']:
        categoryId = annotation['category_id']
        if categoryId not in (EMPTY_CATEGORY_ID, OCCUPIED_CATEGORY_ID):
            continue
        tasks.append((
            annotation['id'],
            imageIdToFileName[annotation['image_id']],
            splitDirectory,
            categoryId,
            annotation['bbox'],
            outputOccupied,
            outputEmpty
        ))

    occupiedCount = 0
    emptyCount = 0
    skippedCount = 0

    print(f"  {splitName}: processing {len(tasks)} annotations with {NUM_WORKERS} workers...")
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = {executor.submit(processSingleAnnotation, task): task for task in tasks}
        for future in tqdm(as_completed(futures), total=len(tasks), desc=f"  {splitName}"):
            result = future.result()
            if result == 'occupied':
                occupiedCount += 1
            elif result == 'empty':
                emptyCount += 1
            else:
                skippedCount += 1

    print(f"  {splitName}: {occupiedCount} occupied, {emptyCount} empty, {skippedCount} skipped")


if __name__ == '__main__':
    OUTPUT_ROOT.mkdir(exist_ok=True)
    for splitName, splitDirectory in SPLITS.items():
        print(f"\nConverting {splitName}...")
        convertSplit(splitName, splitDirectory)
    print("\nDone. Structure:")
    for splitPath in sorted(OUTPUT_ROOT.rglob('*')):
        if splitPath.is_dir():
            count = len(list(splitPath.glob('*.jpg')))
            print(f"  {splitPath}: {count} images")
