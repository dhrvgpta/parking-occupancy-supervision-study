import csv
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from clip_baseline import evaluateClipZeroShot
from train_classifier import trainAndEvaluate, computeMetricsFromRecords

DATASET_ROOT = './PKLotSegmented'
TRAIN_LOTS = ['train']
TEST_LOTS = ['test']
FEW_SHOT_SIZES = [10, 50, 100, 500]
FEW_SHOT_SEEDS = [42, 7, 123]
EPOCHS_ALL = 10
CSV_FIELDS = ['experiment', 'seed', 'lot', 'weather', 'imagePath', 'trueLabel', 'predictedLabel', 'confidence']


def averageMetrics(metricsList):
    keys = [key for key in metricsList[0].keys() if key != 'count']
    return {
        key: {
            'mean': float(np.mean([metrics[key] for metrics in metricsList])),
            'std': float(np.std([metrics[key] for metrics in metricsList]))
        }
        for key in keys
    }


def wrapScalarMetrics(metrics):
    return {key: {'mean': float(value), 'std': 0.0} for key, value in metrics.items() if key != 'count'}


def tagRecords(records, experimentName, seed):
    for record in records:
        record['experiment'] = experimentName
        record['seed'] = seed
    return records


def validateOutputConsistency(masterRecords):
    for record in masterRecords:
        assert 0.0 <= record['confidence'] <= 1.0, \
            f"Confidence out of range {record['confidence']} in {record['imagePath']}"

    for experimentKey in set(record['experiment'] for record in masterRecords):
        experimentRecords = [r for r in masterRecords if r['experiment'] == experimentKey and r['seed'] == 42]
        if not experimentRecords:
            continue
        classesPresent = set(r['trueLabel'] for r in experimentRecords)
        assert len(classesPresent) == 2, \
            f"Only one class present in {experimentKey}: {classesPresent}"

    print("✓ Consistency checks passed")


def writeMasterCsv(allRecords):
    with open('predictions.csv', 'w', newline='') as csvFile:
        writer = csv.DictWriter(csvFile, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(allRecords)
    print(f"Saved: predictions.csv ({len(allRecords)} rows)")


def runAllExperiments():
    results = {}
    masterRecords = []

    print("\n[1/6] CLIP Zero-Shot (no training)...")
    clipMetrics, clipRecords = evaluateClipZeroShot(DATASET_ROOT, TEST_LOTS)
    results['clip_0'] = wrapScalarMetrics(clipMetrics)
    tagRecords(clipRecords, 'clip_0', 0)
    masterRecords.extend(clipRecords)
    print(f"  → Accuracy: {clipMetrics['accuracy']:.4f}")

    for stepIndex, samplesPerClass in enumerate(FEW_SHOT_SIZES, start=2):
        experimentKey = f'resnet_{samplesPerClass}'
        print(f"\n[{stepIndex}/6] ResNet-18 — {samplesPerClass} samples/class ({len(FEW_SHOT_SEEDS)} seeds)...")
        seedMetricsList = []

        for seedIndex, seed in enumerate(FEW_SHOT_SEEDS):
            print(f"  Seed {seed}:")
            _, metrics, _, records = trainAndEvaluate(
                DATASET_ROOT, TRAIN_LOTS, TEST_LOTS,
                samplesPerClass=samplesPerClass,
                numberOfEpochs=EPOCHS_ALL,
                randomSeed=seed,
                checkpointPath=f'checkpoints/{experimentKey}_seed{seed}.pth' if seedIndex == 0 else None
            )
            tagRecords(records, experimentKey, seed)
            masterRecords.extend(records)
            seedMetricsList.append(metrics)

        results[experimentKey] = averageMetrics(seedMetricsList)
        print(f"  → Accuracy: {results[experimentKey]['accuracy']['mean']:.4f} ± {results[experimentKey]['accuracy']['std']:.4f}")

    print(f"\n[6/6] ResNet-18 — Full supervision...")
    _, fullMetrics, _, fullRecords = trainAndEvaluate(
        DATASET_ROOT, TRAIN_LOTS, TEST_LOTS,
        samplesPerClass=None,
        numberOfEpochs=EPOCHS_ALL,
        randomSeed=42,
        checkpointPath='checkpoints/resnet_full.pth'
    )
    tagRecords(fullRecords, 'resnet_full', 42)
    masterRecords.extend(fullRecords)
    results['resnet_full'] = wrapScalarMetrics(fullMetrics)
    print(f"  → Accuracy: {fullMetrics['accuracy']:.4f}")

    validateOutputConsistency(masterRecords)

    with open('results.json', 'w') as outputFile:
        json.dump(results, outputFile, indent=2)
    writeMasterCsv(masterRecords)
    print("Saved: results.json")

    return results


def plotSupervisionCurve(results):
    experimentKeys = ['clip_0'] + [f'resnet_{size}' for size in FEW_SHOT_SIZES] + ['resnet_full']
    xLabels = ['CLIP\n(zero-shot)', '10', '50', '100', '500', 'Full\ndataset']
    xPositions = list(range(len(xLabels)))

    accuracyMeans = [results[key]['accuracy']['mean'] for key in experimentKeys]
    accuracyStds = [results[key]['accuracy']['std'] for key in experimentKeys]
    f1Means = [results[key]['f1']['mean'] for key in experimentKeys]

    figure, axis = plt.subplots(figsize=(11, 6))
    axis.errorbar(xPositions, accuracyMeans, yerr=accuracyStds,
                  fmt='o-', linewidth=2.5, markersize=9, capsize=5,
                  color='steelblue', label='Accuracy (mean ± std)', zorder=3)
    axis.plot(xPositions, f1Means, 's--', linewidth=2, markersize=8,
              color='darkorange', label='F1 Score', zorder=3)
    axis.axhline(y=0.90, color='crimson', linestyle=':', linewidth=1.8,
                 label='90% target (Amato et al., 2017)', zorder=2)

    for xPosition, mean in zip(xPositions, accuracyMeans):
        axis.annotate(f'{mean:.3f}', (xPosition, mean),
                      textcoords='offset points', xytext=(0, 12),
                      ha='center', fontsize=9, color='steelblue')

    axis.set_xticks(xPositions)
    axis.set_xticklabels(xLabels, fontsize=11)
    axis.set_xlabel('Training Samples Per Class', fontsize=12)
    axis.set_ylabel('Score on Test Set', fontsize=12)
    axis.set_title(
        'How Much Supervision Does Parking Occupancy Detection Need?\n'
        'Supervision Curve: CLIP Zero-Shot → Few-Shot → Full Supervision',
        fontsize=12, fontweight='bold'
    )
    axis.legend(fontsize=11, loc='lower right')
    axis.grid(True, alpha=0.3)
    axis.set_ylim(0.4, 1.05)
    axis.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0))
    figure.tight_layout()
    figure.savefig('supervision_curve.png', dpi=150, bbox_inches='tight')
    print("Saved: supervision_curve.png")


def printResultsTable(results):
    print("\n" + "=" * 72)
    print(f"{'Experiment':<22} {'Accuracy':>16} {'Precision':>12} {'Recall':>12} {'F1':>10}")
    print("=" * 72)
    for key, metrics in results.items():
        accuracyStr = f"{metrics['accuracy']['mean']:.4f} ± {metrics['accuracy']['std']:.4f}"
        print(f"{key:<22} {accuracyStr:>16} {metrics['precision']['mean']:>12.4f} {metrics['recall']['mean']:>12.4f} {metrics['f1']['mean']:>10.4f}")
    print("=" * 72)


if __name__ == '__main__':
    results = runAllExperiments()
    plotSupervisionCurve(results)
    printResultsTable(results)
