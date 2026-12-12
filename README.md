# Parking occupancy supervision study

How many labeled photos do you need before a model can tell an empty parking space from a full one? We measured it, from no labels at all up to 432,168.

By Dhruv Gupta and Yadnesh Dalvi, for CSCI-B 657 Computer Vision at Indiana University, spring 2026.

## Results

| Model | Labels per class | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| CLIP, no training | 0 | 66.8% | 60.5% | 95.4% | 74.1% |
| ResNet-18 | 10 | 75.5% ± 8.4% | 72.0% | 92.0% | 79.5% |
| ResNet-18 | 50 | 80.8% ± 6.8% | 73.0% | 99.4% | 84.0% |
| ResNet-18 | 100 | **92.7% ± 1.1%** | 88.2% | 98.6% | 93.1% |
| ResNet-18 | 500 | 96.9% ± 0.08% | 95.2% | 98.9% | 97.0% |
| ResNet-18 | All 432,168 crops | **99.75%** | 99.8% | 99.7% | 99.75% |

Every model was tested on the same 61,486 crops. The 10 to 500 label rows are averages over three random seeds.

## What we learned

- **About 100 labels per class is enough to pass 90%.** Going from 500 labels to the full set adds less than three points.
- **With very few labels, luck matters.** At 10 per class, accuracy swings by 8.4 points depending on which images you happen to pick. At 100 it's 1.1 points.
- **CLIP calls almost everything occupied.** It finds 95% of the parked cars, but about 4 in 10 of the spaces it calls occupied are empty.
- **Some of the "mistakes" are errors in the dataset.** Among the model's most confident wrong answers, we found spaces labeled empty that clearly have a car in them. The benchmark dates from 2015.

## Limits

- We used the dataset's own training and test split. No parking lot was kept out of training, so these results don't show how well a model would do at a new lot.
- Trained weights, predictions and plots aren't in this repository. The scripts below recreate them.

## Run it

1. Install the packages:

   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Download [PKLot from Kaggle](https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset) and put its `train/`, `valid/` and `test/` folders here.
3. Cut the full photos into single parking spaces, then run every experiment:

   ```bash
   python convert_coco_to_crops.py
   python cache_weights.py
   python run_experiments.py
   ```

The last step writes `results.json`, `predictions.csv` and `supervision_curve.png`. We ran it on an NVIDIA A100 on IU's Big Red 200, where it took two to four hours.

## Code

| File | What it does |
|---|---|
| `convert_coco_to_crops.py` | Cuts full parking lot photos into single spaces, in parallel |
| `dataset.py` | Loads the crops and picks a fixed number per class |
| `clip_baseline.py` | Tests CLIP with no training |
| `train_classifier.py` | Trains and tests ResNet-18 |
| `run_experiments.py` | Runs every row in the table and draws the curve |
| `analyze_failures.py` | Collects the most confident wrong answers |
| `cache_weights.py` | Downloads the pretrained weights ahead of time |

## References

- De Almeida et al. (2015). *PKLot: A robust dataset for parking lot classification.* Expert Systems with Applications.
- Radford et al. (2021). *Learning transferable visual models from natural language supervision.* ICML.
- He et al. (2016). *Deep residual learning for image recognition.* CVPR.
