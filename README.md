# FAST-BiMamba: Frequency-Aware Spatio-Temporal Bidirectional Mamba forEfficient Finger-Level EEG Decoding



## Project Structure

```
FASTBiMamba/
│
├── models/
│   ├── __init__.py
│   ├── FASTBiMamba.py         # FASTBiMamba model definition
│   └── baselines.py           # All baseline models
│
├── data/
│   ├── __init__.py
│   ├── GetFiles.py            # Dataset file path loader
│   └── PreprocessData.py      # EEG preprocessing (filtering, resampling, normalization)
│
├── utils/
│   ├── __init__.py
│   ├── setSeed.py             # Random seed utility
│   ├── SuperviseContrastLoss.py  # Supervised contrastive loss
│   └── RecordResult.py        # Classification metrics calculation
│
├── processed_datas/           #  EEG data (not included)
│   ├── MotorImagery3F/
│   ├── MotorMovement3F/
│   └── 5F/
│
├── ParseArgs.py               # Argument parser
├── train.py                   # Main training script
└── requirements.txt           # Python dependencies
```

## Environment Setup

Create and activate an Anaconda virtual environment:

```bash
conda create --name FASTBiMamba python=3.10
conda activate FASTBiMamba
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Dependencies

| Package       | Version     |
| ------------- | ----------- |
| Python        | 3.10.0      |
| PyTorch       | 2.9.1       |
| NumPy         | 1.26.4      |
| SciPy         | 1.13.1      |
| scikit-learn  | 1.5.2       |
| mamba-ssm     | 2.3.2.post1 |
| causal-conv1d | 1.6.2.post1 |
| Matplotlib    | 3.9.2       |
| MNE           | 1.7.1       |

## Dataset References

- **MotorImagery3F & MotorMovement3F:**
  Ding Y, Udompanyawit C, Zhang Y, et al. EEG-based brain-computer interface enables real-time robotic hand control at individual finger level[J]. *Nature Communications*, 2025, 16(1): 5401.

- **5F:**
  Kaya M, Binli M K, Ozbay E, et al. A large electroencephalographic motor imagery dataset for electroencephalographic brain computer interfaces[J]. *Scientific Data*, 2018, 5(1): 180211.

## Usage

### Training

Run the training script with the desired dataset:

```bash
# MotorImagery3F
python train.py --dataset MotorImagery3F

# MotorMovement3F
python train.py --dataset MotorMovement3F

# 5F
python train.py --dataset 5F
```



### Quick Example

```python
from models.FASTBiMamba import FASTBiMamba
import torch

# Example: 128 channels, 1400 time points, 3 classes
model = FASTBiMamba(
    num_chan=128,
    num_time=1400,
    num_classes=3,
    depth=5,
    num_kernel=64,
    dropout=0.25
)

x = torch.randn(4, 128, 1400)  # (batch, channels, time)
logits, _ = model(x)    # logits: (4, 3)
```
