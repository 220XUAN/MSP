# MSP

**MSP: [Project Homepage](https://220xuan.github.io/msp-policy/)**

MSP is a policy learning framework for robotic manipulation, with support for **RoboTwin** and **Libero**.

## Installation

### 1. Create the Environment

```bash
conda create -n msp python=3.10.14
conda activate msp
```

### 2. Install PyTorch

```bash
python -m pip install torch==2.2.0 torchvision==0.17.0
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Install DecisionNCE

```bash
git clone https://github.com/2toinf/DecisionNCE.git
cd DecisionNCE
pip install -e .
cd ..
```

### 5. Install LIBERO

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
cd LIBERO
python -m pip install -e .
python setup.py develop
cd ..
```

## RoboTwin

### 1. Collect Demonstrations

```bash
cd RoboTwin

bash collect_data.sh lift_pot demo_clean 0
```

### 2. Train

```bash
cd RoboTwin/policy/MSP

bash train_3D.sh \
  default_task_14_3D \
  MSP_RoboTwin_3D \
  lift_pot \
  demo_clean \
  50
```

### 3. Evaluate

```bash
bash eval.sh \
  lift_pot \
  demo_clean \
  demo_clean \
  50 \
  0 \
  0
```

## Project

For more details, please visit the [MSP Project Page](https://220xuan.github.io/msp-policy/).

## Acknowledgements

Our code is based on:

1. LBP: https://github.com/Dstate/LBP
2. Diffusion Policy: https://github.com/real-stanford/diffusion_policy
3. RoboTwin: https://github.com/RoboTwin-Platform/RoboTwin
