# 🚀 Research Project Setup Instructions

## Quick Start Guide

### Step 1: Install Python Dependencies

```bash
cd research-project
pip install -r requirements.txt
```

### Step 2: Verify Installation

```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import torchvision; print(f'Torchvision version: {torchvision.__version__}')"
```

### Step 3: Download Datasets

Datasets will be downloaded automatically when you run the code for the first time, or manually:

```bash
python -c "import torchvision; torchvision.datasets.CIFAR10(root='data/raw', download=True)"
```

### Step 4: Run Experiments

```bash
# Train baseline model
python main.py --model baseline --dataset cifar10 --epochs 50

# Train proposed HAFF-CNN model
python main.py --model haff-cnn --dataset cifar10 --epochs 50
```

### Step 5: View Results

Results are saved in `results/models/` directory as JSON files.

---

## Project Structure Overview

```
research-project/
├── data/               # Datasets (downloaded automatically)
├── src/                # Source code
│   ├── models/         # Model architectures
│   ├── training/       # Training scripts
│   ├── evaluation/     # Evaluation metrics
│   └── utils/          # Utility functions
├── notebooks/          # Jupyter notebooks for analysis
├── results/            # Saved models and results
├── docs/               # Documentation templates
└── main.py            # Main entry point
```

---

## Next Steps for Research

1. **Select Research Paper**
   - Choose a base paper from IEEE/Springer
   - Identify research gap
   - Document in `docs/literature_review_template.md`

2. **Collect References (25+)**
   - All must have DOI
   - Scopus/SCI indexed
   - From suggested journals
   - Document in literature review

3. **Run Experiments**
   - Baseline models
   - Proposed model
   - Comparative analysis

4. **Create Visualizations**
   - Use notebooks in `notebooks/`
   - Save figures in `results/figures/`

5. **Write Documentation**
   - Complete paper draft (`docs/paper_draft_template.md`)
   - Complete case study (`docs/case_study_template.md`)
   - Literature review

6. **Prepare Video**
   - 15-minute presentation
   - Cover all required points

---

## Troubleshooting

### CUDA/GPU Issues
If you don't have GPU, the code will automatically use CPU:
```python
device = 'cuda' if torch.cuda.is_available() else 'cpu'
```

### Memory Issues
Reduce batch size:
```bash
python main.py --batch_size 64
```

### Installation Issues
Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## Important Notes

- All code must be original and well-commented
- Results must be reproducible
- Document all experiments
- Save all models and results
- Create visualizations for all experiments

---

**Good luck with your research project!** 🎓

