
---

# 🧬 Chagas Disease Detection using Deep Learning

This repository contains our work on detecting Chagas Disease from physiological signals using deep learning techniques. The project was structured to comply with the **PhysioNet Challenge submission requirements**, while also maintaining separate branches for flexible experimentation and model development.

---

## 📁 Repository Structure

### 🔀 Main Branch

The `main` branch follows the **PhysioNet challenge submission template**. All required code is encapsulated in a single file:

* `team_code.py`: Contains the complete pipeline including:

  * Data preprocessing
  * Utility functions
  * Model training, evaluation, and inference logic

A `Dockerfile` is also provided, in accordance with PhysioNet’s guidelines, to build a containerized environment for executing the code during submission.

> ⚠️ **Note:** While the main branch is compliant with the competition format, it does not reflect our typical development workflow. For exploratory work, refer to the individual branches.

---

## 🧪 Experimentation Branches

Each team member conducted experiments tailored to their specific tasks. These are captured in separate branches:

* `Farnaz`
* `Lisa`
* `Maaz`

These branches contain multiple Jupyter notebooks with:

* Signal preprocessing techniques (e.g., filtering, wavelet transforms)
* Visualizations and analysis of raw and processed signals
* Deep learning training routines implemented in **PyTorch**
* Model performance tracking and comparison

These notebooks provide a comprehensive look at our development process beyond the restricted format of the `main` branch.

---

## 🛠️ Environment Setup

To reproduce the results or run notebooks locally:

1. **Create a virtual environment** (optional but recommended):

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Running the Notebooks

Navigate to the branch of interest (e.g., `Maaz`, `Lisa`, `Farnaz`) and open the corresponding Jupyter notebooks:

```bash
jupyter notebook
```

These notebooks are self-contained and provide insights into our preprocessing pipeline, model training, and evaluation strategies.

---

## 📌 Notes

* Ensure your data is properly organized before running notebooks.
* This is an evolving project—future enhancements may include more robust preprocessing and model architectures.

---

