# ECG Dataset Preprocessing Scratchpad

For now this provides a Jupyter notebook ("scratchpad") for basic preprocessing of ECG datasets. It includes functionality such as zero-padding and resampling (for PTB-XL).

## 📁 Dataset Setup

Before running the notebook, follow these steps to set up the required datasets:

1. **Create the following directories in the project root:**

   * `code15/`
   * `ptbxl/`
   * `samitrop/`

2. **Download the corresponding datasets** and place their contents into the appropriate folders above.

## 🛠 Environment Setup

1. **Create a virtual environment:**

2. **Install dependencies** (`requirements.txt` file is present or specify manually if needed).

## 🚀 Running the Notebook

Run the provided Jupyter notebook (`scratchpad.ipynb`).
Currently, it performs the following preprocessing:

* **Zero-padding**: Ensures consistent input lengths across datasets.
* **Resampling (for PTB-XL)**: Converts sampling rate from **500 Hz to 400 Hz**.

> Note: Additional preprocessing or analysis steps can be added as needed.

## 📌 Notes

* Make sure your data is organized correctly before running the notebook.
* This project is a work in progress and may evolve with more advanced preprocessing logic.

Maaz

---

