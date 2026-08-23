# 👁️ Eye Cataract Detector (VGG19)

An AI-powered cataract detection system built using **Transfer Learning with VGG19**.  
The model takes retinal fundus images as input and classifies them as **Normal** or **Cataract**.

💡 Perfect for learning **deep learning, computer vision, and medical AI applications**.

---

## ✨ Features
- ⚡ **VGG19 Transfer Learning** – pretrained on ImageNet, fine-tuned for cataract classification.  
- 🩺 **Binary Classification** – Normal vs Cataract.  
- 📊 **Evaluation Metrics** – accuracy, confusion matrix, and classification report.  
- 🧪 **Reproducible Jupyter Notebook** – complete pipeline explained step by step.  
- 🚀 **Inference Ready** – test your own images with the trained model.  

---

## 📂 Dataset
We use the **ODIR-5K (Ocular Disease Intelligent Recognition)** dataset.

**Option A — Preprocessed (Recommended):**  
```
data/odir5k/
├── full_df.csv
└── preprocessed_images/
    ├── *.jpg
```

**Option B — Original ODIR-5K:**  
- Manually preprocess (resize + CLAHE).  
- Create `full_df.csv` before training.  

---

## ⚙️ Installation
Clone the repository:
```bash
git clone https://github.com/<YOUR-USERNAME>/eye-cataract-vgg19.git
cd eye-cataract-vgg19
```

Install dependencies:
```bash
pip install tensorflow numpy pandas scikit-learn opencv-python matplotlib tqdm mlxtend
```

---

## ▶️ Usage
1. Place dataset in `data/odir5k/`.  
2. Open the notebook:
   ```bash
   jupyter notebook eye-cataract-using-vgg19-with-documentation.ipynb
   ```
3. Update dataset paths:
   ```python
   CSV_PATH = "data/odir5k/full_df.csv"
   DATASET_DIR = "data/odir5k/preprocessed_images/"
   ```
4. Run all cells → Model trains & saves as `vgg19.keras`.

---

## 🔍 Workflow
**Input → Preprocessing → VGG19 Feature Extraction → Custom Classifier → Prediction**

- 🖼️ Preprocessing: resize (224×224), normalize, augment (flip/rotate)  
- 🧠 VGG19 Backbone: convolution, ReLU, max pooling  
- 🔗 Classifier Head: flatten → dense layer → sigmoid  
- ✅ Output: `"Normal"` or `"Cataract"` with probability score  

---

## 📊 Results
- ✅ **~97% test accuracy**  
- 📈 High recall & precision for cataract detection  
- 🔎 Balanced performance (confusion matrix)  

---

## 🚀 Future Work
- Multi-class classification (different eye diseases).  
- Grad-CAM for explainability.  
- Deploy as a Flask/Streamlit web app.  

---

## 🤝 Contributing
Contributions are welcome!  
Feel free to open an issue, suggest features, or submit a PR.

---

## 📜 License & Credits
- License: MIT License.  
- Dataset: ODIR-5K  
- Model: VGG19 from Keras Applications  

🔥 AI for good: helping medicine through open-source research.
