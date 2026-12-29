# 🌿 Automated Plant Disease Detection

A deep learning web app that detects diseases in pepper, potato and tomato leaves. It shows the prediction, confidence score, Grad-CAM heatmap and suggested action.

**Live app:** "https://plantdiseasedetection-ed7nemuah9taphryezvesy.streamlit.app/"

---
## 📌Features
- Upload a leaf image and get an instant prediction
- Confidence score and top 3 predictions
- Grad-CAM heatmap showing where the model looked
- Suggested action for each disease
- Warning for low-confidence predictions

---
## 📂Dataset
[PlantVillage (emmarex version)](https://www.kaggle.com/datasets/emmarex/plantdisease): 20,638 images in 15 classes, split 70% training, 15% validation and 15% test.

---
## 📃Results (test set)

| Model | Accuracy | F1-score (macro) |
|---|---|---|
| **VGG16 (used in app)** | **96.38%** | **96.51%** |
| ResNet50 | 95.35% | 94.83% |
| EfficientNetB0 | 91.96% | 91.78% |
| Baseline CNN | 91.93% | 91.06% |

---
## ⚙Project structure
```
app/app.py          Streamlit application
src/                Data loading, preprocessing, Grad-CAM, recommendations
notebooks/          01 to 06: data, training, evaluation, Grad-CAM
models/             Trained VGG16 model and class details
outputs/            Charts, reports and results
requirements.txt    Dependencies
```

---
## 💻Run locally
```bash
git clone https://github.com/YOUR-USERNAME/plant-disease-detection.git
cd plant-disease-detection
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux (use instead of the line above)
pip install -r requirements.txt
streamlit run app/app.py
```

---
## 🖨Retrain the models
1. Download the dataset and place it in `data/PlantVillage/`.
2. Run notebooks `01` to `03` locally.
3. Run `04_colab.ipynb` on Google Colab with a GPU.
4. Run notebooks `05` and `06` locally.

---
## 📑Project Report


---
## 📽Project Demo


---
## 🛠Tech stack
Python, TensorFlow, Keras, Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn, Streamlit

---
## ⬇Limitations
- Recognizes only pepper, potato and tomato leaves
- Trained on images with controlled backgrounds, so field photos may be less accurate
- Treatment suggestions are general guidance; consult a local agriculture expert

