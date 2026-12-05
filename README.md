# FontFusion – Raster Font Detection & Vector Font Recommendation

> Upload an image of text, find out which font it is, and get the closest scalable vector fonts.

Raster fonts are made of fixed pixels, so they blur and lose quality when they are resized. FontFusion takes an image of raster text, identifies the font with a deep learning model, and recommends the **top 3 most similar vector (TTF) fonts** to use instead.

Final Year Project, BS Computer Science, FAST-NUCES Islamabad (2025).

📄 [Final report](docs/FontFusion-Final-Report.pdf) · 🖼️ [Poster](docs/FontFusion-Poster.png)

---

## How it works

```
Upload raster text image → Preprocessing → CNN feature extraction & classification → Compare with vector font library → Top-3 vector font matches
```

1. **Dataset generation:** synthetic raster and vector font images generated from TTF font files
2. **Feature extraction & classification:** a CNN based on the DeepFont architecture
3. **Matching:** the predicted class is mapped to the most similar vector fonts
4. **Web app:** a React interface for uploading images and viewing matches

## Results

### Deep learning models (10 font classes)

| Model | Approach | Train acc. | Validation acc. |
|---|---|---|---|
| **DeepFont CNN** (selected) | Custom CNN for raster font features, ~119K parameters | 92.4 % | **97.9 %** |
| Dual CNN | Two parallel CNN branches (raster + vector input) | 96.8 % | 97.6 % |
| DenseNet121 | Pretrained on ImageNet, fine-tuned | 90.9 % | 94.0 % |
| MobileNetV2 | Lightweight pretrained model | 64.6 % | 66.3 % |

The DeepFont CNN was selected because it gave the highest validation accuracy with a very small model. Pretrained ImageNet models transferred poorly to the fine stroke-level details that distinguish fonts.

### Statistical / classical models

| Model | Validation acc. |
|---|---|
| SVM classification | 98.0 % |
| Outline similarity (Siamese network) | 91.5 % |
| Euclidean distance on statistical features | 60.8 % |
| Hausdorff distance | 52.5 % |

The full methodology, literature review and analysis are in the [final report](docs/FontFusion-Final-Report.pdf).

## Tech stack

| Layer | Technologies |
|---|---|
| Machine learning | Python, TensorFlow / Keras, OpenCV, scikit-learn, NumPy |
| Frontend | React |
| Backend | [Flask / FastAPI / Django] |
| Training | [Google Colab / local GPU] |

## Repository structure

```
fontfusion/
├── [backend folder]/     # API serving the model
├── [frontend folder]/    # React web app
├── notebooks/            # model training and evaluation
│   ├── 01_deepfont_cnn.ipynb
│   ├── 02_dual_cnn.ipynb
│   ├── 03_densenet121_transfer_learning.ipynb
│   └── 04_mobilenetv2_transfer_learning.ipynb
└── docs/                 # final report and poster
```

## Getting started

<!-- If your current README already has working run instructions, keep those instead -->

### Backend
```bash
cd [backend folder]
pip install -r requirements.txt
[command to start the backend]
```

### Frontend
```bash
cd [frontend folder]
npm install
npm start
```

The datasets and trained model weights are not included because of their size. [Add a download link here if you upload the model to Hugging Face or a GitHub Release.]

## Future work

- Larger dataset with a wider variety of font styles
- Attention mechanisms to focus on fine-grained glyph details
- Transformer-based architectures

## Team

- **Alishba Nadeem:** development and training of three statistical models and two machine learning models, testing, website content
- **Hareem Sherjeel:** dataset generation from rasterised TTF fonts, two statistical models, documentation
- **Amna Aiman:** two machine learning models, front-end development of the website

**Supervisor:** Dr. Hasan Mujtaba · **Co-supervisor:** Ms. Zonera Anjum
