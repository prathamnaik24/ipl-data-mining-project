# 🏏 IPL Data Mining & Predictive Modeling

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange.svg)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red.svg)

Welcome to the **IPL Data Mining** project! This repository contains a complete, end-to-end data pipeline that transforms a massive, raw ball-by-ball IPL dataset into a structured Dimensional Data Warehouse. 

Using advanced **Data Mining** and **Machine Learning** techniques, we extracted deep mathematical insights about team strategies, predicted match outcomes, and automatically segmented player roles.

---

## 📊 Key Findings & Visualizations

### 1. Match Winner Prediction (Gradient Boosting)
We engineered "match trajectory" features (such as runs scored in the Powerplay and Death Overs). By feeding these features into a **Gradient Boosting Classifier**, our predictive accuracy jumped from a 53% baseline to nearly **70%**.
![Confusion Matrix](results/plots/confusion_matrix.png)

### 2. Unsupervised Player Clustering (K-Means)
Using the K-Means algorithm on Batting Averages and Strike Rates, the model successfully discovered 4 distinct IPL player roles entirely on its own, without human labeling: *Elite Anchors, Accumulators, Tailenders,* and *Power Hitters*.
![Batter Clustering](results/plots/batter_clusters.png)

### 3. Team Playing Style Similarity
By analyzing statistical match trajectories, we utilized **Cosine Similarity** to mathematically compare the playing styles of all IPL franchises. 
![Similarity Heatmap](results/plots/team_similarity_heatmap.png)

### 4. Statistical Anomaly Detection
We used the Interquartile Range (IQR) to find the "normal" scoring boundaries for an IPL match. The script successfully flagged extremely abnormal matches (like matches with over 468 combined runs) as outliers.
![Outliers Boxplot](results/plots/match_outliers_boxplot.png)

---

## 📁 Project Structure

*   `data/`: Contains raw and processed Star Schema datasets.
*   `notebooks/`: Jupyter Notebooks for step-by-step interactive analysis.
*   `src/`: Reusable Python scripts for ETL, modeling, and the Web UI.
*   `results/`: Contains high-res plots, saved `.pkl` machine learning models, and the final Academic Report.

---

## 🚀 How to Run the Prediction App

We built an interactive Web Application so you can simulate match conditions and see the machine learning model predict the winner in real-time.

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Launch the Web App:**
   ```bash
   python -m streamlit run src/app.py
   ```
3. **Open your browser** to `http://localhost:8501` to use the interactive IPL Match Predictor!
