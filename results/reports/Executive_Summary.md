# IPL Data Mining Project: Executive Summary

## 1. Project Overview
This project successfully transformed a massive, flat, ball-by-ball IPL dataset into a highly structured data warehouse and applied advanced Data Mining and Machine Learning techniques to extract actionable insights.

## 2. Phase 1 & 2: Data Architecture & Engineering
We designed a robust **Star Schema** architecture:
*   **Dimension Tables:** `dim_team`, `dim_venue`, `dim_date`
*   **Fact Tables:** `fact_match`, `fact_ball`

We then engineered powerful new predictive features to feed our models, transforming raw ball-by-ball data into match-trajectory metrics: `powerplay_runs`, `death_overs_runs`, and `total_wickets_lost`.

## 3. Phase 3 & 4: Predictive Modeling (Classification)
Our goal was to predict the match winner based on historical match conditions and team trajectories.
*   **Baseline Model:** Using only the Venue and Toss Winner, our Random Forest classifier achieved a baseline accuracy of **53%**.
*   **Advanced Model:** After feeding our newly engineered features (Powerplay, Death Overs, Wickets) into a **Gradient Boosting Classifier**, the accuracy jumped dramatically to **69.7%**. This proves that match trajectory features are highly predictive of the final outcome.

## 4. Phase 5: Unsupervised Learning (K-Means Clustering)
We applied the K-Means algorithm to player statistics (Batting Average and Strike Rate). Without any human labeling, the algorithm successfully discovered the fundamental roles of T20 cricket:
1.  **Cluster 0 (Elite Anchors):** High Average (~37), High Strike Rate (~134)
2.  **Cluster 1 (Accumulators):** Decent Average (~24), Average Strike Rate (~123)
3.  **Cluster 2 (Tailenders):** Low Average (~14), Low Strike Rate (~102)
4.  **Cluster 3 (Power Hitters):** Good Average (~26), Very High Strike Rate (~153)

## 5. Phase 6: Anomaly Detection (Isolation Forests)
Using statistical boundaries (IQR), we determined the "normal" scoring range for a combined IPL match is between 176 and 468 runs. We identified **9 unusually high-scoring matches**. 
Furthermore, by applying an **Isolation Forest** data mining algorithm to the match trajectories, we successfully flagged 59 matches as statistically anomalous compared to standard IPL games.

## Conclusion
This pipeline serves as a complete, end-to-end Data Mining solution—from raw flat files to a structured warehouse, exploratory analysis, and advanced unsupervised/supervised machine learning models. 
