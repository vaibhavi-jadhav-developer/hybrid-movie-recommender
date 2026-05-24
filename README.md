# 🎬 Hybrid Deep Learning Movie Recommendation Engine

## Overview
This project is an end-to-end **Hybrid Deep Learning Recommendation Engine** built using a Neural Collaborative Filtering (NCF) architecture in PyTorch. It moves beyond standard collaborative filtering by combining implicit user feedback (watch history) with content-based metadata (movie genres) to actively solve the "Cold Start" problem. 

The model weights are served via a live FastAPI backend and queried through an interactive Streamlit web front-end.

## Business Value & Pipeline
This project demonstrates the complete lifecycle of a production-ready AI product:
* **Automated Data Ingestion & Engineering:** Scripts to safely fetch benchmark datasets and merge user interactions with 19 distinct categorical genre features.
* **Deep Learning Architecture:** Building a dual-pathway PyTorch NCF model that integrates Generalized Matrix Factorization (GMF) and a Multi-Layer Perceptron (MLP).
* **Production Backend:** Serving model inferences via a robust REST API (FastAPI) for immediate front-end integration.
* **Interactive UI:** A deployed Streamlit web application allowing non-technical stakeholders to dynamically query and visualize personalized recommendations.

## Tech Stack
* **Deep Learning:** PyTorch, NumPy, Pandas
* **Backend API:** FastAPI, Uvicorn, Requests
* **Frontend UI:** Streamlit

---

## How to Run the Project Locally

### 1. Extract the Files
Download the project folder and extract it to your local machine. Open your terminal in VS Code (`Ctrl + ~`) and ensure you are in the project folder.

### 2. Install Dependencies
Type the following command into your terminal to install the required libraries:
```bash
pip install pandas numpy torch scikit-learn fastapi uvicorn requests streamlit
```

### 3. Start the API Server (The Backend)
The hybrid model is pre-trained (weights included). Start the FastAPI server first:
```bash
python app.py
```
*(Leave this terminal running in the background).*

### 4. Start the Web App (The Frontend)
Open a **NEW** terminal window in VS Code (click the `+` icon in the terminal panel), and run the Streamlit UI:
```bash
streamlit run frontend.py
```
A browser window will automatically open where you can input User IDs and view live, hybrid recommendations!

---

## Re-Training the Hybrid Model (Optional)
If you wish to view the data pipeline and re-train the model from scratch to see how it learns from the genre metadata, run the scripts in your terminal in this exact order:

```bash
python data_processing.py
python split_data.py
python train.py
python evaluate.py
```
> **Note:** The `evaluate.py` script will output the Hit Ratio and NDCG ranking metrics to demonstrate the final model accuracy.



