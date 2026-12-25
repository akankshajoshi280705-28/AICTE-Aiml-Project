Smart Loan Approval & Credit Risk Prediction System

An end-to-end Machine Learning web application built with Python, Scikit-learn, and Streamlit that evaluates borrower financial profiles, CIBIL scores, and asset valuations to predict loan approval status and credit risk level in real time.

Live Application
Web App: https://aicte-aiml-project-dlu7p3buzeurkzetb8ofz2.streamlit.app/

Business Problem
Manual loan screening is slow and prone to inconsistent risk assessment. This application automates initial loan eligibility evaluation by weighing repayment capacity (annual income and CIBIL score) against loan exposure (loan amount, tenure, and collateral assets).

Key Features
- 11-Feature Credit Evaluation: Analyzes CIBIL score (300 to 900), annual income, loan amount, loan term, dependents, education, self-employment status, and four asset categories (residential, commercial, luxury, and bank assets).
- Probability and Risk Scoring: Uses Random Forest probability estimates to calculate approval confidence percentages and classify applications into Low, Medium, or High Risk tiers.
- Automated Data Preprocessing: Cleans missing values, strips extra whitespace, encodes categorical variables, and caches model training for fast real-time inference.

Tech Stack
- Language: Python
- Data and Machine Learning: Pandas, NumPy, Scikit-learn
- Frontend and Deployment: Streamlit

Repository Structure
- frontend/app.py: Interactive Streamlit web application and inference pipeline
- backend/: Standalone model training and evaluation scripts
- datasets/loan_data.csv: Borrower loan approval dataset
- Screenshots/: Application UI previews
