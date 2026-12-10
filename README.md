# Intrusion-Detection-System

Two-stage hybrid network intrusion detection on UNSW-NB15 (ML course team project).
Stage 1 (anomaly detector, trained on normal traffic) flags suspicious flows; Stage 2 (classifier) names the attack type, or "Unknown attack" when it is not confident.

Run (Python 3.12, from the repo root):
```
pip install -r requirements.txt
streamlit run app/app.py
python tests/test_app.py
```
