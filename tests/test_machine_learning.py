
from pathlib import Path

from src.agents.machine_learning import train_churn_model


project_root = Path(__file__).resolve().parents[1]

dataset_path = (
    project_root
    / "data"
    / "processed"
    / "engineered_customers.csv"
)

model, results = train_churn_model(dataset_path)
