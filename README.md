all Colab Codes :
from pathlib import Path
import shutil

# Remove previous project if it exists
project = Path("/content/skillgap-feast")

if project.exists():
    shutil.rmtree(project)

# Create fresh project structure
for folder in [
    project / "data",
    project / "feature_store",
    project / "src",
    project / "results"
]:
    folder.mkdir(parents=True, exist_ok=True)

print("Fresh Feast project created.")

import pandas as pd

data = [
    ["Python",              0.85, 0.95],
    ["Java",                0.90, 0.88],
    ["C",                   0.95, 0.70],
    ["C++",                 0.75, 0.72],
    ["JavaScript",          0.65, 0.92],
    ["React",               0.45, 0.88],
    ["Node.js",             0.40, 0.86],
    ["SQL",                 0.85, 0.94],
    ["MongoDB",             0.55, 0.78],
    ["Git",                 0.80, 0.96],
    ["Docker",              0.35, 0.91],
    ["Kubernetes",          0.20, 0.84],
    ["AWS",                 0.30, 0.93],
    ["Azure",               0.25, 0.80],
    ["Machine Learning",    0.55, 0.89],
    ["Deep Learning",       0.40, 0.82],
    ["NLP",                 0.35, 0.76],
    ["Spring Boot",         0.70, 0.87],
    ["Cybersecurity",       0.45, 0.81],
    ["Data Engineering",    0.30, 0.85],
]

df = pd.DataFrame(
    data,
    columns=[
        "skill",
        "curriculum_coverage",
        "industry_demand"
    ]
)

print("Dataset created successfully.")
print("Number of skills:", len(df))

display(df)

original_path = "/content/skillgap-feast/data/skill_gap.csv"

df.to_csv(
    original_path,
    index=False
)

print("Original dataset saved:")
print(original_path)


print(open(original_path).read())

import numpy as np

features = df.copy()

# Feature 1: Skill gap
features["skill_gap"] = (
    features["industry_demand"]
    - features["curriculum_coverage"]
)

# Feature 2: Curriculum-to-industry ratio
features["curriculum_industry_ratio"] = np.where(
    features["industry_demand"] > 0,
    features["curriculum_coverage"]
    / features["industry_demand"],
    0
)

# Feature 3: High-gap indicator
features["high_gap"] = (
    features["skill_gap"] >= 0.30
).astype("int64")

# Feast event timestamp
features["event_timestamp"] = pd.Timestamp.now(tz="UTC")

display(features)

display(
    features[
        [
            "skill",
            "curriculum_coverage",
            "industry_demand",
            "skill_gap",
            "curriculum_industry_ratio",
            "high_gap"
        ]
    ]
)

parquet_path = "/content/skillgap-feast/data/skill_features.parquet"

features.to_parquet(
    parquet_path,
    index=False
)

print("Feature dataset saved as:")
print(parquet_path)

parquet_path = "/content/skillgap-feast/data/skill_features.parquet"

features.to_parquet(
    parquet_path,
    index=False
)

print("Feature dataset saved as:")
print(parquet_path)

parquet_df = pd.read_parquet(parquet_path)

print("Rows:", len(parquet_df))
print("Columns:", parquet_df.columns.tolist())

display(parquet_df)

%cd /content/skillgap-feast

from pathlib import Path

config = """
project: skillgap_feast
provider: local
registry: data/registry.db

online_store:
    type: sqlite
    path: data/online_store.db

entity_key_serialization_version: 3
"""

Path("feature_store.yaml").write_text(config)

print(Path("feature_store.yaml").read_text())

definitions = r'''
from datetime import timedelta

from feast import Entity, FeatureView, Field
from feast.types import Float32, Int64
from feast.infra.offline_stores.file_source import FileSource


# ============================================================
# ENTITY
# ============================================================

skill = Entity(
    name="skill",
    join_keys=["skill"],
    description="Technical skill analyzed for curriculum-industry skill gap."
)


# ============================================================
# DATA SOURCE
# ============================================================

skill_gap_source = FileSource(
    path="/content/skillgap-feast/data/skill_features.parquet",
    timestamp_field="event_timestamp"
)


# ============================================================
# FEATURE VIEW
# ============================================================

skill_gap_features = FeatureView(
    name="skill_gap_features",

    entities=[skill],

    ttl=timedelta(days=3650),

    schema=[
        Field(
            name="curriculum_coverage",
            dtype=Float32
        ),

        Field(
            name="industry_demand",
            dtype=Float32
        ),

        Field(
            name="skill_gap",
            dtype=Float32
        ),

        Field(
            name="curriculum_industry_ratio",
            dtype=Float32
        ),

        Field(
            name="high_gap",
            dtype=Int64
        ),
    ],

    online=True,

    source=skill_gap_source,
)
'''

Path("feature_store/definitions.py").write_text(definitions)

print("definitions.py created.")

!feast apply



!feast entities list

!feast feature-views list


from feast import FeatureStore

store = FeatureStore(
    repo_path="/content/skillgap-feast"
)

entity_df = features[
    [
        "skill",
        "event_timestamp"
    ]
].copy()

historical = store.get_historical_features(
    entity_df=entity_df,

    features=[
        "skill_gap_features:curriculum_coverage",
        "skill_gap_features:industry_demand",
        "skill_gap_features:skill_gap",
        "skill_gap_features:curriculum_industry_ratio",
        "skill_gap_features:high_gap",
    ]
)

historical_df = historical.to_df()

display(historical_df)

historical_df.to_csv(
    "/content/skillgap-feast/results/historical_features.csv",
    index=False
)

print("Historical feature output saved.")

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

feature_columns = [
    "curriculum_coverage",
    "industry_demand",
    "skill_gap",
    "curriculum_industry_ratio"
]

X = historical_df[feature_columns]
y = historical_df["high_gap"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    y_pred
)

print(f"Model Accuracy: {accuracy:.4f}")

import joblib

joblib.dump(
    model,
    "/content/skillgap-feast/results/skill_gap_model.joblib"
)

print("Model saved.")

max_timestamp = features["event_timestamp"].max()

print(max_timestamp)

!feast materialize-incremental "{max_timestamp.isoformat()}"

!find /content/skillgap-feast/data -maxdepth 1 -type f

selected_skill = "Docker"

print("Retrieving online features for:", selected_skill)

online_response = store.get_online_features(
    features=[
        "skill_gap_features:curriculum_coverage",
        "skill_gap_features:industry_demand",
        "skill_gap_features:skill_gap",
        "skill_gap_features:curriculum_industry_ratio",
        "skill_gap_features:high_gap",
    ],

    entity_rows=[
        {
            "skill": selected_skill
        }
    ],
).to_dict()

online_df = pd.DataFrame(online_response)

display(online_df)

online_X = online_df[
    [
        "curriculum_coverage",
        "industry_demand",
        "skill_gap",
        "curriculum_industry_ratio"
    ]
]

prediction = model.predict(online_X)[0]

print("===================================")
print("FINAL PREDICTION")
print("===================================")
print("Skill:", selected_skill)
print("Predicted High Skill Gap:", prediction)

online_df.to_csv(
    "/content/skillgap-feast/results/online_features.csv",
    index=False
)

with open(
    "/content/skillgap-feast/results/final_prediction.txt",
    "w"
) as f:

    f.write(f"Skill: {selected_skill}\n")
    f.write(f"Predicted High Skill Gap: {prediction}\n")
    f.write(f"Model Accuracy: {accuracy:.4f}\n")

print("Results saved.")

