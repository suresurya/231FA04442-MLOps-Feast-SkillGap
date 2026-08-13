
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
