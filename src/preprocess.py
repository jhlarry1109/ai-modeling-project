"""품질 등급과 센서값을 모델에 맞게 처리하는 전처리기다."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from schema import CATEGORY, SENSORS


def make_preprocessor(*, scale):
    """로지스틱 회귀용은 표준화하고 트리용은 센서 단위를 유지한다."""
    sensor_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        sensor_steps.append(("scale", StandardScaler()))
    categories = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    columns = ColumnTransformer([
        ("type", categories, [CATEGORY]),
        ("sensor", Pipeline(sensor_steps), SENSORS),
    ], verbose_feature_names_out=False)
    # 안전하게 정리된 열 이름을 LightGBM까지 전달한다.
    return Pipeline([("columns", columns)]).set_output(transform="pandas")
