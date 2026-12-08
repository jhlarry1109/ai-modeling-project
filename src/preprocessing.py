"""1학기 기록을 모델이 사용할 수 있는 입력으로 바꾼다."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


TARGET = "Target"
RANDOM_STATE = 42
ENROLLED = "Curricular units 1st sem (enrolled)"
APPROVED = "Curricular units 1st sem (approved)"
EVALUATIONS = "Curricular units 1st sem (evaluations)"
GRADE = "Curricular units 1st sem (grade)"
SCHOLARSHIP = "Scholarship holder"

EXCLUDED_COLUMNS = [
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
    "Tuition fees up to date",
    "Debtor",
]

CATEGORICAL_COLUMNS = [
    "Marital status",
    "Application mode",
    "Course",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
]

BINARY_COLUMNS = [
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Gender",
    SCHOLARSHIP,
    "International",
    "no_enrollment_1st",
]

NUMERIC_COLUMNS = [
    "Application order",
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
    "Curricular units 1st sem (credited)",
    ENROLLED,
    EVALUATIONS,
    APPROVED,
    GRADE,
    "Curricular units 1st sem (without evaluations)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
    "approved_ratio_1st",
    "unapproved_units_1st",
    "eval_per_enrolled_1st",
]


def add_first_semester_features(features):
    """신청 과목 수가 0일 때만 비율을 0으로 두고, 실제 결측은 남겨 둔다."""
    features = features.copy()
    enrolled = features[ENROLLED]
    approved = features[APPROVED]
    evaluations = features[EVALUATIONS]
    zero_enrollment = enrolled.eq(0).fillna(False)
    denominator = enrolled.mask(zero_enrollment)

    features["approved_ratio_1st"] = approved.div(denominator).mask(zero_enrollment, 0)
    features["unapproved_units_1st"] = enrolled - approved
    features["eval_per_enrolled_1st"] = evaluations.div(denominator).mask(zero_enrollment, 0)
    features["no_enrollment_1st"] = zero_enrollment.astype("int8")
    return features


def make_preprocessing_pipeline():
    """호출할 때마다 학습 전 파이프라인을 새로 만든다."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
    ])
    columns = ColumnTransformer([
        ("numeric", numeric, NUMERIC_COLUMNS),
        ("categorical", categorical, CATEGORICAL_COLUMNS),
        ("binary", SimpleImputer(strategy="most_frequent"), BINARY_COLUMNS),
    ], remainder="drop")
    return Pipeline([
        ("derive_first_semester", FunctionTransformer(add_first_semester_features)),
        ("columns", columns),
    ])
