"""원본 열과 코드에서 사용할 열 이름을 한 곳에 정의한다."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data" / "raw" / "ai4i2020.csv"
FIGURES = ROOT / "outputs" / "figures"
RANDOM_STATE = 42

CATEGORY = "type"
TARGET = "machine_failure"
ID_COLUMNS = ["udi", "product_id"]
FAILURE_MODE_COLUMNS = ["twf", "hdf", "pwf", "osf", "rnf"]
SENSORS = ["air_temp_k", "process_temp_k", "rotational_speed_rpm", "torque_nm", "tool_wear_min"]
FEATURES = [CATEGORY, *SENSORS]

RAW_NAMES = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": CATEGORY,
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": TARGET,
    "TWF": "twf",
    "HDF": "hdf",
    "PWF": "pwf",
    "OSF": "osf",
    "RNF": "rnf",
}
