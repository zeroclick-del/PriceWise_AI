from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "demand_forecasting_data.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

TARGET_COLUMN = "Demand"
DATE_COLUMN = "Date"
RANDOM_STATE = 42
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15
TEST_FRACTION = 0.15

REQUIRED_COLUMNS = [
    "Date", "Product_ID", "Base_Sales", "Marketing_Campaign",
    "Marketing_Effect", "Seasonal_Trend", "Seasonal_Effect", "Price",
    "Discount", "Competitor_Price", "Stock_Availability",
    "Public_Holiday", "Demand",
]

# Stock_Availability is provisional: confirm that it is known before the
# demand prediction is made. If it is measured after demand, remove it.
NUMERIC_FEATURES = [
    "Base_Sales", "Marketing_Effect", "Seasonal_Effect", "Price",
    "Discount", "Competitor_Price", "Stock_Availability",
    "Year", "Month_Sin", "Month_Cos", "DayOfWeek_Sin", "DayOfWeek_Cos",
]
CATEGORICAL_FEATURES = [
    "Product_ID", "Marketing_Campaign", "Seasonal_Trend", "Public_Holiday"
]
