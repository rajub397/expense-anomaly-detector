from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

RANDOM_SEED = 42
DEFAULT_CONTAMINATION = 0.03

CATEGORIES = [
    "Groceries",
    "Dining",
    "Transport",
    "Utilities",
    "Shopping",
    "Entertainment",
    "Healthcare",
]

MERCHANTS_BY_CATEGORY = {
    "Groceries": ["FreshMart", "DailyNeeds", "GreenBasket"],
    "Dining": ["SpiceRoute", "UrbanCafe", "BiryaniHouse"],
    "Transport": ["MetroTransit", "QuickCab", "FuelStop"],
    "Utilities": ["CityPower", "FiberNet", "WaterWorks"],
    "Shopping": ["TrendStore", "ElectroHub", "BookCorner"],
    "Entertainment": ["CinePlex", "StreamPlus", "GameZone"],
    "Healthcare": ["MedPlus", "CareClinic", "WellnessLab"],
}
