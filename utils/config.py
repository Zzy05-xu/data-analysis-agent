# -*- coding: utf-8 -*-
import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(BASE_DIR, "cache")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
CSV_SAMPLE_BYTES = 500_000
LARGE_DATASET_THRESHOLD = 100_000
SAMPLE_SIZE_DEFAULT = 20_000
NUMERIC_FILL_STRATEGY = "median"
CATEGORICAL_FILL_STRATEGY = "mode"
OUTLIER_SIGMA = 3.0
OUTLIER_METHOD = os.getenv("OUTLIER_METHOD", "iqr")
IQR_MULTIPLIER = 1.5
DEFAULT_DPI = 150
MAX_PIE_CATEGORIES = 6
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
REQUEST_TIMEOUT = 30
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
