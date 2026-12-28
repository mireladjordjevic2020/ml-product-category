
import pandas as pd
import re
import joblib

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


# ---------------------------------------
# 1. Load dataset
# ---------------------------------------

url = "https://raw.githubusercontent.com/mireladjordjevic2020/ml-product-category/main/data/products.csv"

df = pd.read_csv(url)


# ---------------------------------------
# 2. Clean dataset
# ---------------------------------------

# Remove rows with missing values
df = df.dropna().copy()

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# Standardize category labels
df["Category Label"] = (
    df["Category Label"]
    .astype(str)
    .str.lower()
    .str.strip()
)

# Replace inconsistent category names
df["Category Label"] = df["Category Label"].replace({
    "cpus": "cpu",
    "mobile phones": "mobile phone",
    "tvs": "tv",
    "fridge freezers": "freezer",
    "freezers": "freezer",
    "fridges": "fridge"
})

# Convert target to category type
df["Category Label"] = df["Category Label"].astype("category")

# Rename product title column
df = df.rename(columns={
    "Product Title": "Product_Title"
})


# ---------------------------------------
# 3. Drop unnecessary columns
# ---------------------------------------

columns_to_drop = [
    "product ID",
    "Merchant ID",
    "_Product Code",
    "Number_of_Views",
    "Merchant Rating",
    "Listing Date"
]

df = df.drop(
    columns=columns_to_drop,
    errors="ignore"
)


# ---------------------------------------
# 4. Feature engineering
# ---------------------------------------

# Product title length
df["Title_Length"] = (
    df["Product_Title"]
    .str.strip()
    .str.len()
)

# Number of special symbols
df["Special_Symbols"] = df["Product_Title"].apply(
    lambda title: len(
        re.findall(r"[^a-zA-Z0-9\s]", str(title))
    )
)


# ---------------------------------------
# 5. Define features and target
# ---------------------------------------

X = df[
    ["Product_Title", "Special_Symbols", "Title_Length"]
]

y = df["Category Label"]


# ---------------------------------------
# 6. Preprocessing
# ---------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "title",
            TfidfVectorizer(),
            "Product_Title"
        ),
        (
            "symbol",
            MinMaxScaler(),
            ["Special_Symbols"]
        ),
        (
            "length",
            MinMaxScaler(),
            ["Title_Length"]
        )
    ]
)


# ---------------------------------------
# 7. Define model pipeline
# ---------------------------------------

pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LinearSVC(class_weight="balanced"))
])


# ---------------------------------------
# 8. Train model
# ---------------------------------------

pipeline.fit(X, y)


# ---------------------------------------
# 9. Save trained model
# ---------------------------------------

model_dir = Path("model")
model_dir.mkdir(parents=True, exist_ok=True)

model_path = model_dir / "category_label_model.pkl"

joblib.dump(pipeline, model_path)

print("Model trained and saved successfully!")
print(f"Model location: {model_path}")
print(f"Number of products: {len(df)}")
print(f"Number of categories: {y.nunique()}")
