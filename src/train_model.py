import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
import joblib
 
url = "https://raw.githubusercontent.com/mireladjordjevic2020/ml-product-category/main/data/products.csv"
df = pd.read_csv(url)

 
# drop all rows with missing values
df = df.dropna()

# Change column names
df = df.rename(columns={' Category Label': 'Category Label'})
df['Category Label'] = df['Category Label'].replace({
    'CPUs': 'CPU',
    'Mobile Phones' : 'Mobile Phone',
    'TVs' : 'TV',
    'Fridge Freezers': 'Freezer',
    'Freezers': 'Freezer',
    'fridges': 'fridge'

})

# Convert all Category Label values to lowercase and strip extra spaces ??

 
# Convert column type to 'category'
df['Category Label'] = df['Category Label'].astype('category')
df = df.rename(columns={'Product Title': 'Product_Title'})

 
# Drop columns that are not useful for modeling 

df = df.drop(columns=[ 'product ID', 'Merchant ID','_Product Code', 'Number_of_Views', 'Merchant Rating', ' Listing Date  '])

 
# Create new columns with length of title and number of special symbols in the title of each product
df['Title_Length'] = df['Product_Title'].str.strip().str.len()
import re
df['Special_Symbols'] = df['Product_Title'].apply(
    lambda title: len(re.findall(r'[^a-zA-Z0-9\s]', str(title)))
)

 
# Define features and label

X = df[["Product_Title", "Special_Symbols", "Title_Length"]]
y = df["Category Label"]
 
# Define preprocessing
# Preprocessor: TF-IDF for text, MinMaxScaler for numeric feature
preprocessor = ColumnTransformer(
    transformers=[
        ("title", TfidfVectorizer(), "Product_Title"),
        ("symbol", MinMaxScaler(), ["Special_Symbols"]),
        ("length", MinMaxScaler(), ["Title_Length"])
    ]
)
 
# Define pipeline with the best model (e.g. LinearSVC())
pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LinearSVC())
])
 
# Train the model on the entire dataset
pipeline.fit(X, y)
 
# Save the model to a file
#url = "https://raw.githubusercontent.com/mireladjordjevic2020/ml-product-category/main/model/category_label_model.pkl"


joblib.dump(pipeline, "category_label_model.pkl")
 
print(" Model trained and saved as 'category_label_model.pkl'")