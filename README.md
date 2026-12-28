# ml-product-category
Find product category by analyzing product title


### Step 1. Input dataset  
    Analyze dataset, list all columns

### Step 2. Checking for missing values

    Count the number of missing (NaN) values per column
    Visualize missing values using a heatmap

### Step 3. Data Cleaning & Preprocessing 
 
     Standardized categoly labels (
        'CPUs': 'CPU',
        'Mobile Phones' : 'Mobile Phone',
        'TVs' : 'TV',
        'Fridge Freezers': 'Freezer',
        'Freezers': 'Freezer',
        'fridges': 'fridge' )
     Removed rows with missing values
     Parsed and validated product titles
     Converted product titles to numerical lengths

### Step 4. Feature Engineering 

    Selected meaningful input features: title length, special sysmbols in titlesRemove
    Removed irrelevant columns
    Explored correlations between title length and category label, and special symbols in category label

### Step 5. Model Training & EValuation 

    Compared multiple ML models (Logical Reggression, Naive Bayes, ...)
    Used 'ColumnTransformer' and 'PipeLine' for unified preprocessing 
    Evaluated Using precision, recall, F1-score, and confusion matrix

### Step 6. Final Model Training 
    Trained final model on full dataset
    Saved the pipeline using 'joinlib' to ...

### Step 7. Inference & usage 

    Loaded saved model 
    Built an iteractive interface for predicting category label of new product title
    Enabled real-time testing via console input 


## How to use 

### Train the model 

... bash 

cd src 

python train_model_2.py

...

This will create a file called category_label_model.pkl.


### Run interface 
use the interface scrit (model_test.py)

### Author 
This repository was developed as a practice work on ML.

### Licence
This project is open-source, developed as a work in progress.

## Project Structure 

│
├── data/

|   │   
|   └── products.csv

|
│
└── src/
    |

    ├── model/
    |    |
    |    │  

    |    └── category_label_model.pkl
    |
    |

    ├── train_model_2.py
    |
    |
    
    └── predict_category_label.py
