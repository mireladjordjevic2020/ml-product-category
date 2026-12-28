import joblib
import pandas as pd
 
# Load the saved model
model = joblib.load("model/category_label_model.pkl")
#model = joblib.load("category_label_model.pkl")
 
print("Model loaded successfully!")
print("Type 'exit' at any point to stop.\n")
 
while True:
    title = input(" Enter product title: ")
    if title.lower() == "exit":
        print("Exiting...")
        break
 
    
    # Compute review length
    Title_length = len(title)
    Special_symbols = sum(1 for c in title if not c.isalnum() and not c.isspace())

    # Create a DataFrame from input
    user_input = pd.DataFrame([{
        "Product_Title": title,
        "Special_Symbols": Special_symbols,
        "Title_Length": Title_length
    }])
 
    # Predict category label
    prediction = model.predict(user_input)[0]
    print(f" Predicted category label: {prediction}\n" + "-" * 40)