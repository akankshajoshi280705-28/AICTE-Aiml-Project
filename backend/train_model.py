import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ----------------------------
# 1. Load Dataset
# ----------------------------
df = pd.read_csv("../datasets/loan_data.csv")

# Clean column names
df.columns = df.columns.str.strip()

print("✅ Dataset Loaded Successfully!")

# ----------------------------
# 2. Drop Unnecessary Column
# ----------------------------
if "loan_id" in df.columns:
    df.drop("loan_id", axis=1, inplace=True)

# ----------------------------
# 3. Remove extra spaces from string values
# ----------------------------
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# ----------------------------
# 4. Handle Missing Values
# ----------------------------
df.fillna(df.mode().iloc[0], inplace=True)

# ----------------------------
# 5. Encode Categorical Columns
# ----------------------------
label_encoders = {}

for column in df.select_dtypes(include="object").columns:
    le = LabelEncoder()
    df[column] = le.fit_transform(df[column])
    label_encoders[column] = le

# ----------------------------
# 6. Define Features & Target
# ----------------------------
X = df.drop("loan_status", axis=1)
y = df["loan_status"]

# ----------------------------
# 7. Train-Test Split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------
# 8. Train Model
# ----------------------------
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# ----------------------------
# 9. Evaluate
# ----------------------------
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("✅ Model Trained Successfully!")
print("Model Accuracy:", accuracy)

# ----------------------------
# 10. Save Model + Encoders
# ----------------------------
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(label_encoders, open("encoders.pkl", "wb"))

print("✅ Model & Encoders Saved Successfully!")