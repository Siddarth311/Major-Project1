import streamlit as st
import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor, XGBClassifier

# -------------------- Streamlit Page Config --------------------
st.set_page_config(page_title="Price Predictive System", page_icon="💰", layout="wide")

# Sidebar menu
r = st.sidebar.radio("📌 Navigation Menu",
    ["Home","Car Price","Gold Price","Bitcoin Price","Mobile Price","Avocado Price"])

# -------------------- HOME PAGE --------------------
if r=="Home":
    st.markdown("<h1 style='text-align:center; color:#4CAF50;'>💰 Price Predictive System</h1>", unsafe_allow_html=True)
    st.image("Price.png", use_container_width=True)
    st.subheader("This App Predicts prices of the following:")
    st.markdown("""
    ✅ Car Price Prediction  
    ✅ Gold Price Prediction  
    ✅ Crypto Currency (Bitcoin) Marketcap Prediction  
    ✅ Mobile Price Range Prediction  
    ✅ Avocado Price Prediction  
    """)

# ==============================================================
# ---------------- CAR PRICE PREDICTION ----------------
car_dataset = pd.read_csv('car data.csv')
car_dataset.replace({'Fuel_Type':{'Petrol':0,'Diesel':1,'CNG':2}}, inplace=True)
car_dataset.replace({'Seller_Type':{'Dealer':0,'Individual':1}}, inplace=True)
car_dataset.replace({'Transmission':{'Manual':0,'Automatic':1}}, inplace=True)

X = car_dataset.drop(['Car_Name','Selling_Price'],axis=1)
Y = car_dataset['Selling_Price']
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.1, random_state=42)

xgb_car = XGBRegressor(
    n_estimators=400, learning_rate=0.05, max_depth=8,
    subsample=0.8, colsample_bytree=0.8, random_state=42
)
xgb_car.fit(X_train, Y_train)

if r=='Car Price':
    st.header("🚗 Car Price Prediction")
    year=st.number_input("Year in which car was bought",min_value=2000,max_value=2025,step=1)
    Present_Price=st.number_input("Present Price of car (in Lakhs)")
    Kms_Driven=st.number_input("Kms Driven",min_value=1000,max_value=10000000,step=1000)
    fuel_Type=st.selectbox("Fuel Type",["Petrol","Diesel","CNG"])
    Seller_Type=st.selectbox("Seller Type",["Dealer","Individual"])
    transmission=st.selectbox("Transmission",["Manual","Automatic"])
    Owner=st.number_input("Owner Count",min_value=0,max_value=5,step=1)

    fuel_dict = {"Petrol":0,"Diesel":1,"CNG":2}
    seller_dict = {"Dealer":0,"Individual":1}
    trans_dict = {"Manual":0,"Automatic":1}

    if st.button("🔮 Predict Car Price"):
        pred = xgb_car.predict([[year,Present_Price,Kms_Driven,
                                 fuel_dict[fuel_Type],seller_dict[Seller_Type],
                                 trans_dict[transmission],Owner]])
        st.success(f"💡 Predicted Car Price: {round(float(pred[0]),2)} Lakhs")

# ==============================================================
# ---------------- GOLD PRICE PREDICTION ----------------
gold_data = pd.read_csv('gld_price_data.csv')
X = gold_data.drop(['Date','GLD'],axis=1)
Y = gold_data['GLD']
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

xgb_gold = XGBRegressor(
    n_estimators=500, learning_rate=0.05, max_depth=8,
    subsample=0.8, colsample_bytree=0.8, random_state=42
)
xgb_gold.fit(X_train,Y_train)

if r=='Gold Price':
    st.header("🥇 Gold Price Prediction")
    SPX=st.number_input("Capitalization index (SPX)")
    USO=st.number_input("United States Oil Price (USO)")
    SLV=st.number_input("Silver Price (SLV)")
    EUR_USD=st.number_input("Currency Pair EUR/USD")
    if(st.button("🔮 Predict Gold Price")):
        pred = xgb_gold.predict([[SPX,USO,SLV,EUR_USD]])
        st.success(f"💡 Predicted Gold Price: {round(float(pred[0]),2)}")

# ==============================================================
# ---------------- BITCOIN PRICE PREDICTION ----------------
bitcoin=pd.read_csv('coin_Bitcoin.csv')
bitcoin.drop(["Name","SNo","Symbol","Date"],axis=1, inplace=True)

X=bitcoin.drop(["Marketcap"], axis=1)
Y=bitcoin["Marketcap"]
xtrain,xtest,ytrain,ytest=train_test_split(X,Y,test_size=0.2, random_state=42)

xgb_btc = XGBRegressor(
    n_estimators=600, learning_rate=0.03, max_depth=10,
    subsample=0.9, colsample_bytree=0.9, random_state=42
)
xgb_btc.fit(xtrain,ytrain)

if r=='Bitcoin Price':
    st.header("₿ Bitcoin Marketcap Prediction")
    High=st.number_input("Highest Price of Bitcoin")
    Low=st.number_input("Lowest Price")
    Open=st.number_input("Opening Price")
    Close=st.number_input("Closing Price")
    Volume=st.number_input("Trading Volume")
    if(st.button("🔮 Predict Marketcap")):
        pred = xgb_btc.predict([[High,Low,Open,Close,Volume]])
        st.success(f"💡 Predicted Bitcoin Marketcap: {round(float(pred[0]),2)}")

# ==============================================================
# ---------------- MOBILE PRICE PREDICTION ----------------
dataset=pd.read_csv('train.csv')
X=dataset.drop('price_range',axis=1)
y=dataset['price_range']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

xgb_mobile = XGBClassifier(
    n_estimators=300, learning_rate=0.1, max_depth=8,
    subsample=0.8, colsample_bytree=0.8, random_state=42
)
xgb_mobile.fit(X_train,y_train)

if r=='Mobile Price':
    st.header("📱 Mobile Price Range Prediction")
    inputs = []
    for col in X.columns:
        val = st.number_input(f"Enter {col}", step=1.0)
        inputs.append(val)
    if(st.button("🔮 Predict Mobile Price Range")):
        pred = xgb_mobile.predict([inputs])
        st.success(f"💡 Predicted Mobile Price Range: {int(pred[0])}")

# ==============================================================
# ---------------- AVOCADO PRICE PREDICTION ----------------
train=pd.read_csv('avocado.csv')
train.drop(['Unnamed: 0','region'],axis=1,inplace=True)

x = train.drop(['Date','AveragePrice'],axis=1)
y = train['AveragePrice']

le = preprocessing.LabelEncoder()
for i in x.columns:
    if x[i].dtype == 'object':
        x[i] = le.fit_transform(x[i].astype(str))

scaler = StandardScaler()
x = scaler.fit_transform(x)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = .2, random_state = 42)

xgb_avocado = XGBRegressor(
    n_estimators=400, learning_rate=0.05, max_depth=8,
    subsample=0.85, colsample_bytree=0.85, random_state=42
)
xgb_avocado.fit(x_train,y_train)

if r=='Avocado Price':
    st.header("🥑 Avocado Price Prediction")
    inputs = []
    for col in train.drop(['Date','AveragePrice'],axis=1).columns:
        val = st.number_input(f"Enter {col}", step=1.0)
        inputs.append(val)
    if(st.button("🔮 Predict Avocado Price")):
        pred = xgb_avocado.predict([inputs])
        st.success(f"💡 Predicted Avocado Price: {round(float(pred[0]),2)}")
