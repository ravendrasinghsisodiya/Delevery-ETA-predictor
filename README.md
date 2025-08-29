# 📦 Delivery ETA Predictor (Machine Learning Project)

This project predicts **Estimated Time of Arrival (ETA)** for e-commerce deliveries based on features like distance, traffic, weather, warehouse load, and day of week.  
It simulates historical data and applies **regression models** to forecast delivery times.

---

## 🚀 Problem Statement
In large-scale e-commerce platforms (like Myntra or Flipkart), accurate ETA prediction is **critical** for:
- Improving **customer trust** by giving reliable delivery times.
- Optimizing **logistics and operations**.
- Managing expectations during high-load periods (sales, holidays).

---

## 🛠️ Tech Stack
- **Python**
- **Libraries**:  
  - `numpy` – numerical operations  
  - `pandas` – dataset handling  
  - `scikit-learn` – regression models & evaluation  
  - `matplotlib` (optional) – visualizations  

---

## 📊 Dataset
Since real data isn’t publicly available, this project **simulates 1000 delivery records** with the following features:

| Feature          | Description                                |
|------------------|--------------------------------------------|
| `distance_km`    | Delivery distance (1–50 km)               |
| `traffic_level`  | 1 = low, 5 = high                         |
| `weather`        | 0 = clear, 1 = rainy                      |
| `warehouse_load` | Number of pending orders at warehouse      |
| `day_of_week`    | 0 = Monday, …, 6 = Sunday                  |
| `delivery_eta`   | Target variable (hours to deliver)         |

---

## 🤖 Models Used
1. **Linear Regression**  
   - Simple, interpretable baseline.  
2. **Random Forest Regressor**  
   - Captures non-linear patterns.  

Both models were trained and evaluated using:
- **MAE** (Mean Absolute Error)  
- **RMSE** (Root Mean Square Error)  
- **R² Score** (Goodness of fit)  

---

## 📈 Results

| Model              | MAE (hours) | RMSE (hours) | R² Score |
|--------------------|-------------|--------------|----------|
| Linear Regression  | 1.57        | 1.95         | 0.86     |
| Random Forest      | 1.75        | 2.23         | 0.82     |

✅ Linear Regression outperformed Random Forest here because the simulated data had mostly linear relationships.  

---

## 🔮 Sample Prediction
For a sample order:  
- Distance = 20 km  
- Traffic = 4 (high)  
- Weather = Rainy  
- Warehouse Load = 50 orders  
- Day = Saturday  

**Predicted ETA:** ~ **17.3 hours**  

---

## 📌 How to Run
### 1. Clone repo & install dependencies
```bash
pip install numpy pandas scikit-learn matplotlib


# Step 2
python delivery_eta_predictor.py

