import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
import sys
import os
import folium
import webbrowser
import matplotlib.pyplot as plt  # <--- NEW: For Bar Charts
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

# ==========================================
# 1. VALIDATION ENGINE
# ==========================================
class CsvValidator:
    @staticmethod
    def validate_training_data(df):
        required_columns = ['Latitude', 'Longitude', 'Population_Density', 'Ideal_Supply_Needed']
        missing = [col for col in required_columns if col not in df.columns]
        if missing:
            messagebox.showerror("File Error", f"❌ INVALID TRAINING FILE!\nMissing columns: {', '.join(missing)}")
            sys.exit()
        return True

    @staticmethod
    def validate_real_world_data(df):
        required_columns = ['Taluk', 'Ward_ID', 'Latitude', 'Longitude', 'Population_Density', 'Actual_Supply_Distributed']
        missing = [col for col in required_columns if col not in df.columns]
        if missing:
            messagebox.showerror("File Error", f"❌ INVALID REAL WORLD FILE!\nMissing columns: {', '.join(missing)}")
            sys.exit()
        return True

    @staticmethod
    def validate_ward_list(df):
        if 'Area_Name' not in df.columns:
            messagebox.showerror("File Error", "❌ INVALID WARD LIST!\nThe file must have a column named 'Area_Name'")
            sys.exit()
        return True

# ==========================================
# 2. DATA CLEANER
# ==========================================
class DataCleaningEngine:
    def __init__(self):
        self.outlier_cols = ['Population_Density', 'Actual_Supply_Distributed']

    def clean_data(self, df):
        print("\n🧹 Cleaning Data (Checking for outliers)...")
        df_clean = df.copy()
        total_fixed = 0
        
        for col in self.outlier_cols:
            if col not in df.columns: continue
            
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            
            outliers = df[(df[col] < lower) | (df[col] > upper)]
            if not outliers.empty:
                df_clean[col] = np.where(df_clean[col] > upper, upper, df_clean[col])
                df_clean[col] = np.where(df_clean[col] < lower, lower, df_clean[col])
                total_fixed += len(outliers)
        
        if total_fixed > 0:
            print(f"✅ Fixed {total_fixed} extreme values (outliers) in the data.")
        else:
            print("✅ Data is clean.")
        return df_clean

# ==========================================
# 3. UI HELPERS
# ==========================================
def select_file(prompt_text):
    print(f"👉 ACTION NEEDED: {prompt_text}...")
    root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True) 
    file_path = filedialog.askopenfilename(title=prompt_text, filetypes=[("CSV files", "*.csv")])
    root.destroy()
    if not file_path: sys.exit()
    return file_path

def load_and_validate(prompt, validation_func):
    path = select_file(prompt)
    try:
        df = pd.read_csv(path)
        if not validation_func(df): sys.exit()
        print(f"✅ Loaded: {os.path.basename(path)}")
        return df
    except Exception as e:
        messagebox.showerror("Error", f"Read Error: {e}")
        sys.exit()

def select_area_popup(ward_list_df):
    root = tk.Tk()
    root.title("Select Area")
    # Center window
    w, h = 300, 150
    x = (root.winfo_screenwidth()//2)-(w//2); y = (root.winfo_screenheight()//2)-(h//2)
    root.geometry(f'{w}x{h}+{x}+{y}')
    root.attributes('-topmost', True)

    tk.Label(root, text="Select Area/Ward to Analyze:", font=("Arial", 11, "bold")).pack(pady=10)
    
    area_options = sorted(ward_list_df['Area_Name'].dropna().unique().tolist())
    selected_area = tk.StringVar()
    box = ttk.Combobox(root, textvariable=selected_area, state="readonly")
    box['values'] = ["ALL AREAS"] + area_options
    box.current(0)
    box.pack(pady=5)
    
    tk.Button(root, text="Start Analysis", command=root.destroy, bg="#4CAF50", fg="white").pack(pady=15)
    root.mainloop()
    return selected_area.get()

# ==========================================
# 4. AI MODELS
# ==========================================
class DistributionPredictionModel:
    def __init__(self):
        self.scaler = StandardScaler()
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.features = ['Latitude', 'Longitude', 'Population_Density'] 

    def train(self, train_df):
        print("\n🧠 Training AI Model...")
        X = self.scaler.fit_transform(train_df[self.features])
        y = train_df['Ideal_Supply_Needed']
        self.model.fit(X, y)

    def predict_and_analyze(self, real_df):
        print("🔍 Analyzing Real World Data...")
        X_real = self.scaler.transform(real_df[self.features])
        predictions = self.model.predict(X_real)
        
        report = real_df.copy()
        report['AI_Predicted_Need'] = predictions
        report['Gap'] = report['Actual_Supply_Distributed'] - report['AI_Predicted_Need']
        report['Status'] = report['Gap'].apply(
            lambda x: 'CRITICAL SHORTAGE' if x < -500 else ('Shortage' if x < 0 else 'Fair')
        )
        return report

# ==========================================
# 5. VISUALIZATION & REPORTING (NEW!)
# ==========================================
def print_terminal_summary(df, area_name):
    """Prints a high-level summary to the terminal."""
    total_pop = df['Population_Density'].sum()
    total_actual = df['Actual_Supply_Distributed'].sum()
    total_needed = df['AI_Predicted_Need'].sum()
    net_gap = total_actual - total_needed
    critical_count = len(df[df['Status'] == 'CRITICAL SHORTAGE'])

    print("\n" + "="*50)
    print(f"📊 EXECUTIVE SUMMARY: {area_name}")
    print("="*50)
    print(f"👥 Total Population:      {int(total_pop):,}")
    print(f"📦 Total Supply Given:    {int(total_actual):,}")
    print(f"🤖 AI Recommended Supply: {int(total_needed):,}")
    
    if net_gap < 0:
        print(f"⚠️ Net Deficit:           {int(net_gap):,} units (SHORTAGE)")
    else:
        print(f"✅ Net Surplus:           +{int(net_gap):,} units")
        
    print(f"🚨 Critical Wards:        {critical_count}")
    print("="*50 + "\n")

def show_bar_chart(df, area_name):
    """Opens a window with a Bar Chart comparison."""
    if df.empty: return

    print("📊 Generating Bar Chart Visualization...")
    
    wards = df['Ward_ID']
    actual = df['Actual_Supply_Distributed']
    predicted = df['AI_Predicted_Need']

    x = np.arange(len(wards))  # Label locations
    width = 0.35  # Bar width

    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, actual, width, label='Actual Supply', color='#3498db')
    rects2 = ax.bar(x + width/2, predicted, width, label='AI Recommended', color='#e74c3c')

    # Add text for labels, title and custom x-axis tick labels, etc.
    ax.set_ylabel('Supply Quantity')
    ax.set_title(f'Supply Distribution Analysis: {area_name}')
    ax.set_xticks(x)
    ax.set_xticklabels(wards, rotation=45, ha="right")
    ax.legend()

    ax.bar_label(rects1, padding=3, fmt='%d')
    ax.bar_label(rects2, padding=3, fmt='%d')

    fig.tight_layout()
    plt.show()

def generate_map(df, filename="distribution_map.html"):
    if df.empty: return
    print(f"🗺️  Generating Interactive Map...")
    
    m = folium.Map(location=[df['Latitude'].mean(), df['Longitude'].mean()], zoom_start=12)

    for _, row in df.iterrows():
        color = "red" if "CRITICAL" in row['Status'] else ("orange" if "Shortage" in row['Status'] else "green")
        popup_text = f"<b>{row['Ward_ID']}</b><br>Pop: {int(row['Population_Density'])}<br>Supply: {row['Actual_Supply_Distributed']}<br>AI Need: {int(row['AI_Predicted_Need'])}<br><b style='color:{color}'>{row['Status']}</b>"
        
        folium.Marker(
            [row['Latitude'], row['Longitude']],
            popup=folium.Popup(popup_text, max_width=300),
            icon=folium.Icon(color=color)
        ).add_to(m)

    m.save(filename)
    # AUTO OPEN THE MAP
    webbrowser.open('file://' + os.path.realpath(filename))
    print(f"✅ Map opened in browser.")

# ==========================================
# 6. MAIN FLOW
# ==========================================
def main():
    print("--- STARTING AI DISTRIBUTION SYSTEM ---\n")
    
    # 1. LOAD DATA
    validator = CsvValidator()
    train_df = load_and_validate("Select TRAINING DATA", validator.validate_training_data)
    real_df = load_and_validate("Select REAL WORLD DATA", validator.validate_real_world_data)
    ward_list_df = load_and_validate("Select WARD LIST CSV", validator.validate_ward_list)

    # 2. CLEAN DATA
    cleaner = DataCleaningEngine()
    train_df = cleaner.clean_data(train_df)
    real_df = cleaner.clean_data(real_df)

    # 3. SELECT AREA
    user_choice = select_area_popup(ward_list_df)
    print(f"\n🎯 Selected Area: {user_choice}")

    # 4. FILTER
    if user_choice != "ALL AREAS":
        filtered_df = real_df[real_df['Taluk'] == user_choice].copy()
    else:
        filtered_df = real_df.copy()

    if filtered_df.empty:
        print("❌ No data found for selected area.")
        return

    # 5. RUN AI
    ai_system = DistributionPredictionModel()
    ai_system.train(train_df)
    final_report = ai_system.predict_and_analyze(filtered_df)

    # 6. TERMINAL SUMMARY (New Feature)
    print_terminal_summary(final_report, user_choice)

    # 7. DETAILED TABLE
    print("📋 DETAILED WARD LIST:")
    cols = ['Ward_ID', 'Population_Density', 'Actual_Supply_Distributed', 'AI_Predicted_Need', 'Status']
    print_df = final_report[cols].copy()
    print_df['AI_Predicted_Need'] = print_df['AI_Predicted_Need'].astype(int)
    print_df['Population_Density'] = print_df['Population_Density'].astype(int)
    print(print_df.to_string(index=False))
    print("="*50)

    # 8. MAP (Auto-Open)
    generate_map(final_report)
    
    # 9. BAR CHART (New Feature)
    show_bar_chart(final_report, user_choice)

if __name__ == "__main__":
    main()