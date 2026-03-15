import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objs as go
import os
import sys
import json
from datetime import datetime, timedelta
from pathlib import Path

# --- AI & ML Libraries ---
from prophet import Prophet
from sklearn.linear_model import BayesianRidge
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.preprocessing import MinMaxScaler

# --- PyTorch CNN (replaces TensorFlow — works on Python 3.13) ---
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


# ==========================================
# 1D CNN MODEL (PyTorch)
# ==========================================
class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
            nn.Linear(128, 50), nn.ReLU(),
            nn.Linear(50, 1)
        )
    def forward(self, x):
        return self.net(x)


# ==========================================
# ANOMALY DETECTION ENGINE
# ==========================================
class AnomalyDetector:
    """
    Three-method ensemble anomaly detector:
      1. Isolation Forest  — unsupervised ML, detects global outliers
      2. Z-Score           — statistical, detects extreme absolute values
      3. Rolling IQR       — statistical, detects local trend deviations
    Combined via majority vote (2 of 3 must agree).
    """
    def __init__(self, contamination=0.05):
        self.contamination = contamination
        self.iso_forest = IsolationForest(
            contamination=contamination, random_state=42, n_estimators=100)

    def detect(self, series: pd.Series) -> pd.DataFrame:
        df = pd.DataFrame({"value": series.values}, index=series.index)

        # Method 1: Isolation Forest
        features     = self._build_features(df["value"])
        iso_labels   = self.iso_forest.fit_predict(features)
        iso_scores   = self.iso_forest.score_samples(features)
        df["iso_anomaly"] = (iso_labels == -1).astype(int)
        df["iso_score"]   = -iso_scores

        # Method 2: Z-Score
        mean = df["value"].mean()
        std  = df["value"].std()
        df["zscore"]    = (df["value"] - mean) / (std + 1e-9)
        df["z_anomaly"] = (df["zscore"].abs() > 3.0).astype(int)

        # Method 3: Rolling IQR
        window   = 30
        roll_q1  = df["value"].rolling(window, min_periods=10).quantile(0.25)
        roll_q3  = df["value"].rolling(window, min_periods=10).quantile(0.75)
        roll_iqr = roll_q3 - roll_q1
        lower    = roll_q1 - 2.0 * roll_iqr
        upper    = roll_q3 + 2.0 * roll_iqr
        df["iqr_anomaly"] = ((df["value"] < lower) | (df["value"] > upper)).astype(int)

        # Majority vote
        df["vote_sum"]   = df["iso_anomaly"] + df["z_anomaly"] + df["iqr_anomaly"]
        df["is_anomaly"] = (df["vote_sum"] >= 2).astype(int)

        # Label type
        df["anomaly_type"] = "normal"
        mask = df["is_anomaly"] == 1
        df.loc[mask & (df["value"] > mean + 2*std), "anomaly_type"] = "demand_spike"
        df.loc[mask & (df["value"] < mean - 2*std), "anomaly_type"] = "demand_drop"
        df.loc[mask & (df["anomaly_type"] == "normal"), "anomaly_type"] = "irregular_pattern"

        return df

    def _build_features(self, series):
        vals   = series.values.reshape(-1, 1)
        roll7  = series.rolling(7,  min_periods=1).mean().values.reshape(-1, 1)
        roll30 = series.rolling(30, min_periods=1).mean().values.reshape(-1, 1)
        diff1  = series.diff(1).fillna(0).values.reshape(-1, 1)
        diff7  = series.diff(7).fillna(0).values.reshape(-1, 1)
        return np.hstack([vals, roll7, roll30, diff1, diff7])

    def summarise(self, anomaly_df) -> dict:
        total     = len(anomaly_df)
        n_anomaly = anomaly_df["is_anomaly"].sum()
        rate      = n_anomaly / total
        spikes    = (anomaly_df["anomaly_type"] == "demand_spike").sum()
        drops     = (anomaly_df["anomaly_type"] == "demand_drop").sum()
        irregular = (anomaly_df["anomaly_type"] == "irregular_pattern").sum()
        recent    = int(anomaly_df.tail(60)["is_anomaly"].sum())
        severity  = "LOW"
        if rate > 0.10 or recent > 5:  severity = "HIGH"
        elif rate > 0.05 or recent > 2: severity = "MEDIUM"
        return {
            "total_anomalies": int(n_anomaly), "anomaly_rate": round(rate, 4),
            "spikes": int(spikes), "drops": int(drops),
            "irregular": int(irregular), "recent_60d": recent, "severity": severity,
        }


# ==========================================
# EXPERT SYSTEM
# ==========================================
class SimpleExpertSystem:
    def __init__(self, df, predictions=None, forecast_days=30,
                 damaged_units=0, anomaly_summary=None):
        self.df              = df
        self.predictions     = predictions
        self.forecast_days   = forecast_days
        self.damaged_units   = damaged_units
        self.anomaly_summary = anomaly_summary or {}
        self.MIN_STOCK_DAYS  = 21
        self.MAX_STOCK_DAYS  = 45
        self.rules_fired     = []
        self.recommendations = []
        self.alerts          = []
        self.risk_level      = "LOW"

    def apply_rules(self):
        recent = self.df.tail(30)
        col = 'Quantity_Sold' if 'Quantity_Sold' in recent.columns else 'y'
        self.avg_daily_sales = recent[col].mean() if col in recent.columns else 0
        raw_stock = recent['Opening_Stock'].iloc[-1] if 'Opening_Stock' in recent.columns else 0
        self.current_stock = max(raw_stock - self.damaged_units, 0)
        self.days_of_stock = self.current_stock / self.avg_daily_sales if self.avg_daily_sales > 0 else 0

        # Rule 1: Low Stock
        if self.days_of_stock < self.MIN_STOCK_DAYS:
            self.rules_fired.append("Rule 1: Low Stock Detected")
            self.alerts.append("⚠️ LOW STOCK WARNING")
            self.risk_level = "HIGH"
            self.recommendations.append({
                "priority":"HIGH","category":"Replenishment",
                "action":f"Order {int(self.avg_daily_sales*30)} units ASAP.",
                "reason":f"Inventory covers only {self.days_of_stock:.1f} days (below {self.MIN_STOCK_DAYS}-day minimum)."
            })
        # Rule 2: Excess Stock
        elif self.days_of_stock > self.MAX_STOCK_DAYS:
            self.rules_fired.append("Rule 2: Excess Stock Detected")
            self.risk_level = "MEDIUM"
            self.recommendations.append({
                "priority":"LOW","category":"Overstock",
                "action":"Pause purchasing.",
                "reason":f"Inventory covers {self.days_of_stock:.1f} days (exceeds {self.MAX_STOCK_DAYS}-day maximum)."
            })
        # Rule 3: Healthy
        else:
            self.rules_fired.append("Rule 3: Healthy Inventory Level")
            self.recommendations.append({
                "priority":"LOW","category":"Optimization",
                "action":"Maintain current operations.",
                "reason":f"Stock at optimal {self.days_of_stock:.1f} days."
            })

        # Rule 4: Demand Spike
        if self.predictions is not None:
            max_pred = np.max(self.predictions)
            if max_pred > (self.avg_daily_sales * 1.5):
                self.rules_fired.append("Rule 4: AI Demand Spike Predicted")
                self.alerts.append("🔥 AI DEMAND SPIKE DETECTED")
                self.risk_level = "CRITICAL"
                self.recommendations.append({
                    "priority":"CRITICAL","category":"AI Forecast",
                    "action":"Prepare warehouse for incoming surge.",
                    "reason":f"AI predicts peak of {int(max_pred)} units/day (50%+ above normal)."
                })

        # Rule 5: CV Damage
        if self.damaged_units > 0:
            self.rules_fired.append("Rule 5: Damaged Stock Detected")
            self.alerts.append(f"🔍 DAMAGE ALERT: {self.damaged_units} units flagged")
            pct = self.damaged_units / max(raw_stock, 1)
            self.recommendations.append({
                "priority":"HIGH" if pct > 0.10 else "MEDIUM",
                "category":"Quality Control",
                "action":f"Quarantine {self.damaged_units} damaged units. Contact supplier.",
                "reason":f"{pct:.0%} of stock flagged by CV subsystem."
            })

        # Rule 6: Anomaly Alert
        sev    = self.anomaly_summary.get("severity","LOW")
        recent = self.anomaly_summary.get("recent_60d",0)
        if sev in ("MEDIUM","HIGH"):
            self.rules_fired.append("Rule 6: Historical Anomalies Detected")
            self.alerts.append(f"📊 ANOMALY ALERT: {recent} anomalies in last 60 days")
            if sev == "HIGH" and self.risk_level not in ("CRITICAL",):
                self.risk_level = "HIGH"
            spikes = self.anomaly_summary.get("spikes",0)
            drops  = self.anomaly_summary.get("drops",0)
            note   = []
            if spikes: note.append(f"{spikes} spike(s)")
            if drops:  note.append(f"{drops} drop(s)")
            self.recommendations.append({
                "priority":sev,"category":"Demand Anomaly",
                "action":"Review anomaly periods before confirming forecast.",
                "reason":f"Detected {', '.join(note)} in recent history — may affect forecast accuracy."
            })

    def generate_report(self):
        return {
            "risk_level":self.risk_level, "alerts":self.alerts,
            "rules_fired":self.rules_fired, "recommendations":self.recommendations,
            "metrics":{
                "avg_daily_sales":self.avg_daily_sales,
                "current_stock":self.current_stock,
                "days_of_stock":self.days_of_stock,
                "damaged_units":self.damaged_units,
                "anomaly_count":self.anomaly_summary.get("total_anomalies",0),
            }
        }


# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(page_title="SmartStock AI", page_icon="📦", layout="wide")
st.markdown("""
<style>
.main{background-color:#f5f5f5}
.stButton>button{width:100%;background-color:#0068c9;color:white;font-weight:600;padding:12px;border-radius:8px}
.expert-box{background:#fff;padding:16px;border-radius:8px;border-left:5px solid #6c757d;margin:12px 0;box-shadow:0 2px 4px rgba(0,0,0,0.08)}
.critical{border-left-color:#dc3545;background-color:#fff5f5}
.high{border-left-color:#fd7e14;background-color:#fff8f0}
.medium{border-left-color:#0dcaf0;background-color:#f0fcff}
.low{border-left-color:#198754;background-color:#f0fff4}
.alert-banner{padding:12px 20px;border-radius:6px;margin:10px 0;font-weight:600;text-align:center}
.banner-critical{background-color:#dc3545;color:white}
.product-header{background:linear-gradient(135deg,#667eea 0%,#764ba2 100%);color:white;padding:20px;border-radius:10px;margin-bottom:20px}
.damage-badge-damaged{background:#dc3545;color:white;padding:3px 12px;border-radius:20px;font-weight:700;font-size:.85em}
.damage-badge-undamaged{background:#198754;color:white;padding:3px 12px;border-radius:20px;font-weight:700;font-size:.85em}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="product-header">
    <h1>📦 SmartStock AI — Intelligent Inventory System</h1>
    <p style="margin:5px 0">
        <strong>Product:</strong> Industrial Hydraulic Filter v2 &nbsp;|&nbsp;
        <strong>Warehouse:</strong> WH-SG-JURONG-01 &nbsp;|&nbsp;
        <strong>Supplier:</strong> Bosch Rexroth AG
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# DATA LOADING
# ==========================================
@st.cache_data
def load_data():
    for path in ["inventory_data.csv", "/mnt/user-data/uploads/inventory_data.csv"]:
        if os.path.exists(path):
            df = pd.read_csv(path)
            df = df.rename(columns={'Date':'ds','Quantity_Sold':'y'})
            df['ds'] = pd.to_datetime(df['ds'])
            return df
    dates = pd.date_range(end=datetime.today(), periods=730)
    y     = np.maximum(np.random.normal(55,15,730),5).astype(int)
    stock = np.maximum(np.random.normal(450,80,730),50).astype(int)
    p     = 145.5
    return pd.DataFrame({'ds':dates,'y':y,'Opening_Stock':stock,
                         'Unit_Price_SGD':p,'Total_Revenue':y*p,'Gross_Profit':y*(p-85),
                         'Supplier_ID':'SUP-BOSCH-DE','Warehouse_ID':'WH-SG-JURONG-01',
                         'Transaction_ID':[f'TRX-{100000+i}' for i in range(730)]})

df = load_data()


# ==========================================
# SIDEBAR
# ==========================================
st.sidebar.header("⚙️ AI Configuration")

st.sidebar.subheader("1. Forecasting Engine")
model_choice = st.sidebar.radio("Algorithm:", (
    "1D CNN (Deep Learning)",
    "Facebook Prophet (Time Series)",
    "Bayesian Ridge (Probabilistic)",
    "Random Forest (Ensemble ML)"
))

st.sidebar.subheader("2. Forecast Horizon")
days_to_predict = st.sidebar.slider("Days", 7, 90, 30)

st.sidebar.markdown("---")
st.sidebar.subheader("3. Anomaly Detection")
anomaly_sensitivity = st.sidebar.slider("Sensitivity (%)", 1, 15, 5,
    help="Higher = more anomalies flagged")

st.sidebar.markdown("---")
st.sidebar.subheader("4. Expert System")
enable_expert = st.sidebar.checkbox("Enable Expert System", value=True)
if enable_expert:
    st.sidebar.success("🧠 Expert System: ACTIVE")

st.sidebar.markdown("---")
st.sidebar.subheader("5. CV Model")
cv_model_choice = st.sidebar.radio("CV Model:", ("MobileNetV2","YOLOv8n-cls"))

st.sidebar.markdown("---")
st.sidebar.caption("ICT304 · SmartStock v2.0")
st.sidebar.caption("Vishnu · Sudheep · Ashik")


# ==========================================
# TABS
# ==========================================
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Demand Forecasting",
    "🚨 Anomaly Detection",
    "🔍 Damage Detection (CV)",
    "📊 Model Comparison"
])


# ══ TAB 1: FORECASTING ══════════════════════════════════════════════════════
with tab1:
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total Revenue",    f"SGD {df['Total_Revenue'].sum():,.0f}")
    c2.metric("Unit Price",       f"SGD {df['Unit_Price_SGD'].iloc[-1]:.2f}")
    c3.metric("30-Day Avg Sales", f"{df.tail(30)['y'].mean():.1f} units")
    dmg  = st.session_state.get("damaged_units",0)
    stk  = int(df['Opening_Stock'].iloc[-1]) if 'Opening_Stock' in df.columns else 0
    c4.metric("Effective Stock",  f"{stk-dmg} units",
              delta=f"-{dmg} damaged" if dmg>0 else None, delta_color="inverse")

    st.subheader("📊 Historical Sales & Stock Trends")
    fh = go.Figure()
    fh.add_trace(go.Scatter(x=df['ds'],y=df['y'],name='Daily Sales',
                            line=dict(color='#3366cc',width=2),yaxis='y'))
    if 'Opening_Stock' in df.columns:
        fh.add_trace(go.Scatter(x=df['ds'],y=df['Opening_Stock'],name='Stock Level',
                                line=dict(color='#dc3912',width=1,dash='dot'),yaxis='y2'))
    fh.update_layout(height=380,xaxis_title="Date",
                     yaxis=dict(title="Units Sold",side='left'),
                     yaxis2=dict(title="Stock Level",side='right',overlaying='y'),
                     hovermode='x unified',
                     legend=dict(orientation="h",yanchor="bottom",y=1.02,xanchor="right",x=1))
    st.plotly_chart(fh, use_container_width=True)

    st.markdown("---")
    st.markdown("### 🔮 AI-Powered Demand Forecasting")

    if st.button("🚀 Run Forecast Model", type="primary", key="run_forecast"):
        with st.spinner(f"Training {model_choice}..."):
            ff = go.Figure()
            ff.add_trace(go.Scatter(x=df['ds'],y=df['y'],name='Historical',
                                    line=dict(color='lightgrey',width=1)))
            predictions, future_dates = [], []

            if "CNN" in model_choice:
                if not TORCH_AVAILABLE:
                    st.error("Install PyTorch: pip install torch")
                    st.stop()
                look_back = 30
                scaler = MinMaxScaler()
                scaled = scaler.fit_transform(df[['y']].values).flatten()
                Xc = np.array([scaled[i:i+look_back] for i in range(len(scaled)-look_back)])
                yc = scaled[look_back:]
                Xt = torch.tensor(Xc[:,np.newaxis,:], dtype=torch.float32)
                yt = torch.tensor(yc[:,np.newaxis],   dtype=torch.float32)
                cnn = CNN1D()
                opt = torch.optim.Adam(cnn.parameters(), lr=1e-3)
                cnn.train()
                for _ in range(60):
                    opt.zero_grad()
                    nn.MSELoss()(cnn(Xt), yt).backward()
                    opt.step()
                cnn.eval()
                window = list(scaled[-look_back:])
                ps = []
                with torch.no_grad():
                    for _ in range(days_to_predict):
                        inp = torch.tensor([[window[-look_back:]]], dtype=torch.float32)
                        p   = cnn(inp).item()
                        ps.append(p); window.append(p)
                predictions  = np.maximum(scaler.inverse_transform(np.array(ps).reshape(-1,1)).flatten(), 0)
                future_dates = pd.date_range(df['ds'].iloc[-1]+pd.Timedelta(days=1), periods=days_to_predict)
                color = '#8a2be2'

            elif "Prophet" in model_choice:
                m = Prophet(daily_seasonality=True, weekly_seasonality=True)
                m.fit(df[['ds','y']])
                future       = m.make_future_dataframe(periods=days_to_predict)
                fc           = m.predict(future)
                predictions  = fc.tail(days_to_predict)['yhat'].values
                future_dates = fc.tail(days_to_predict)['ds']
                color = '#00a86b'

            else:
                dfm = df[['y']].copy()
                for i in range(1,31): dfm[f'lag_{i}'] = dfm['y'].shift(i)
                dfm = dfm.dropna()
                Xm, ym = dfm.drop('y',axis=1), dfm['y']
                if "Bayesian" in model_choice:
                    msk = BayesianRidge(); color = '#ff8c00'
                else:
                    msk = RandomForestRegressor(n_estimators=100,random_state=42,max_depth=10)
                    color = '#dc143c'
                msk.fit(Xm,ym)
                cb = Xm.iloc[-1].values.reshape(1,-1); ps2 = []
                for _ in range(days_to_predict):
                    p = max(0, msk.predict(cb)[0])
                    ps2.append(p); cb = np.roll(cb,1); cb[0,0] = p
                predictions  = ps2
                future_dates = pd.date_range(df['ds'].iloc[-1]+pd.Timedelta(days=1), periods=days_to_predict)

            st.session_state["predictions"]  = predictions
            st.session_state["future_dates"] = list(future_dates)

            ff.add_trace(go.Scatter(x=future_dates,y=predictions,name='Forecast',
                                    line=dict(color=color,width=3)))
            ff.update_layout(height=420, xaxis_title="Date", yaxis_title="Units", hovermode='x unified')
            st.success(f"✅ Forecast complete — {model_choice}")
            st.plotly_chart(ff, use_container_width=True)

            if enable_expert:
                st.markdown("---")
                st.markdown("## 🧠 Expert System Recommendations")
                expert = SimpleExpertSystem(
                    df, predictions, days_to_predict,
                    st.session_state.get("damaged_units",0),
                    st.session_state.get("anomaly_summary",{})
                )
                expert.apply_rules()
                report = expert.generate_report()

                for alert in report['alerts']:
                    st.markdown(f'<div class="alert-banner banner-critical">{alert}</div>',
                                unsafe_allow_html=True)

                ri = {"LOW":"🟢","MEDIUM":"🟡","HIGH":"🟠","CRITICAL":"🔴"}
                k1,k2,k3,k4,k5 = st.columns(5)
                k1.metric("Risk Level",    f"{ri.get(report['risk_level'],'⚪')} {report['risk_level']}")
                k2.metric("Days of Stock", f"{report['metrics']['days_of_stock']:.1f}")
                k3.metric("Rules Fired",   str(len(report['rules_fired'])))
                k4.metric("Damaged Units", str(report['metrics']['damaged_units']))
                k5.metric("Anomalies",     str(report['metrics']['anomaly_count']))

                st.markdown("#### 💡 Recommendations")
                for rec in report['recommendations']:
                    st.markdown(f"""
                    <div class="expert-box {rec['priority'].lower()}">
                        <strong>[{rec['priority']}] {rec['category']}</strong><br/>
                        <strong>Action:</strong> {rec['action']}<br/>
                        <em>Reason:</em> {rec['reason']}
                    </div>""", unsafe_allow_html=True)

                with st.expander("🔍 Rule Engine"):
                    st.markdown("""
| Rule | Condition | Priority |
|------|-----------|----------|
| 1 | Stock < 21 days | HIGH |
| 2 | Stock > 45 days | MEDIUM |
| 3 | Stock 21–45 days | LOW |
| 4 | Forecast peak > 150% avg | CRITICAL |
| 5 | CV detects damaged units | HIGH/MEDIUM |
| 6 | Anomaly detector HIGH/MEDIUM severity | HIGH/MEDIUM |
""")


# ══ TAB 2: ANOMALY DETECTION ════════════════════════════════════════════════
with tab2:
    st.header("🚨 Anomaly Detection")
    st.markdown("Identifies **demand spikes**, **sudden drops**, and **irregular patterns** "
                "in sales history using an ensemble of three AI methods.")

    det = AnomalyDetector(contamination=anomaly_sensitivity/100.0)
    with st.spinner("Running anomaly detection..."):
        adf     = det.detect(df.set_index('ds')['y'])
        summary = det.summarise(adf)
        st.session_state["anomaly_summary"] = summary

    sev_icon = {"LOW":"🟢","MEDIUM":"🟡","HIGH":"🔴"}
    k1,k2,k3,k4,k5 = st.columns(5)
    k1.metric("Total Anomalies", summary["total_anomalies"])
    k2.metric("Anomaly Rate",    f"{summary['anomaly_rate']:.1%}")
    k3.metric("Spikes",          summary["spikes"])
    k4.metric("Drops",           summary["drops"])
    k5.metric("Severity",        f"{sev_icon.get(summary['severity'],'⚪')} {summary['severity']}")

    st.markdown("---")
    st.subheader("Sales history with anomalies highlighted")
    fa = go.Figure()
    fa.add_trace(go.Scatter(x=adf.index, y=adf["value"], mode="lines",
                            name="Sales", line=dict(color="#3366cc",width=1.5)))
    for atype, label, color, sym in [
        ("demand_spike",      "Demand spike",      "#dc3545","triangle-up"),
        ("demand_drop",       "Demand drop",       "#fd7e14","triangle-down"),
        ("irregular_pattern", "Irregular pattern", "#6f42c1","diamond"),
    ]:
        sub = adf[adf["anomaly_type"]==atype]
        if len(sub):
            fa.add_trace(go.Scatter(x=sub.index, y=sub["value"], mode="markers",
                                    name=label, marker=dict(color=color,size=10,symbol=sym,
                                    line=dict(color="white",width=1))))
    fa.update_layout(height=420, xaxis_title="Date", yaxis_title="Units Sold",
                     hovermode="x unified",
                     legend=dict(orientation="h",y=1.08))
    st.plotly_chart(fa, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        counts = {
            "Isolation Forest": int(adf["iso_anomaly"].sum()),
            "Z-Score":          int(adf["z_anomaly"].sum()),
            "Rolling IQR":      int(adf["iqr_anomaly"].sum()),
            "Majority Vote":    int(adf["is_anomaly"].sum()),
        }
        fb = go.Figure(go.Bar(x=list(counts.keys()), y=list(counts.values()),
                              marker_color=["#3366cc","#00a86b","#ff8c00","#dc3545"]))
        fb.update_layout(height=300, title="Anomalies per method", yaxis_title="Count")
        st.plotly_chart(fb, use_container_width=True)

    with col_b:
        fsc = go.Figure(go.Histogram(x=adf["iso_score"], nbinsx=40,
                                     marker_color="#6f42c1", opacity=0.75))
        fsc.update_layout(height=300, title="Isolation Forest score distribution",
                          xaxis_title="Score (higher = more anomalous)", yaxis_title="Frequency")
        st.plotly_chart(fsc, use_container_width=True)

    st.subheader("Detected anomaly events")
    events = adf[adf["is_anomaly"]==1][["value","anomaly_type","zscore","iso_score","vote_sum"]].copy()
    events.index.name = "Date"
    events.columns    = ["Units Sold","Type","Z-Score","Isolation Score","Votes (of 3)"]
    if len(events):
        st.dataframe(events.sort_index(ascending=False), use_container_width=True, height=300)
    else:
        st.success("No anomalies detected at current sensitivity.")

    with st.expander("🔍 How it works"):
        st.markdown("""
| Method | Type | Best at detecting |
|--------|------|-------------------|
| **Isolation Forest** | Unsupervised ML | Global outliers, rare events |
| **Z-Score** | Statistical | Extreme absolute values (>3σ) |
| **Rolling IQR** | Statistical | Local spikes vs 30-day trend |
| **Majority Vote** | Ensemble | Robust — requires 2 of 3 to agree |
        """)


# ══ TAB 3: CV DAMAGE DETECTION ══════════════════════════════════════════════
with tab3:
    st.header("🔍 Damaged Goods Detection")
    st.markdown("Upload product images. Results feed directly into the Expert System.")

    @st.cache_resource
    def get_cv_detector(model_type):
        cv_dir = Path(__file__).parent / "cv_subsystem"
        if cv_dir.exists():
            sys.path.insert(0, str(cv_dir))
        try:
            from cv_inference import DamageDetector
        except ImportError:
            return None
        key = "mobilenet" if "MobileNet" in model_type else "yolo"
        wp  = {"mobilenet":"models/mobilenet_best.pth",
               "yolo":"models/smartstock_yolo/weights/best.pt"}[key]
        has = Path(wp).exists()
        return DamageDetector(model_type=key, weights_path=wp if has else None,
                              demo_mode=not has)

    cv_det = get_cv_detector(cv_model_choice)

    cl, cr = st.columns([1,1])
    with cl:
        uploaded = st.file_uploader("Upload images", type=["jpg","jpeg","png"],
                                    accept_multiple_files=True)
        batch_n  = st.number_input("Units this batch represents", 1, 10000, 100)
        run_cv   = st.button("🔍 Analyse", type="primary",
                             disabled=(not uploaded or cv_det is None),
                             use_container_width=True)
    with cr:
        if run_cv and uploaded:
            from PIL import Image
            results, pb = [], st.progress(0)
            for i,f in enumerate(uploaded):
                img = Image.open(f).convert("RGB")
                r   = cv_det.predict(img)
                r["filename"] = f.name; r["image"] = img
                results.append(r)
                pb.progress((i+1)/len(uploaded))
            nd  = sum(1 for r in results if r["label"]=="damaged")
            dr  = nd/len(results)
            est = int(dr*batch_n)
            st.session_state["damaged_units"] = est
            st.session_state["cv_results"]    = results
            st.metric("Analysed",len(results))
            ca,cb_ = st.columns(2)
            ca.metric("Damaged",nd); cb_.metric("Undamaged",len(results)-nd)
            st.metric("Est. damaged units", est, delta=f"{dr:.0%} rate")
            if est>0:
                st.warning(f"⚠️ Effective stock reduced by {est} units.")

    if "cv_results" in st.session_state:
        st.markdown("---")
        st.subheader("Per-image results")
        for r in st.session_state["cv_results"]:
            ic,inf = st.columns([1,3])
            with ic: st.image(r["image"],width=100)
            with inf:
                st.markdown(
                    f"**{r['filename']}** &nbsp;"
                    f"<span class='damage-badge-{r[\"label\"]}'>{r['label'].upper()}</span> &nbsp;"
                    f"Confidence: **{r['confidence']:.1%}** &nbsp;"
                    f"<small>({r['model_used']})</small>",
                    unsafe_allow_html=True)
                bar = go.Figure(go.Bar(x=[r["damaged_prob"],1-r["damaged_prob"]],
                                       y=["damaged","undamaged"],orientation="h",
                                       marker_color=["#dc3545","#198754"]))
                bar.update_layout(height=70,margin=dict(t=0,b=0,l=0,r=0),
                                  showlegend=False,xaxis=dict(range=[0,1]))
                st.plotly_chart(bar,use_container_width=True)


# ══ TAB 4: MODEL COMPARISON ═════════════════════════════════════════════════
with tab4:
    st.header("📊 Model Comparison & Evaluation")

    mp = Path("models/mobilenet_metrics.json")
    yp = Path("models/yolo_metrics.json")

    if mp.exists() and yp.exists():
        with open(mp) as f: mm = json.load(f)
        with open(yp) as f: ym = json.load(f)
        cmp = pd.DataFrame([
            {"Model":"MobileNetV2", "Accuracy":mm["accuracy"],"Precision":mm["precision"],"Recall":mm["recall"],"F1":mm["f1"]},
            {"Model":"YOLOv8n-cls","Accuracy":ym["accuracy"],"Precision":ym["precision"],"Recall":ym["recall"],"F1":ym["f1"]},
        ])
        st.dataframe(cmp.set_index("Model").style.highlight_max(axis=0), use_container_width=True)
        fc2 = go.Figure()
        for _,row in cmp.iterrows():
            fc2.add_trace(go.Bar(name=row["Model"],
                                 x=["Accuracy","Precision","Recall","F1"],
                                 y=[row.Accuracy,row.Precision,row.Recall,row.F1]))
        fc2.update_layout(barmode="group",height=350,yaxis=dict(range=[0,1.05]),
                          title="CV Model Performance — Test Set")
        st.plotly_chart(fc2, use_container_width=True)
    else:
        st.info("Train models first to see live results.")
        st.code("python cv_subsystem/train_mobilenet.py --data_dir dataset --epochs 15\npython cv_subsystem/train_yolov8.py --data_dir dataset --epochs 30")
        st.dataframe(pd.DataFrame([
            {"Model":"MobileNetV2", "Expected Accuracy":"~92–95%","F1":"~0.91–0.94","Params":"3.4M","Inference":"~20ms"},
            {"Model":"YOLOv8n-cls","Expected Accuracy":"~93–96%","F1":"~0.92–0.95","Params":"1.9M","Inference":"~8ms"},
        ]).set_index("Model"), use_container_width=True)

    st.markdown("---")
    st.subheader("Anomaly detection methods")
    st.dataframe(pd.DataFrame([
        {"Method":"Isolation Forest","Type":"Unsupervised ML","Best for":"Global outliers"},
        {"Method":"Z-Score",         "Type":"Statistical",   "Best for":"Extreme values (>3σ)"},
        {"Method":"Rolling IQR",     "Type":"Statistical",   "Best for":"Local trend deviations"},
        {"Method":"Majority Vote",   "Type":"Ensemble",      "Best for":"Robust combined detection"},
    ]).set_index("Method"), use_container_width=True)

    st.subheader("CV model comparison")
    st.dataframe(pd.DataFrame([
        {"Criterion":"Architecture",   "MobileNetV2":"Inverted residuals + depthwise separable conv","YOLOv8n-cls":"CSPNet backbone, unified head"},
        {"Criterion":"Pre-training",   "MobileNetV2":"ImageNet 1.28M images","YOLOv8n-cls":"COCO + ImageNet"},
        {"Criterion":"Inference",      "MobileNetV2":"~20ms CPU","YOLOv8n-cls":"~8ms CPU"},
        {"Criterion":"Model size",     "MobileNetV2":"~14MB","YOLOv8n-cls":"~6MB"},
        {"Criterion":"Best for",       "MobileNetV2":"Reliable baseline","YOLOv8n-cls":"Production / edge"},
    ]).set_index("Criterion"), use_container_width=True)
