# 4 health-risk classes (1 = Good + Moderate ... 4 = Very Unhealthy + Hazardous)
CLASS_COLOR = {1: "#4a9c5d", 2: "#e3c046", 3: "#e07b39", 4: "#c0392b"}
CLASS_NAME = {1: "Good", 2: "Unhealthy for sensitive groups", 3: "Unhealthy", 4: "Very unhealthy"}

# EPA PM2.5 value (µg/m³) where each class starts
CLASS_START = {2: 35.5, 3: 55.5, 4: 125.5}

MODEL_COLOR = {"persistence": "#808080", "lstm": "#3b6ea5", "graph": "#7a5195", "nograph": "#8c6d46"}
MODEL_NAME = {"persistence": "Persistence baseline", "lstm": "LSTM",
              "graph": "GNN-LSTM", "nograph": "Graph-removed shared LSTM"}

STATION_COLOR = {"Bhaktapur": "#1f4e79", "Khumaltar": "#6a3d9a",
                 "Ratnapark": "#8c564b", "Shankhapark": "#4d4d4d"}

# data sets in the split timeline (no green/yellow/orange/red, those are the risk classes)
SPLIT_COLOR = {"train": "#3b6ea5", "val": "#17becf", "test": "#000000"}

# light to dark blue for longer horizons
HORIZON_COLOR = {"24": "#9ecae1", "48": "#4292c6", "72": "#08519c"}

CMAP_PM25 = "YlOrRd"   # concentration
CMAP_CORR = "Blues"    # correlation
CMAP_COUNT = "Blues"   # counts


def add_class_lines(ax, labels=True):
    # dashed line at each EPA class boundary
    for c, y in CLASS_START.items():
        ax.axhline(y, color=CLASS_COLOR[c], ls="--", lw=0.9, label=f"{CLASS_NAME[c]} ({y})" if labels else None)
