import os
from collections import Counter
import matplotlib.pyplot as plt

CLASS_NAMES = {
    0: "Bhindi Masala",  1: "Paneer Curry",    2: "Chutney",        3: "Bread",
    4: "Poha",           5: "Soup",            6: "Aloo beans",     7: "Lauki Masala",
    8: "Egg Bhurji",     9: "Chicken Curry",  10: "Cake",          11: "Curd",
   12: "Gobi Sabji",    13: "Dum Aloo",       14: "Bhaji",         15: "Chilli Potato",
   16: "Kerala Sabji",  17: "Chapati",        18: "Tea",           19: "Achar",
   20: "Besan Chilla",  21: "Sandwich",       22: "Bhatura",       23: "Upma",
   24: "Aloo sabji",    25: "Biryani",        26: "Halwa",         27: "Palak Paneer",
   28: "Chaat",         29: "Idli",           30: "Mysore Pak",    31: "Raita",
   32: "Vada",          33: "Omelette",       34: "Pakora",        35: "Gulab Jamun",
   36: "Fried Rice",    37: "Noodles",        38: "Salad",         39: "White Rice",
   40: "Mysore Bonda",  41: "Poori",          42: "Malpua",        43: "Rasam",
   44: "Phirni",        45: "Uttapam",        46: "Khichdi",       47: "Paratha",
   48: "Apple",         49: "Dal",            50: "Pulao",         51: "Naan",
   52: "Aloo palak",    53: "Aloo matar",     54: "Gajar Ka Halwa",55: "Sauce",
   56: "Kheer",         57: "Laddu",          58: "Palak Corn",    59: "Baigan Sabji",
   60: "Juice",         61: "Lemon Rice",     62: "Papad",
}

data_paths = [
    "/home/soumen/RASOI_v2/train data_v3/train/labels",
    "/home/soumen/RASOI_v2/train data_v3/val/labels",
    "/home/soumen/RASOI_v2/train data_v3/test/labels",
]

# Count class occurrences across all label files
counts = Counter()
for folder in data_paths:
    for fname in os.listdir(folder):
        if not fname.endswith(".txt"):
            continue
        with open(os.path.join(folder, fname)) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                cls_id = int(line.split()[0])
                counts[cls_id] += 1

# Sort by count descending
sorted_items = sorted(counts.items(), key=lambda x: x[1], reverse=True)
ids    = [k for k, _ in sorted_items]
values = [v for _, v in sorted_items]
labels = [CLASS_NAMES.get(i, str(i)) for i in ids]

# Build maximally distinct colors via HSV spacing
colors = [plt.colormaps["hsv"](i / len(ids)) for i in range(len(ids))]

# --- Pie chart ---
fig, ax = plt.subplots(figsize=(20, 14))

wedges, texts, autotexts = ax.pie(
    values,
    labels=None,
    autopct=lambda pct: f"{pct:.1f}%" if pct >= 1.5 else "",
    colors=colors,
    startangle=140,
    pctdistance=0.82,
)
for at in autotexts:
    at.set_fontsize(7)
    at.set_fontweight("bold")

legend_labels = [f"{lbl} ({v})" for lbl, v in zip(labels, values)]
mid = len(wedges) // 2

fig.legend(wedges[:mid], legend_labels[:mid],
           title="Class (count)", loc="center left",
           bbox_to_anchor=(0.13, 0.5), bbox_transform=fig.transFigure,
           ncol=1, fontsize=14, title_fontsize=15, frameon=True)
fig.legend(wedges[mid:], legend_labels[mid:],
           title="Class (count)", loc="center right",
           bbox_to_anchor=(0.87, 0.5), bbox_transform=fig.transFigure,
           ncol=1, fontsize=14, title_fontsize=15, frameon=True)

total = sum(values)
fig.suptitle(f"YOLO Class Distribution  —  {total} annotations across train/val/test",
             fontsize=13, y=0.98)

plt.subplots_adjust(left=0.28, right=0.72, top=0.94, bottom=0.04)
save_path = "/home/soumen/RASOI_v2/class_distribution.png"
plt.savefig(save_path, dpi=150, bbox_inches="tight")
print(f"Saved: {save_path}")
plt.show()
