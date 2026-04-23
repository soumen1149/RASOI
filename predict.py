from ultralytics import YOLO

class_mapper = {
    0: "Bhindi Masala",
    1: "Paneer Curry",
    2: "Chutney",
    3: "Bread",
    4: "Poha",
    5: "Soup",
    6: "Aloo beans",
    7: "Lauki Masala",
    8: "Egg Bhurji",
    9: "Chicken Curry",
    10: "Cake",
    11: "Curd",
    12: "Gobi Sabji",
    13: "Dum Aloo",
    14: "Bhaji",
    15: "Chilli Potato",
    16: "Kerala Sabji",
    17: "Chapati",
    18: "Tea",
    19: "Achar",
    20: "Besan Chilla",
    21: "Sandwich",
    22: "Bhatura",
    23: "Upma",
    24: "Aloo sabji",
    25: "Biryani",
    26: "Halwa",
    27: "Palak Paneer",
    28: "Chaat",
    29: "Idli",
    30: "Mysore Pak",
    31: "Raita",
    32: "Vada",
    33: "Omelette",
    34: "Pakora",
    35: "Gulab Jamun",
    36: "Fried Rice",
    37: "Noodles",
    38: "Salad",
    39: "White Rice",
    40: "Mysore Bonda",
    41: "Poori",
    42: "Malpua",
    43: "Rasam",
    44: "Phirni",
    45: "Uttapam",
    46: "Khichdi",
    47: "Paratha",
    48: "Apple",
    49: "Dal",
    50: "Pulao",
    51: "Naan",
    52: "Aloo palak",
    53: "Aloo matar",
    54: "Gajar Ka Halwa",
    55: "Sauce",
    56: "Kheer",
    57: "Laddu",
    58: "Palak Corn",
    59: "Baigan Sabji",
    60: "Juice",
    61: "Lemon Rice",
    62: "Papad",
    63: "Banana"
}
model = YOLO("/home/soumen/RASOI_v2/runs/detect/train3/weights/best.pt")
result = model.predict(
    "/home/soumen/RASOI_v2/train data_v3/val/images",
    conf=0.25,
    iou=0.7
)

for r in result:
    print("="*70)
    print(r.path)
    print([class_mapper[c.item()] for c in r.boxes.cls])
    print(r.boxes.conf)
    print("="*70)