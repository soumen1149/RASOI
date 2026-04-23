from collections import deque, defaultdict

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


def build_level_map(parent_map, num_nodes=125, leaf_nodes=63):
    """
    Returns:
        depth      : list[int]  — depth of each node (root=0)
        levels     : dict[int -> list[int]]  — all nodes at each depth level
        children   : dict[int -> list[int]]  — direct children of each node
        root       : int  — root node id
    """
    children = {i: [] for i in range(num_nodes)}
    for child, parent in parent_map.items():
        children[parent].append(child)

    root = next(i for i in range(num_nodes) if i not in parent_map)

    depth = [-1] * num_nodes
    depth[root] = 0
    queue = deque([root])
    while queue:
        node = queue.popleft()
        for child in children[node]:
            depth[child] = depth[node] + 1
            queue.append(child)

    levels = defaultdict(list)
    for node, d in enumerate(depth):
        levels[d].append(node)

    return depth, dict(levels), children, root


def get_hierarchy_path(leaf_cls, parent_map):
    """Return ordered path from leaf to root: [leaf, parent, grandparent, ..., root]"""
    path = [leaf_cls]
    node = leaf_cls
    while node in parent_map:
        node = parent_map[node]
        path.append(node)
    return path  # path[0]=leaf, path[-1]=root