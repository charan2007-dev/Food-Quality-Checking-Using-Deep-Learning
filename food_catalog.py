"""
Central Food & Quality Catalog for the Universal Food Quality Inspection System.
Defines supported food items across Fruits, Vegetables, Poultry, Meat, Seafood,
Eggs, Dairy, Grains, and Bakery, plus food-specific visual inspection criteria.
"""

MANDATORY_SAFETY_DISCLAIMER = (
    "AI predictions are based on visible image characteristics and are not proof "
    "of food safety. Images cannot reliably detect invisible bacteria, pathogens, "
    "toxins, chemical contamination, or all forms of spoilage. Do not consume "
    "questionable food based solely on this prediction."
)

# Categories for which Model 2 (Fresh vs Rotten) has been trained & validated
QUALITY_TRAINED_CATEGORIES = {"Fruits", "Vegetables"}

FOOD_TO_CATEGORY = {
    # Fruits
    "Apple": "Fruits",
    "Banana": "Fruits",
    "Grapes": "Fruits",
    "Guava": "Fruits",
    "Lemon": "Fruits",
    "Mango": "Fruits",
    "Orange": "Fruits",
    "Papaya": "Fruits",
    "Pineapple": "Fruits",
    "Pomegranate": "Fruits",
    "Strawberry": "Fruits",
    "Watermelon": "Fruits",
    # Vegetables
    "Beetroot": "Vegetables",
    "Brinjal": "Vegetables",
    "Capsicum": "Vegetables",
    "Carrot": "Vegetables",
    "Cauliflower": "Vegetables",
    "Cucumber": "Vegetables",
    "Ginger": "Vegetables",
    "Onion": "Vegetables",
    "Potato": "Vegetables",
    "Tomato": "Vegetables",
    # Poultry
    "Raw_Chicken": "Poultry",
    "Chicken_Breast": "Poultry",
    "Chicken_Drumstick": "Poultry",
    "Chicken_Wings": "Poultry",
    "Whole_Chicken": "Poultry",
    "Cooked_Chicken": "Poultry",
    # Meat
    "Raw_Mutton": "Meat",
    "Raw_Beef": "Meat",
    "Pork": "Meat",
    "Minced_Meat": "Meat",
    "Meat_Chunks": "Meat",
    "Cooked_Meat": "Meat",
    # Seafood
    "Raw_Fish": "Seafood",
    "Salmon": "Seafood",
    "Tuna": "Seafood",
    "Sardines": "Seafood",
    "Prawns": "Seafood",
    "Shrimp": "Seafood",
    "Crab": "Seafood",
    "Lobster": "Seafood",
    "Squid": "Seafood",
    "Octopus": "Seafood",
    # Eggs
    "Raw_Egg": "Eggs",
    "Boiled_Egg": "Eggs",
    "Fried_Egg": "Eggs",
    # Dairy, Grains, Bakery
    "Cheese": "Dairy",
    "Milk": "Dairy",
    "Corn": "Grains",
    "Rice": "Grains",
    "Wheat": "Grains",
    "Bread": "Bakery",
}

FOOD_QUALITY_CRITERIA = {
    "Banana": [
        "Black or dark brown spotting density on peel",
        "Yellow-to-brown/black peel discoloration",
        "Peel shriveling, stem darkening, or soft bruising",
    ],
    "Apple": [
        "Visible bruising or sunken soft brown patches",
        "Skin wrinkling, punctures, or surface decay",
        "Mold growth around stem or calyx",
    ],
    "Tomato": [
        "White/grey mold patches or wet rot spots",
        "Skin wrinkling, splitting, or watery deterioration",
        "Uneven dark discoloration",
    ],
    "Potato": [
        "Visible dark rot, soft wet spots, or mold",
        "Greenish or dark skin discoloration",
        "Shriveling, dehydration, or visible sprouting",
    ],
    "Onion": [
        "Black/grey mold on outer papery skin or neck",
        "Soft, watery, or sunken spots",
        "Visible decay or sprouting at the tip",
    ],
}

DEFAULT_CATEGORY_CRITERIA = {
    "Fruits": [
        "Surface mold, dark rot patches, or bruising",
        "Skin wrinkling, punctures, or abnormal discoloration",
    ],
    "Vegetables": [
        "Soft spots, mold, wilting, or shriveling",
        "Dark decay patches or surface damage",
    ],
    "Poultry": [
        "Unusual greyish/greenish discoloration (note: color alone does not prove safety)",
        "Visible surface deterioration, slimy sheen, or abnormal texture",
        "Visible mold or spoilage signs; always verify odor and storage temperature",
    ],
    "Meat": [
        "Visible grey/greenish discoloration or dark dried patches",
        "Surface deterioration, sliminess, or visible mold",
        "Abnormal appearance; note that pathogens are invisible to cameras",
    ],
    "Seafood": [
        "Visible dullness, discoloration, or surface deterioration",
        "Texture abnormalities, mushiness, or cloudy eyes/gills (whole fish)",
        "Visible spoilage signs; always check for ammonia/sour odor",
    ],
    "Eggs": [
        "Visible shell cracks, fractures, or structural damage",
        "Visible surface contamination, dirt, or mold spots",
        "Unusual yolk/albumen discoloration if cracked open",
    ],
    "Dairy": [
        "Visible mold growth or surface discoloration",
        "Abnormal curdling, separation, or dried cracking",
    ],
    "Grains": [
        "Discoloration, mold/fungal spots, or moisture clumping",
        "Broken kernels or foreign debris",
    ],
    "Bakery": [
        "Visible green/white/black mold colonies",
        "Stale drying, cracking, or abnormal discoloration",
    ],
}

QUALITY_BADGE_COLORS = {
    "Excellent": "green",
    "Good": "blue",
    "Average": "orange",
    "Poor": "orange",
    "Rotten": "red",
    "Fresh": "green",
    "Unknown": "grey",
}

EXPANSION_DATASET_SOURCES = {
    "Food-101 (Recognition Only)": "https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/",
    "Fruits-360 (Recognition Only)": "https://github.com/Horea94/Fruit-Images-Dataset",
    "Kaggle Food Spoilage & Quality": "https://www.kaggle.com/datasets",
    "TensorFlow Datasets": "https://www.tensorflow.org/datasets",
    "Hugging Face Datasets": "https://huggingface.co/datasets",
}


def format_display_name(raw_name: str) -> str:
    return raw_name.replace("_", " ") if raw_name else "Unknown"


def get_food_category(food_name: str) -> str:
    return FOOD_TO_CATEGORY.get(food_name, "Unknown")


def get_food_quality_criteria(food_name: str, category: str = None) -> list:
    if food_name in FOOD_QUALITY_CRITERIA:
        return FOOD_QUALITY_CRITERIA[food_name]
    cat = category or get_food_category(food_name)
    return DEFAULT_CATEGORY_CRITERIA.get(cat, DEFAULT_CATEGORY_CRITERIA["Vegetables"])


def classify_quality_tier(quality_score: float) -> tuple[str, str, str]:
    if quality_score >= 85.0:
        return "Excellent", "Very Fresh", "green"
    if quality_score >= 70.0:
        return "Good", "Fresh", "blue"
    if quality_score >= 45.0:
        return "Average", "Moderate (Slight Deterioration)", "orange"
    if quality_score >= 25.0:
        return "Poor", "Low", "orange"
    return "Rotten", "Spoiled", "red"


def format_quality_label(food_name: str, quality_condition: str, category: str = None) -> str:
    if not food_name or food_name in ("Unknown", "Unsupported", "Non-Food", "Unknown / Unsupported"):
        return quality_condition
    return f"{quality_condition} {format_display_name(food_name)}"


def get_quality_recommendations(food_name: str, quality_condition: str, is_uncertain: bool = False, category: str = None) -> list:
    if is_uncertain or quality_condition == "Unknown":
        return [
            "Capture a clearer, well-lit, close-up photo centered on a single food item.",
            "Ensure the item belongs to a currently supported food category.",
            "Do not rely on an uncertain AI result for consumption decisions.",
        ]

    if quality_condition == "Quality Assessment Unavailable":
        cat = category or get_food_category(food_name)
        return [
            f"Model 1 identified this item as {format_display_name(food_name)} ({cat}), but no dedicated spoilage model is trained for {cat} yet.",
            "Inspect manually for odor, sliminess, discoloration, shell cracks, and proper cold-chain storage.",
            "Never rely on color alone to judge meat, poultry, seafood, or egg safety.",
        ]

    item = format_display_name(food_name).lower()
    if quality_condition == "Excellent":
        return [
            f"Visual surface characteristics of this {item} appear very fresh.",
            "Wash thoroughly before consumption and store at appropriate temperature.",
            "Always verify smell and firmness—visual screening cannot detect invisible bacteria or toxins.",
        ]
    if quality_condition == "Good":
        return [
            f"This {item} appears fresh and visually suitable for normal use.",
            "Consume within normal shelf life and store properly to maintain freshness.",
            "Check for any hidden internal bruising or odor before consumption.",
        ]
    if quality_condition == "Average":
        return [
            f"Slight visual quality deterioration detected on this {item}.",
            "Use soon (e.g., for cooking) and inspect closely for soft spots or off-odors.",
            "Trim minor surface blemishes only if the interior is clearly sound.",
        ]
    if quality_condition == "Poor":
        return [
            f"Visible signs of deterioration detected on this {item}.",
            "Inspect carefully for mold, mushiness, or sour odor; discard if spoilage is present.",
            "Keep separated from fresh produce to prevent cross-contamination.",
        ]
    if quality_condition == "Rotten":
        return [
            f"Severe visible spoilage detected on this {item}.",
            "Do not consume; discard safely and clean any surfaces it contacted.",
            "Keep away from other stored food items.",
        ]
    return ["Inspect the food item physically (odor, texture, internal appearance) before use."]
