"""Project-wide constants."""

LABELS = ["N", "D", "G", "C", "A", "H", "M", "O"]
LABEL_NAMES = {
    "N": "Normal",
    "D": "Diabetic Retinopathy",
    "G": "Glaucoma",
    "C": "Cataract",
    "A": "AMD",
    "H": "Hypertension",
    "M": "Pathological Myopia",
    "O": "Others",
}
NUM_LABELS = len(LABELS)
IMG_SIZE = 224
PATCH_SIZE = 16
EMBED_DIM = 384
NUM_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2  # 196
GRID_SIZE = IMG_SIZE // PATCH_SIZE            # 14
NUM_REGISTERS = 4
NUM_TOKENS = 1 + NUM_PATCHES + NUM_REGISTERS  # 201 (CLS + patches + registers)
SEED = 42
