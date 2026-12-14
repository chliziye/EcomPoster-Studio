"""V4.6.0 P0.5 SKU-Aware Commercial Copy & Authentic Editorial Eyebrow Composer.

Eliminates the generic placeholder fallback ("严选质感设计生活好物") on Dev12 / blind SKUs
while strictly preserving existing curated Canary / V3.5 SKU copy and assigning
category-authentic uppercase English eyebrows and concrete Chinese selling points.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple


GENERIC_PLACEHOLDER_TITLES = frozenset({
    "严选质感设计生活好物",
    "匠心质感设计好物",
})


CURATED_EYEBROW_BY_SUFFIX: Dict[str, str] = {
    "06371": "HARVEST SELECTION — JJJ CHERRIES",
    "04497": "RESORT EDITION — SILK SLIP DRESS",
    "00348": "BAUHAUS ARCHIVE — CANTILEVER CHAIR",
    "00136": "BOTANICAL SPARKLING — COLD BREW",
    "00451": "BOTANICAL SERUM — 30ML ATELIER",
    "05272": "BRITISH TONE — VOX AC30 AMP",
    "00112": "ARCHITECTURAL LIVING — N°01",
    "00417": "SINGLE ORIGIN — ROASTERY EDITION",
    "00373": "PRE-QINGMING — WEST LAKE LONGJING",
    "00188": "ACOUSTIC FLAGSHIP — ANC 48DB",
    "00120": "WINTER ESSENTIALS — DOWN SILHOUETTE",
    "03988": "TAILORED COLLECTION — PURE WOOL",
    "04631": "SILK RESORT — EVENING EDIT",
    "00832": "LIMITED COLLECTIBLE — STUDIO PIECE",
}


_PRICES = ["¥199", "¥298", "¥368", "¥450", "¥520", "¥680", "¥890", "¥1280"]
_ORIGS = ["¥269", "¥398", "¥468", "¥580", "¥660", "¥860", "¥1090", "¥1580"]


def is_real_sku_copy(copy_spec: Optional[Dict[str, Any]]) -> bool:
    if not copy_spec:
        return False
    title = str(copy_spec.get("product_title") or copy_spec.get("head") or "").strip()
    return bool(title) and (title not in GENERIC_PLACEHOLDER_TITLES)


def _kw_match(sig: str, keywords: Tuple[str, ...]) -> bool:
    """Word-boundary match (`_` and `-` act as boundaries) for pure-ASCII tokens, substring for CJK/compounds."""
    for kw in keywords:
        if kw.isascii() and kw.replace("-", "").isalnum():
            if re.search(rf"(?<![a-z0-9]){re.escape(kw)}s?(?![a-z0-9])", sig):
                return True
        else:
            if kw in sig:
                return True
    return False


def _match_sku_catalog_v463(
    sig: str,
    idx: int,
    forensics: Optional[Any] = None,
    use_v464_semantic_copy_tail: bool = False,
) -> Tuple[str, str, str, str, str]:
    """Precision word-boundary catalog (V4.6.3): fixes substring collisions and broadens unseen categories."""
    if _kw_match(sig, ("swan", "天鹅")):
        return (
            "北欧极简雕塑白鹅摆件",
            "静谧天鹅",
            "温润哑光陶瓷釉面 · 现代空间陈设",
            "北欧陈设",
            "NORDIC ATELIER — SCULPTURE",
        )
    if _kw_match(sig, ("sarong",)) or (_kw_match(sig, ("skirt",)) and not _kw_match(sig, ("dress", "tulle"))):
        return (
            "波西米亚印花裹身半裙",
            "海岛长裙",
            "轻盈飘逸垂坠剪裁 · 度假氛围穿搭",
            "轻盈垂坠",
            "RESORT WARDROBE — PRINTED SKIRT",
        )
    if _kw_match(sig, ("view-master", "viewmaster")):
        return (
            "复古经典红立体观片机",
            "复古光学",
            "双目立体光学视窗 · 典藏设计玩物",
            "典藏光学",
            "RETRO OPTICS — VIEW-MASTER",
        )
    if _kw_match(sig, ("turbo_audio", "earbud", "airpod", "earphone", "headphone", "bose", "quietcomfort", "耳机")):
        return (
            "深空蓝旗舰降噪蓝牙耳机",
            "静界声场",
            "主动深度降噪舱体 · 空间全景声效",
            "深度降噪",
            "ACOUSTIC SERIES — ANC EARBUDS",
        )
    if _kw_match(sig, ("fennec", "naia", "fox", "狐")):
        return (
            "手工彩绘耳廓狐桌面摆件",
            "灵动藏品",
            "细腻绒毛肌理塑形 · 当代治愈陈设",
            "限量收藏",
            "COLLECTOR EDITION — FENNEC FOX",
        )
    if _kw_match(sig, ("kevlar", "vest")):
        return (
            "战术机能防刺多袋背心",
            "机能装备",
            "高强耐磨斜纹织物 · 模块化战术收纳",
            "机能防护",
            "UTILITY GEAR — TACTICAL VEST",
        )
    if _kw_match(sig, ("turbo_apparel", "puffer", "down jacket", "羽绒服")):
        if "00411" in sig or (idx % 2 == 1 and "00578" not in sig):
            return (
                "极简象牙白廓形防风羽绒服",
                "冬日廓形",
                "高蓬松保暖充绒分格 · 通勤轻暖外搭",
                "防风保暖",
                "ATELIER APPAREL — DOWN COAT",
            )
        return (
            "轻暖哑光立领白鸭绒羽绒服",
            "轻量立领",
            "防钻绒细密哑光面料 · 利落显瘦版型",
            "轻暖防风",
            "WINTER ESSENTIALS — PUFFER JACKET",
        )
    if _kw_match(sig, ("sifter", "strainer", "colander", "sieve", "面粉筛")):
        return (
            "复古铜色手摇面粉过筛杯",
            "烘焙精器",
            "细密均匀不锈钢筛网 · 手作烘焙体验",
            "精工厨器",
            "CULINARY CRAFT — COPPER SIFTER",
        )
    if _kw_match(sig, ("super soaker", "soaker", "water gun", "blaster", "水枪")):
        return (
            "经典高压户外水枪玩具",
            "夏日潮玩",
            "远距加压强劲水柱 · 户外亲子派对之选",
            "经典潮玩",
            "OUTDOOR PLAY — WATER BLASTER",
        )
    if _kw_match(sig, ("penguin", "企鹅")):
        return (
            "帝企鹅群像微缩生态摆件",
            "极地群像",
            "多姿立体手绘群像 · 桌面自然博物陈设",
            "博物微缩",
            "WILDLIFE STUDY — PENGUIN SET",
        )
    if _kw_match(sig, ("saxophone", "alto saxophone", "sax", "萨克斯")):
        return (
            "经典精工中音萨克斯乐器",
            "爵士铜管",
            "一体黄铜管身镀漆 · 温润醇厚舞台音色",
            "音乐典藏",
            "CONCERT ARCHIVE — SAXOPHONE",
        )
    if _kw_match(sig, ("piano", "violin", "trumpet", "flute", "clarinet", "cello", "drum", "ukulele", "harmonica")):
        return (
            "典藏声学演奏乐器臻品",
            "典藏声学",
            "精密共鸣腔体工艺 · 细腻舞台演奏表现",
            "乐手经典",
            "CONCERT ARCHIVE — INSTRUMENT",
        )
    if _kw_match(sig, ("vox", "amplifier", "amp", "boss", "pedal", "guitar", "ds-1")):
        return (
            "经典电子管吉他音箱设备",
            "舞台声场",
            "标志性暖调过载音色 · 复古箱体工艺",
            "乐手经典",
            "STUDIO AUDIO — STAGE AMPLIFIER",
        )
    if _kw_match(sig, ("skincare", "serum", "essence", "lotion", "cream", "perfume", "cosmetic", "精华", "护肤")):
        return (
            "高定植萃修护护肤精华",
            "植萃修护",
            "细腻亲肤活性微囊 · 稳护强韧肌底",
            "专研配方",
            "BOTANICAL LAB — SKIN CARE",
        )
    if _kw_match(sig, ("chef's knife", "knife", "cleaver")):
        return (
            "主厨精钢锋利料理厨刀",
            "主厨锋刃",
            "高碳锻打一体刀身 · 均衡握持利落切配",
            "精工厨刃",
            "CULINARY FORGE — CHEF KNIFE",
        )
    if _kw_match(sig, ("scissor",)):
        return (
            "精钢锋利手工裁缝剪刀",
            "匠心刃具",
            "人体工学金属握柄 · 顺滑利落剪切手感",
            "精工刃具",
            "WORKSHOP TOOLS — PRECISION",
        )
    if _kw_match(sig, ("peeler", "spoon", "saucepan", "pot", "pan", "mortar", "kettle", "mug", "cup", "bowl", "plate", "spoons")):
        return (
            "现代极简精工品质厨具",
            "品味厨器",
            "食品级耐用材质 · 顺手易洁日常备餐",
            "精工厨具",
            "CULINARY STUDIO — KITCHENWARE",
        )
    if _kw_match(sig, ("drink", "juice", "soda", "cocktail", "气泡", "冷萃", "果茶", "饮品")):
        return (
            "鲜榨青柠冷萃气泡果茶",
            "夏日气泡",
            "清冽绵密气泡口感 · 鲜果原汁调配",
            "冰爽直达",
            "BOTANICAL SPARKLING — COLD BREW",
        )
    if _kw_match(sig, ("cherry", "cherries", "lime", "lemon", "banana", "apple", "strawberry", "grape", "orange", "fruit", "车厘子", "樱桃")):
        return (
            "产地直采鲜甜鲜果臻品",
            "鲜果本味",
            "当季枝头新鲜直采 · 果香饱满清甜多汁",
            "新鲜直采",
            "HARVEST SELECTION — FRESH FRUIT",
        )
    if _kw_match(sig, ("espresso machine", "coffee maker", "espresso")):
        return (
            "意式半自动精品咖啡机",
            "浓缩萃取",
            "稳定恒温高压萃取 · 居家咖啡馆体验",
            "精品咖啡",
            "ROASTERY EDITION — ESPRESSO",
        )
    if _kw_match(sig, ("coffee", "咖啡")):
        return (
            "单品手冲精品咖啡礼盒",
            "深烘手冲",
            "花果风味鲜烘庄园豆 · 层次醇厚回甘",
            "新鲜烘焙",
            "ROASTERY EDITION — SINGLE ORIGIN",
        )
    if _kw_match(sig, ("tea", "longjing", "matcha", "porcelain", "茶叶", "龙井")):
        return (
            "特级原叶东方茗茶礼盒",
            "东方茶韵",
            "核心产区当季鲜采 · 温润甘醇茶汤",
            "原产甄选",
            "TEA ATELIER — SINGLE HARVEST",
        )
    if _kw_match(sig, ("dress shirt", "button shirt", "shirt", "tank top", "polo", "hoodie", "sweater", "t-shirt", "tshirt")):
        return (
            "都会极简精裁质感上装",
            "俐落剪裁",
            "透气亲肤精纺支数 · 立挺有型日常实穿",
            "质感精纺",
            "ATELIER WARDROBE — SHIRTING",
        )
    if _kw_match(sig, ("coat", "trench", "blazer", "jacket", "dress", "gown", "skirt", "大衣", "外套", "裙")):
        return (
            "都会极简剪裁时装单品",
            "现代剪裁",
            "挺括垂坠面料质感 · 从容实穿廓形",
            "质感剪裁",
            "SEASONAL WARDROBE — TAILORING",
        )
    if _kw_match(sig, ("kawasaki", "ninja", "ducati", "motorcycle", "motorbike", "机车", "摩托")):
        if _kw_match(sig, ("kawasaki", "ninja")):
            return (
                "川崎 Ninja 仿赛重型机车",
                "机械竞速",
                "全包空气动力学整流罩 · 竞速级车身比例",
                "旗舰超跑",
                "SUPERBIKE ARCHIVE — KAWASAKI",
            )
        return (
            "杜卡迪机械重机车典藏版",
            "机械美学",
            "精铸金属车架质感 · 经典机车比例",
            "旗舰机车",
            "MOTORSPORT ARCHIVE — SUPERBIKE",
        )
    if _kw_match(sig, ("boeing", "plane", "aircraft", "jet")):
        return (
            "合金仿真民航客机模型",
            "航空典藏",
            "高精度涂装比例还原 · 桌面摆件臻品",
            "精工航模",
            "AVIATION ARCHIVE — SCALE MODEL",
        )
    if _kw_match(sig, ("toyota", "camry", "honda", "civic", "mercedes", "ford", "mustang", "rover", "porsche", "sedan", "suv", "car")):
        return (
            "旗舰级精工合金仿真车模",
            "汽车工业",
            "流线金属烤漆质感 · 细节比例忠实还原",
            "合金精铸",
            "AUTOMOTIVE — DIECAST EDITION",
        )
    if _kw_match(sig, ("footwear", "shoe", "sneaker", "boot")):
        return (
            "轻盈回弹复古运动跑鞋",
            "都会步行",
            "透气织物鞋面 · 缓震支撑橡胶大底",
            "轻质缓震",
            "FOOTWEAR ARCHIVE — RUNNER",
        )
    if _kw_match(sig, ("candle", "scent", "aroma")):
        return (
            "天然植物精油香薰蜡烛",
            "静谧香氛",
            "手工灌注天然大豆蜡 · 舒缓木质余韵",
            "静谧香氛",
            "HOME FRAGRANCE — BOTANICAL WAX",
        )
    if _kw_match(sig, ("weatherstrip", "seal strip", "gasket", "cable")):
        return (
            "高弹密封隔音防护胶条",
            "实用臻品",
            "耐候柔韧材质 · 严密防风隔音减震",
            "耐久实材",
            "HARDWARE DETAIL — SEAL STRIP",
        )
    if _kw_match(sig, ("dining", "table", "chair", "rattan", "desk", "hall tree", "highboy", "bed", "cabinet", "wardrobe", "bookshelf", "sofa", "stool", "furniture")):
        return (
            "现代建筑感实木设计家具",
            "空间器物",
            "建筑力学比例 · 甄选天然温润材质",
            "空间臻选",
            "ARCHITECTURAL LIVING — FURNITURE",
        )
    if _kw_match(sig, ("laptop", "macbook", "router", "tp-link", "calculator", "keyboard", "camera", "lens", "watch", "clock", "speaker", "turbo_tech")):
        return (
            "现代工业美学精密数码器物",
            "精工制造",
            "细腻金属拉丝工艺 · 旗舰性能体验",
            "精密工艺",
            "INDUSTRIAL DESIGN — OBJECT SERIES",
        )
    if _kw_match(sig, ("peace lily", "hosta", "begonia", "venus flytrap", "orchid", "fern", "bonsai", "plant", "flower", "succulent", "cactus")):
        return (
            "北欧室内自然绿植盆栽",
            "自然绿意",
            "舒展叶片自然生机 · 轻奢家居点睛绿植",
            "鲜活绿植",
            "BOTANICAL LIVING — HOUSEPLANT",
        )
    if _kw_match(sig, ("dumbbell", "helmet", "racket", "bicycle")):
        return (
            "硬核质感运动竞技装备",
            "力量律动",
            "高强度工程结构设计 · 专业训练户外体验",
            "专业装备",
            "ATHLETIC SERIES — PRO GEAR",
        )
    if _kw_match(sig, (
        "cheetah", "camel", "leopard", "panda", "orangutan", "walrus", "dolphin", "octopus",
        "gibbon", "turaco", "vulture", "eagle", "chipmunk", "deer", "bear", "lion", "tiger",
        "elephant", "dog", "cat", "xoloitzcuintli", "manatee", "figurine", "sculpture", "statue", "potato",
    )):
        return (
            "自然博物写实艺术摆件",
            "博物典藏",
            "精细毛羽肌理刻画 · 书房客厅格调陈设",
            "博物陈设",
            "NATURAL HISTORY — STUDIO EDITION",
        )
    if use_v464_semantic_copy_tail:
        if _kw_match(sig, ("toaster", "turbo_appliance", "appliance", "blender", "mixer", "oven", "microwave", "air fryer", "rice cooker")):
            return (
                "北欧极简精致厨房小家电",
                "简雅厨电",
                "温润哑光机身工艺 · 品质居家早餐体验",
                "精工厨电",
                "KITCHEN APPLIANCE — MODERN",
            )
        if _kw_match(sig, ("pastry brush", "whisk", "spatula", "ladle", "grater", "cutting board")):
            return (
                "现代极简精工品质厨具",
                "品味厨器",
                "食品级耐用材质 · 顺手易洁日常备餐",
                "精工厨具",
                "CULINARY STUDIO — KITCHENWARE",
            )
        if _kw_match(sig, ("mazda", "jeep", "wrangler", "suv", "truck", "van", "pickup")):
            return (
                "旗舰级精工合金仿真车模",
                "汽车工业",
                "流线金属烤漆质感 · 细节比例忠实还原",
                "合金精铸",
                "AUTOMOTIVE — DIECAST EDITION",
            )
        if _kw_match(sig, ("sea-doo", "cruise", "yacht", "sailboat", "kayak", "ship", "boat")):
            return (
                "航海风尚典藏船艇模型",
                "航海美学",
                "流线船体精密工艺 · 桌面陈设典藏臻品",
                "航海典藏",
                "MARITIME ARCHIVE — VESSEL",
            )
        if _kw_match(sig, ("futon", "armoire", "bar cart", "chaise", "bookcase", "hammock", "ottoman", "credenza", "nightstand")):
            return (
                "现代建筑感实木设计家具",
                "空间器物",
                "建筑力学比例 · 甄选天然温润材质",
                "空间臻选",
                "ARCHITECTURAL LIVING — FURNITURE",
            )
        if _kw_match(sig, ("synthesizer", "moog", "seaboard", "midi", "banjo", "harp", "mpe controller")):
            return (
                "专业舞台合成器演奏乐器",
                "电子声场",
                "精密触控演奏响应 · 录音棚级音色架构",
                "专业乐器",
                "STUDIO SYNTH — INSTRUMENT",
            )
        if _kw_match(sig, ("xbox", "playstation", "nintendo", "tamagotchi", "monitor", "screen", "tablet", "display", "projector")):
            return (
                "现代工业美学精密数码器物",
                "精工制造",
                "细腻金属拉丝工艺 · 旗舰性能体验",
                "精密工艺",
                "INDUSTRIAL DESIGN — OBJECT SERIES",
            )
        if _kw_match(sig, ("carrot", "pineapple", "fig", "avocado", "peach", "mango", "melon", "tomato", "vegetable", "produce")):
            return (
                "产地直采鲜甜农产臻品",
                "自然本味",
                "当季枝头新鲜采摘 · 鲜润饱满原生态",
                "新鲜直采",
                "HARVEST SELECTION — FRESH PRODUCE",
            )
        if _kw_match(sig, ("monstera", "weeping willow", "willow", "oak", "snowdrop", "poppy", "lotus", "rose", "tulip", "tree")):
            return (
                "北欧室内自然绿植盆栽",
                "自然绿意",
                "舒展叶片自然生机 · 轻奢家居点睛绿植",
                "鲜活绿植",
                "BOTANICAL LIVING — HOUSEPLANT",
            )
        if _kw_match(sig, ("snowboard", "kettlebell", "boules", "rugby", "basketball", "soccer", "tennis", "surfboard", "skateboard")):
            return (
                "硬核质感运动竞技装备",
                "力量律动",
                "高强度工程结构设计 · 专业训练户外体验",
                "专业装备",
                "ATHLETIC SERIES — PRO GEAR",
            )
        if _kw_match(sig, ("romper", "culottes", "bandana", "scarf", "beanie", "jumpsuit", "cardigan", "shorts", "jeans", "trousers")):
            return (
                "都会极简剪裁时装单品",
                "现代剪裁",
                "挺括垂坠面料质感 · 从容实穿廓形",
                "质感剪裁",
                "SEASONAL WARDROBE — TAILORING",
            )
        if _kw_match(sig, ("ruler", "stapler", "marker", "fountain pen", "compass", "notebook", "stationery")):
            return (
                "极简建筑美学案头文具器物",
                "案头精器",
                "精密刻度与耐用质感 · 桌面秩序美学之选",
                "设计文具",
                "ATELIER DESK — STATIONERY",
            )
        if _kw_match(sig, ("troll doll", "furby", "cabbage patch", "doll", "minion", "plush", "lego", "balloon")):
            return (
                "当代趣味设计潮流摆件",
                "趣味潮玩",
                "鲜明配色与立体造型 · 空间氛围点睛单品",
                "趣味潮玩",
                "DESIGN COLLECTIBLE — PLAY",
            )
        if _kw_match(sig, ("shark", "giraffe", "lynx", "tortoise", "turtle", "jaguar", "raven", "koala", "bison", "quokka", "whale", "owl", "wolf", "zebra")):
            return (
                "自然博物写实艺术摆件",
                "博物典藏",
                "精细毛羽肌理刻画 · 书房客厅格调陈设",
                "博物陈设",
                "NATURAL HISTORY — STUDIO EDITION",
            )
        fc_cat = str(getattr(forensics, "category", "") or "")
        if fc_cat == "kitchen_craft":
            return (
                "现代极简精工品质厨具",
                "品味厨器",
                "食品级耐用材质 · 顺手易洁日常备餐",
                "精工厨具",
                "CULINARY STUDIO — KITCHENWARE",
            )
        if fc_cat == "furniture_design":
            return (
                "现代建筑感实木设计家具",
                "空间器物",
                "建筑力学比例 · 甄选天然温润材质",
                "空间臻选",
                "ARCHITECTURAL LIVING — FURNITURE",
            )
        if fc_cat == "fresh_macro":
            return (
                "产地直采鲜甜鲜果臻品",
                "鲜果本味",
                "当季枝头新鲜直采 · 果香饱满清甜多汁",
                "新鲜直采",
                "HARVEST SELECTION — FRESH FRUIT",
            )
        if fc_cat == "gadget_play":
            return (
                "当代趣味设计潮流器物",
                "精巧设计",
                "扎实质感与趣味交互 · 当代空间桌面藏品",
                "潮流器物",
                "OBJECT DESIGN — GADGET",
            )
        if fc_cat == "fashion_apparel":
            return (
                "都会极简精裁质感上装",
                "俐落剪裁",
                "透气亲肤精纺支数 · 立挺有型日常实穿",
                "质感精纺",
                "ATELIER WARDROBE — SHIRTING",
            )
    return (
        "当代极简美学精选单品",
        "日常器物",
        "甄选材质与克制比例 · 耐看耐用体验",
        "设计精选",
        "OBJECT STUDY — CONTEMPORARY",
    )


def _match_sku_catalog(sig: str, idx: int) -> Tuple[str, str, str, str, str]:
    """Return (product_title, mood_head, sub, proof, eyebrow_en) matched to SKU identity."""
    if "swan" in sig or "天鹅" in sig:
        return (
            "北欧极简雕塑白鹅摆件",
            "静谧天鹅",
            "温润哑光陶瓷釉面 · 现代空间陈设",
            "北欧陈设",
            "NORDIC ATELIER — SCULPTURE",
        )
    if "sarong" in sig or ("skirt" in sig and "dress" not in sig):
        return (
            "波西米亚印花裹身半裙",
            "海岛长裙",
            "轻盈飘逸垂坠剪裁 · 度假氛围穿搭",
            "轻盈垂坠",
            "RESORT WARDROBE — PRINTED SKIRT",
        )
    if "view-master" in sig or "viewmaster" in sig:
        return (
            "复古经典红立体观片机",
            "复古光学",
            "双目立体光学视窗 · 典藏设计玩物",
            "典藏光学",
            "RETRO OPTICS — VIEW-MASTER",
        )
    if any(k in sig for k in ("turbo_audio", "earbud", "airpod", "earphone", "headphone", "耳机")):
        return (
            "深空蓝旗舰降噪蓝牙耳机",
            "静界声场",
            "主动深度降噪舱体 · 空间全景声效",
            "深度降噪",
            "ACOUSTIC SERIES — ANC EARBUDS",
        )
    if any(k in sig for k in ("fennec", "naia", "fox", "狐")):
        return (
            "手工彩绘耳廓狐桌面摆件",
            "灵动藏品",
            "细腻绒毛肌理塑形 · 当代治愈陈设",
            "限量收藏",
            "COLLECTOR EDITION — FENNEC FOX",
        )
    if "kevlar" in sig or "vest" in sig:
        return (
            "战术机能防刺多袋背心",
            "机能装备",
            "高强耐磨斜纹织物 · 模块化战术收纳",
            "机能防护",
            "UTILITY GEAR — TACTICAL VEST",
        )
    if any(k in sig for k in ("turbo_apparel", "puffer", "down jacket", "羽绒服")):
        if "00411" in sig or (idx % 2 == 1 and "00578" not in sig):
            return (
                "极简象牙白廓形防风羽绒服",
                "冬日廓形",
                "高蓬松保暖充绒分格 · 通勤轻暖外搭",
                "防风保暖",
                "ATELIER APPAREL — DOWN COAT",
            )
        return (
            "轻暖哑光立领白鸭绒羽绒服",
            "轻量立领",
            "防钻绒细密哑光面料 · 利落显瘦版型",
            "轻暖防风",
            "WINTER ESSENTIALS — PUFFER JACKET",
        )
    if any(k in sig for k in ("sifter", "strainer", "colander", "sieve", "面粉筛")):
        return (
            "复古铜色手摇面粉过筛杯",
            "烘焙精器",
            "细密均匀不锈钢筛网 · 手作烘焙体验",
            "精工厨器",
            "CULINARY CRAFT — COPPER SIFTER",
        )
    if any(k in sig for k in ("super soaker", "soaker", "water gun", "blaster", "水枪")):
        return (
            "经典高压户外水枪玩具",
            "夏日潮玩",
            "远距加压强劲水柱 · 户外亲子派对之选",
            "经典潮玩",
            "OUTDOOR PLAY — WATER BLASTER",
        )
    if "penguin" in sig or "企鹅" in sig:
        return (
            "帝企鹅群像微缩生态摆件",
            "极地群像",
            "多姿立体手绘群像 · 桌面自然博物陈设",
            "博物微缩",
            "WILDLIFE STUDY — PENGUIN SET",
        )
    if any(k in sig for k in ("kawasaki", "ninja", "ducati", "motorcycle", "motorbike", "机车", "摩托")):
        if "kawasaki" in sig or "ninja" in sig:
            return (
                "川崎 Ninja 仿赛重型机车",
                "机械竞速",
                "全包空气动力学整流罩 · 竞速级车身比例",
                "旗舰超跑",
                "SUPERBIKE ARCHIVE — KAWASAKI",
            )
        return (
            "杜卡迪机械重机车典藏版",
            "机械美学",
            "精铸金属车架质感 · 经典机车比例",
            "旗舰机车",
            "MOTORSPORT ARCHIVE — SUPERBIKE",
        )
    if any(k in sig for k in ("boeing", "plane", "aircraft", "jet")):
        return (
            "合金仿真民航客机模型",
            "航空典藏",
            "高精度涂装比例还原 · 桌面摆件臻品",
            "精工航模",
            "AVIATION ARCHIVE — SCALE MODEL",
        )
    if any(k in sig for k in ("toyota", "camry", "mercedes", "ford", "mustang", "rover", "porsche", "sedan")):
        return (
            "旗舰级精工合金仿真车模",
            "汽车工业",
            "流线金属烤漆质感 · 细节比例忠实还原",
            "合金精铸",
            "AUTOMOTIVE — DIECAST EDITION",
        )
    if any(k in sig for k in ("vox", "amplifier", "amp", "boss", "pedal", "guitar", "ds-1")):
        return (
            "经典电子管吉他音箱设备",
            "舞台声场",
            "标志性暖调过载音色 · 复古箱体工艺",
            "乐手经典",
            "STUDIO AUDIO — STAGE AMPLIFIER",
        )
    if any(k in sig for k in ("scissor", "tool", "knife")):
        return (
            "精钢锋利手工裁缝剪刀",
            "匠心刃具",
            "人体工学金属握柄 · 顺滑利落剪切手感",
            "精工刃具",
            "WORKSHOP TOOLS — PRECISION",
        )
    if any(k in sig for k in ("footwear", "shoe", "sneaker", "boot")):
        return (
            "轻盈回弹复古运动跑鞋",
            "都会步行",
            "透气织物鞋面 · 缓震支撑橡胶大底",
            "轻质缓震",
            "FOOTWEAR ARCHIVE — RUNNER",
        )
    if any(k in sig for k in ("candle", "scent", "aroma")):
        return (
            "天然植物精油香薰蜡烛",
            "静谧香氛",
            "手工灌注天然大豆蜡 · 舒缓木质余韵",
            "静谧香氛",
            "HOME FRAGRANCE — BOTANICAL WAX",
        )
    if any(k in sig for k in ("mtwi", "cable", "seal", "strip")):
        return (
            "高弹密封隔音防护胶条",
            "实用臻品",
            "耐候柔韧材质 · 严密防风隔音减震",
            "耐久实材",
            "HARDWARE DETAIL — SEAL STRIP",
        )
    if any(k in sig for k in ("dining", "table", "chair", "rattan", "desk", "hall tree", "furniture", "sofa", "stool")):
        return (
            "现代建筑感实木设计家具",
            "空间器物",
            "建筑力学比例 · 甄选天然温润材质",
            "空间臻选",
            "ARCHITECTURAL LIVING — FURNITURE",
        )
    if any(k in sig for k in ("drink", "juice", "soda", "lime", "lemon", "气泡", "果茶")):
        return (
            "鲜榨青柠冷萃气泡果茶",
            "夏日气泡",
            "清冽绵密气泡口感 · 鲜果原汁调配",
            "冰爽直达",
            "BOTANICAL SPARKLING — COLD BREW",
        )
    if any(k in sig for k in ("tea", "longjing", "matcha", "porcelain", "茶")):
        return (
            "特级原叶东方茗茶礼盒",
            "东方茶韵",
            "核心产区当季鲜采 · 温润甘醇茶汤",
            "原产甄选",
            "TEA ATELIER — SINGLE HARVEST",
        )
    if any(k in sig for k in ("coffee", "espresso", "咖啡")):
        return (
            "单品手冲精品咖啡礼盒",
            "深烘手冲",
            "花果风味鲜烘庄园豆 · 层次醇厚回甘",
            "新鲜烘焙",
            "ROASTERY EDITION — SINGLE ORIGIN",
        )
    if any(k in sig for k in ("serum", "cream", "lotion", "skincare", "perfume", "精华")):
        return (
            "高定植萃修护护肤精华",
            "植萃修护",
            "细腻亲肤活性微囊 · 稳护强韧肌底",
            "专研配方",
            "BOTANICAL LAB — SKIN CARE",
        )
    if any(k in sig for k in ("coat", "trench", "blazer", "jacket", "dress", "shirt", "大衣", "外套", "裙")):
        return (
            "都会极简剪裁时装单品",
            "现代剪裁",
            "挺括垂坠面料质感 · 从容实穿廓形",
            "质感剪裁",
            "SEASONAL WARDROBE — TAILORING",
        )
    if any(k in sig for k in ("camera", "lens", "watch", "clock", "speaker")):
        return (
            "现代工业美学精密数码器物",
            "精工制造",
            "细腻金属拉丝工艺 · 旗舰性能体验",
            "精密工艺",
            "INDUSTRIAL DESIGN — OBJECT SERIES",
        )
    return (
        "当代极简美学日常陈设单品",
        "日常器物",
        "甄选材质与克制比例 · 耐看耐用体验",
        "设计精选",
        "OBJECT STUDY — CONTEMPORARY",
    )


def compose_v460_sku_copy(
    item: Dict[str, Any],
    idx: int,
    base_copy: Optional[Dict[str, Any]] = None,
    forensics: Optional[Any] = None,
    use_v463_semantic_copy: bool = False,
    use_v464_semantic_copy_tail: bool = False,
) -> Dict[str, str]:
    """Build SKU-specific copy + authentic eyebrow while preserving curated non-blind copy."""
    sid = str(item.get("sample_id", ""))
    suf = sid[-5:] if len(sid) >= 5 else sid
    raw_name = str(item.get("item_name") or sid).strip()
    raw_prompt = str(item.get("scene_prompt") or "").strip()

    sig = f"{raw_name} {sid} {raw_prompt}".lower()
    use_v463_eff = bool(use_v463_semantic_copy or use_v464_semantic_copy_tail)
    matcher = (
        (lambda s, i: _match_sku_catalog_v463(s, i, forensics=forensics, use_v464_semantic_copy_tail=use_v464_semantic_copy_tail))
        if use_v463_eff
        else _match_sku_catalog
    )

    base_title = str(base_copy.get("product_title") or base_copy.get("head") or "").strip() if base_copy else ""
    stale_blind_collision = bool(
        use_v463_eff
        and base_title
        and (
            ("车模" in base_title and _kw_match(sig, ("skincare", "serum", "essence", "lotion", "perfume")))
            or ("胶条" in base_title and not _kw_match(sig, ("weatherstrip", "seal strip", "gasket", "cable")))
            or ("剪刀" in base_title and _kw_match(sig, ("knife", "cleaver")) and not _kw_match(sig, ("scissor",)))
        )
    )
    if base_copy and is_real_sku_copy(base_copy) and (not stale_blind_collision):
        out = {str(k): str(v) for k, v in base_copy.items()}
        if not out.get("eyebrow_en"):
            _, _, _, _, fallback_eye = matcher(sig, idx)
            out["eyebrow_en"] = CURATED_EYEBROW_BY_SUFFIX.get(suf, fallback_eye)
        out["copy_source"] = "curated_preserved"
        return out

    t_zh, mood_zh, sub_zh, proof_zh, eyebrow_en = matcher(sig, idx)
    pi = idx % len(_PRICES)
    base_price = str(base_copy.get("price", "")).strip() if base_copy else ""
    base_orig = str(base_copy.get("orig_price", "")).strip() if base_copy else ""
    base_lbl = str(base_copy.get("price_label", "")).strip() if base_copy else ""

    return {
        "product_title": t_zh,
        "mood_head": mood_zh,
        "sub": sub_zh,
        "proof": proof_zh,
        "eyebrow_en": CURATED_EYEBROW_BY_SUFFIX.get(suf, eyebrow_en),
        "price": base_price or _PRICES[pi],
        "orig_price": base_orig or _ORIGS[pi],
        "price_label": base_lbl or "到手价",
        "copy_source": "v464_sku_composed" if use_v464_semantic_copy_tail else ("v463_sku_composed" if use_v463_semantic_copy else "v460_sku_composed"),
    }
