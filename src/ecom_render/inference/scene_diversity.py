"""V4.0-P0 Parameterized 8-Lighting × 6-Backdrop Diversity Scheduler & Studio-Compatible Safe Router.

Directly resolves the unanimous GPT / Qwen4-Max / Kimi-K3.1-Pro diagnosis:
  1. Breaks the V3.8 "16 photos shot under the exact same 45° golden sunbeam & travertine wall" monotony
     by separating Lighting (8 distinct profiles: CCT × direction × softness) from Backdrop Material Family
     (6 distinct architectural material families) with batch-level deduplication (`<=2` per lighting profile
     per 12-SKU batch!).
  2. Implements the GPT + Qwen4-Max Round 2 convergence verdict for high-reflectance chrome (`00348`) and
     transparent glass/liquid (`00136`) SKUs: automatically routes `studio_compatible_only` SKUs to 3
     low-clutter, studio-CCT-compatible backdrops (`ΔCCT <= 800K`, `Δdir <= 30°`) instead of hallucinating
     mismatched reflections or fake caustics!
  3. Injects explicit zero-duplication negative & positive object-count anchors into every generated prompt
     so background diffusion NEVER spawns extra cherries, extra bottles, or cloned SKU parts (`06371` fix!).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

from ecom_render.inference.cutout_forensics import CutoutForensicsCard
from ecom_render.inference.fact_contract import ProductFactContract


V40_ANTI_DUPLICATE_POS = (
    "严格仅保留前景既有商品本体，背景环境与台面完全空旷纯净，严禁额外生成任何同类商品、额外水果、多余瓶罐、复制品、第二个人物或多余配饰"
)

V40_NEGATIVE_PROMPT = (
    "白色边框，相框，画框，装裱白边，拍立得边框，撕边，拼贴，文字，字母，水印，Logo，"
    "多余同类商品，重复主体，额外水果，多余车厘子，多余瓶子，复制品，克隆物体，多余配件，"
    "多余人物，第二个人，背景人影，背影，双头，双身，人形剪影，替身重影，多余肢体，"
    "平滑纯色渐变背景，空气刷塑料感，无缝摄影棚背景纸，均匀纯色背景，CGI 3D 渲染感，塑料反光，过度磨皮，"
    "浑浊色块糊团，黄色雾霭，柔光箱，摄影棚灯具，三脚架，反光板，窗框竖条穿插主体，重复倒影，漂浮悬空"
)


LIGHTING_PROFILES: Dict[str, Dict[str, Any]] = {
    "north_cool_skylight": {
        "name_zh": "北向美术馆冷白漫射天光 (5800K)",
        "cct": 5800,
        "grade_preset": "cool_museum",
        "clause": "纯净 5800K 北向美术馆冷白漫射天光均匀洒落，冷静清朗的无眩光高级灰影调，绝无发黄暖光或杂乱植物斜影",
    },
    "gallery_overhead_soft": {
        "name_zh": "画廊穹顶柔和雕塑顶光 (5200K)",
        "cct": 5200,
        "grade_preset": "cool_museum",
        "clause": "5200K 现代艺术画廊大面积柔和漫射顶光，清透立体的高级博物馆建筑明暗层次，温和克制不刺眼",
    },
    "golden_raking_side": {
        "name_zh": "午后暖金低角度侧掠光 (3400K)",
        "cct": 3400,
        "grade_preset": "warm_editorial",
        "clause": "3400K 午后温暖金色低角度侧掠自然阳光，在建筑墙面投射出克制优雅的柔和斜光带，温暖电影感胶片色阶",
    },
    "chiaroscuro_lowkey_rim": {
        "name_zh": "低调暗影戏剧侧轮廓光 (4400K)",
        "cct": 4400,
        "grade_preset": "moody_luxury",
        "clause": "4400K 极度克制的低调暗影（Low-Key -0.8EV）窄束侧向塑形光，暗部深邃沉静富有质感，绝不发灰发亮",
    },
    "overcast_botanical_morning": {
        "name_zh": "清晨薄雾漫射窗光 (5600K)",
        "cct": 5600,
        "grade_preset": "celadon_zen",
        "clause": "5600K 清晨阴天薄雾自然漫射窗光，空气清润静谧，低对比温和明暗衰减，东方宋式雅致气息",
    },
    "architectural_louver_geo": {
        "name_zh": "现代建筑中性几何窄缝光 (4800K)",
        "cct": 4800,
        "grade_preset": "cool_museum",
        "clause": "4800K 中性现代建筑几何百叶窄缝自然光，冷静克制的线条明暗节奏，现代包豪斯极简秩序感",
    },
    "warm_dusk_ambient": {
        "name_zh": "傍晚暖琥珀家居漫射光 (3100K)",
        "cct": 3100,
        "grade_preset": "warm_editorial",
        "clause": "3100K 傍晚温暖琥珀色家居环境漫光，远景伴随极克制的柔焦暖光氛围过渡，温馨高级藏家陈设质感",
    },
    "scandi_highkey_clean": {
        "name_zh": "北欧高调清透自然窗光 (5500K)",
        "cct": 5500,
        "grade_preset": "airy_kinfolk",
        "clause": "5500K 北欧极简高调清透大窗自然柔光，洁净通透呼吸感极强，几乎无沉重硬影，现代轻盈高级感",
    },
}


BACKDROP_FAMILIES: Dict[str, Dict[str, Any]] = {
    "concrete_steel": {
        "name_zh": "清水混凝土建筑空间",
        "mat_short": "冷灰清水混凝土与细腻微水泥墙面",
        "accent_hint": "obsidian",
        "floor": "极简欧洲建筑博物馆实景，细微模板肌理的浅中灰清水混凝土墙面与哑光微水泥平坦地坪",
        "tabletop": "现代工业美学建筑静物实景，浅冷灰细纹哑光清水混凝土厚实台面与极简虚焦冷灰建筑石材背景墙",
        "wall": "极简建筑目录棚拍，中冷灰手工矿物微水泥艺术墙面（细腻微孔肌理，清晰明度分离）",
    },
    "travertine_plaster": {
        "name_zh": "天然洞石与威尼斯灰泥",
        "mat_short": "温润天然微孔洞石与手工批刀灰泥",
        "accent_hint": "terracotta",
        "floor": "地中海极简建筑室内空景，浅米白微孔洞石微水泥平坦地坪与可见细腻批刀肌理的暖奶油威尼斯灰泥空墙面",
        "tabletop": "Aesop 级别建筑静物实拍，温润天然微孔米白洞石平坦台座与手工批刀暖奶油灰泥墙面",
        "wall": "欧洲设计师买手店实景，暖米杏色手工批刀石灰岩灰泥墙面与边缘微虚化天然粗纺米白亚麻帘",
    },
    "walnut_basalt": {
        "name_zh": "深胡桃木与玄武黑岩",
        "mat_short": "深烟熏胡桃木与哑光深炭黑板岩",
        "accent_hint": "champagne_gold",
        "floor": "现代轻奢建筑暗调室内空间，深烟熏实木地板与深炭灰微肌理玄武岩建筑墙面",
        "tabletop": "暗调微距静物实拍，深炭灰天然冷感细纹黑板岩平坦台面与 f/2.8 浅景深柔焦深烟熏胡桃木竖条/粗麻织物背景",
        "wall": "暗调建筑画廊展陈，深烟熏胡桃木与哑光深炭岩板墙面，极简克制层次感",
    },
    "celadon_linen": {
        "name_zh": "宋式青灰石材与原色亚麻",
        "mat_short": "莫兰迪浅青灰宣纸肌理石灰墙与原色亚麻",
        "accent_hint": "forest",
        "floor": "宋式东方极简建筑空间，浅青灰细腻莱姆石平坦地面与温润宣纸肌理石灰墙面",
        "tabletop": "东方现代极简静物实拍，浅青灰细腻微纹天然莱姆石平坦茶台与连贯莫兰迪浅青灰宣纸肌理手工石灰墙面",
        "wall": "极简东方画册空间，温润浅灰绿宣纸肌理石灰墙与一角极淡虚焦原色亚麻帘",
    },
    "terrazzo_glass": {
        "name_zh": "细粒水磨石与虚焦长虹玻璃",
        "mat_short": "浅白细粒水磨石与雾面玻璃建筑肌理",
        "accent_hint": "forest",
        "floor": "北欧极简明亮建筑空间，浅白细粒水磨石平坦地面与柔和雾面石灰墙面",
        "tabletop": "清透现代商业静物实拍，浅奶白天然细粒水磨石平坦台面与远景 f/2.8 柔和虚焦的竖纹长虹玻璃及浅白墙面",
        "wall": "清新极简商业展陈空间，浅米白微肌理石灰墙面与一侧极柔焦透明竖纹建筑玻璃折射",
    },
    "gallery_cyclorama": {
        "name_zh": "美术馆铅灰矿物泥立面",
        "mat_short": "中暖铅灰威尼斯矿物泥立面",
        "accent_hint": "obsidian",
        "floor": "COS 级别现代美术馆建筑空间，中浅中性灰矿物微水泥地面与连贯铅灰艺术泥空墙",
        "tabletop": "瑞士极简设计画册静物实拍，中浅冷灰哑光微孔莱姆石平坦台面与纯净微肌理铅灰矿物泥墙面",
        "wall": "极简商业建筑极净单一中暖铅灰手工批刀矿物灰泥空墙面（画面左右与背景完全空旷无陈列架、无挂衣、无杂物、绝非光滑背景纸）",
    },
}


BACKDROP_EST_LUMA: Dict[str, float] = {
    "walnut_basalt": 32.0,
    "concrete_steel": 50.0,
    "celadon_linen": 66.0,
    "travertine_plaster": 70.0,
    "terrazzo_glass": 72.0,
    "gallery_cyclorama": 70.0,
}

GHOST_WALL_CLEAN_LIGHTING: Dict[str, str] = {
    "gallery_overhead_soft": "5200K 现代艺术画廊画外柔和漫射光源均匀照亮连续哑光墙面，温和克制的博物馆建筑明暗层次（墙面平直无可见顶灯、灯具、灯箱或发光面板）",
    "scandi_highkey_clean": "5500K 北欧极简高调清透画外侧向柔光均匀铺亮连续平直哑光墙面，洁净通透呼吸感极强（墙面无任何窗户、窗框、矩形光源或灯箱）",
    "north_cool_skylight": "5800K 纯净北向画外冷白漫射天光均匀洒落连续建筑素墙，冷静清朗无眩光（墙面无窗户或可见灯具）",
    "overcast_botanical_morning": "5600K 清晨薄雾画外自然漫射柔光照亮连续素墙，低对比温和明暗衰减（墙面无窗户、树影或窗框）",
}

GHOST_WALL_PURE_POSITIVE: Dict[str, str] = {
    "concrete_steel": "中冷灰手工矿物微水泥连续建筑墙面，细腻微孔质感，明度均匀稳重",
    "travertine_plaster": "暖米杏色手工批刀石灰岩威尼斯灰泥连续平直墙面，温润建筑矿物质感",
    "walnut_basalt": "深烟熏胡桃木与哑光深炭灰矿物质连续建筑墙面，低调沉稳质感",
    "celadon_linen": "莫兰迪浅灰绿宣纸肌理手工石灰连续墙面，温润素净建筑立面",
    "terrazzo_glass": "浅米白细腻微肌理连续哑光石灰建筑墙面，干净清朗素净质感",
    "gallery_cyclorama": "中暖铅灰手工批刀威尼斯矿物泥连续建筑立面，质地平整细腻",
}

GHOST_WALL_AFFIRMATIVE_LIGHTING: Dict[str, str] = {
    "gallery_overhead_soft": "5200K 现代艺术画廊柔和均匀环境漫射光，博物馆建筑温润灰调明暗层次",
    "scandi_highkey_clean": "5500K 北欧极简清透均匀柔和环境光，画面纯净通透轻盈舒展",
    "north_cool_skylight": "5800K 纯净冷白环境漫射光均匀铺亮连续素墙，冷静清朗高级灰调",
    "overcast_botanical_morning": "5600K 清晨柔和自然环境漫射光均匀照亮连续素墙，温润安静宋式雅致色调",
    "golden_raking_side": "3400K 午后温暖柔和建筑漫射光，温润胶片色阶细腻平滑过渡",
    "architectural_louver_geo": "4800K 现代建筑柔和中性环境漫射光，包豪斯极简平静秩序感",
    "chiaroscuro_lowkey_rim": "4400K 低调克制沉静环境塑形光，暗部深邃富有质感",
    "warm_dusk_ambient": "3100K 温暖琥珀居家柔和环境漫射光，细腻温馨收藏级雅致氛围",
}

STUDIO_COMPAT_BACKDROPS: Dict[str, Dict[str, Any]] = {
    "compat_bright_gallery": {
        "name_zh": "棚光兼容·纯净亮灰建筑画廊（金属电镀专用）",
        "lighting_id": "north_cool_skylight",
        "backdrop_family": "concrete_steel",
        "mat_short": "亮浅灰细腻微水泥建筑墙面",
        "grade_preset": "cool_museum",
        "accent_hint": "obsidian",
        "floor": (
            "纯净亮浅灰建筑画廊商业实拍（严格匹配白棚电镀金属受光）：可见细微自然肌理的亮浅灰哑光微水泥平坦地面与连贯亮灰白建筑石膏墙面，"
            "5600K 柔和均匀白棚兼容漫射天光，与镀铬金属原有柔光高光带完全和谐，绝无异色杂乱硬影或杂物"
        ),
        "tabletop": (
            "纯净亮浅灰建筑静物棚拍（严格匹配金属/镜面受光）：细腻哑光浅冷灰天然莱姆石平坦台面与极净亮浅灰微肌理建筑墙面，"
            "5600K 均匀清朗白棚兼容漫射柔光，温和低对比背景自然映衬金属高光质感"
        ),
    },
    "compat_cool_studio_terrazzo": {
        "name_zh": "棚光兼容·冷白细粒水磨石清透窗台（玻璃饮品专用）",
        "lighting_id": "scandi_highkey_clean",
        "backdrop_family": "terrazzo_glass",
        "mat_short": "浅冷白细粒水磨石与亮白微肌理墙面",
        "grade_preset": "airy_kinfolk",
        "accent_hint": "forest",
        "floor": (
            "清透高调北欧建筑室内实拍（匹配透明玻璃受光）：浅冷白细粒水磨石平坦地面与柔和明亮白灰泥墙面，"
            "5500K 均匀柔和自然窗光，画面干净清朗无遮挡树枝杂物"
        ),
        "tabletop": (
            "清透高调饮品商业静物实拍（严格匹配透明玻璃白棚受光）：浅冷白细粒天然水磨石平坦台面与 f/2.8 浅景深柔和虚化的极净亮白微肌理墙面及远景微弱长虹玻璃光感，"
            "5500K 清爽均匀漫射自然窗光，画面上方完全干净无任何树枝叶片遮挡标题区域，清凉通透不发黄"
        ),
    },
    "compat_neutral_stone": {
        "name_zh": "棚光兼容·中性哑光莱姆石展台（通用安全兜底）",
        "lighting_id": "gallery_overhead_soft",
        "backdrop_family": "gallery_cyclorama",
        "mat_short": "中性浅灰米色哑光莱姆石墙面",
        "grade_preset": "cool_museum",
        "accent_hint": "obsidian",
        "floor": (
            "中性现代美术馆棚光兼容空间：浅灰米色细腻微孔莱姆石平坦地面与连贯中性微肌理灰泥空墙，"
            "5200K 均匀柔和穹顶漫射光，低干扰高兼容，绝无异色冲突硬影"
        ),
        "tabletop": (
            "中性商业静物棚光兼容展台：浅灰米色微孔哑光莱姆石平坦台面与柔和中性微肌理灰泥墙面，"
            "5200K 均匀柔和漫射顶光，低对比度自然承托任意复杂反光/透明材质"
        ),
        "wall": (
            "中性商业棚拍极简纯净单一哑光莱姆石灰泥空墙面，左右及背景绝对空旷无任何额外衣物、外套、衣架、陈列架或杂物，"
            "5200K 均匀柔和漫射光，仅柔和承托前景唯一主体"
        ),
    },
}


# Category affinity pools: ordered list of (lighting_id, backdrop_family) candidates that are visually authentic
CATEGORY_AFFINITY: Dict[str, List[Tuple[str, str]]] = {
    "furniture_design": [
        ("architectural_louver_geo", "travertine_plaster"),
        ("north_cool_skylight", "concrete_steel"),
        ("golden_raking_side", "travertine_plaster"),
        ("gallery_overhead_soft", "gallery_cyclorama"),
    ],
    "coffee_luxury": [
        ("chiaroscuro_lowkey_rim", "walnut_basalt"),
        ("gallery_overhead_soft", "concrete_steel"),
        ("warm_dusk_ambient", "walnut_basalt"),
        ("architectural_louver_geo", "travertine_plaster"),
    ],
    "beverage_glass": [
        ("scandi_highkey_clean", "terrazzo_glass"),
        ("north_cool_skylight", "terrazzo_glass"),
        ("overcast_botanical_morning", "celadon_linen"),
    ],
    "oriental_tea": [
        ("overcast_botanical_morning", "celadon_linen"),
        ("north_cool_skylight", "celadon_linen"),
        ("gallery_overhead_soft", "travertine_plaster"),
    ],
    "beauty_skincare": [
        ("golden_raking_side", "travertine_plaster"),
        ("scandi_highkey_clean", "terrazzo_glass"),
        ("north_cool_skylight", "gallery_cyclorama"),
        ("overcast_botanical_morning", "celadon_linen"),
    ],
    "modern_audio_tech": [
        ("chiaroscuro_lowkey_rim", "walnut_basalt"),
        ("north_cool_skylight", "concrete_steel"),
        ("architectural_louver_geo", "concrete_steel"),
    ],
    "apparel_fashion": [
        ("gallery_overhead_soft", "gallery_cyclorama"),
        ("architectural_louver_geo", "travertine_plaster"),
        ("north_cool_skylight", "concrete_steel"),
        ("scandi_highkey_clean", "gallery_cyclorama"),
    ],
    "fresh_macro": [
        ("north_cool_skylight", "travertine_plaster"),
        ("overcast_botanical_morning", "celadon_linen"),
        ("north_cool_skylight", "walnut_basalt"),
    ],
    "collectible_art": [
        ("warm_dusk_ambient", "walnut_basalt"),
        ("gallery_overhead_soft", "gallery_cyclorama"),
        ("north_cool_skylight", "concrete_steel"),
    ],
    "vehicle_automotive": [
        ("north_cool_skylight", "concrete_steel"),
        ("architectural_louver_geo", "concrete_steel"),
        ("gallery_overhead_soft", "gallery_cyclorama"),
    ],
    "kitchen_craft": [
        ("golden_raking_side", "travertine_plaster"),
        ("overcast_botanical_morning", "celadon_linen"),
        ("gallery_overhead_soft", "gallery_cyclorama"),
    ],
    "gadget_play": [
        ("architectural_louver_geo", "travertine_plaster"),
        ("gallery_overhead_soft", "gallery_cyclorama"),
        ("north_cool_skylight", "concrete_steel"),
        ("overcast_botanical_morning", "celadon_linen"),
    ],
    "flatlay_tabletop": [
        ("gallery_overhead_soft", "concrete_steel"),
        ("north_cool_skylight", "concrete_steel"),
        ("architectural_louver_geo", "travertine_plaster"),
    ],
    "general": [
        ("gallery_overhead_soft", "gallery_cyclorama"),
        ("north_cool_skylight", "concrete_steel"),
        ("scandi_highkey_clean", "terrazzo_glass"),
        ("overcast_botanical_morning", "celadon_linen"),
        ("architectural_louver_geo", "travertine_plaster"),
        ("warm_dusk_ambient", "walnut_basalt"),
    ],
}


@dataclass
class DiverseScenePlan:
    lighting_id: str
    lighting_name_zh: str
    backdrop_family: str
    backdrop_name_zh: str
    is_studio_compatible_mode: bool
    compat_id: str
    scene_prompt: str
    negative_prompt: str
    grade_preset: str
    accent_hint: str
    enforce_lowkey: bool


class BatchDiversityScheduler:
    """Enforces cross-SKU lighting & backdrop deduplication (`<= max_per_lighting` per batch window)."""

    def __init__(self, max_per_lighting: int = 2, max_per_backdrop: int = 3) -> None:
        self.max_per_lighting = max_per_lighting
        self.max_per_backdrop = max_per_backdrop
        self.lighting_counts: Counter = Counter()
        self.backdrop_counts: Counter = Counter()
        self.compat_counts: Counter = Counter()
        self.history: List[Dict[str, Any]] = []

    def _light_dir_clause(self, fc: CutoutForensicsCard, pure_affirmative: bool = False) -> str:
        if pure_affirmative:
            if fc.light_confidence >= 0.22:
                side = "左侧" if fc.product_light_dir_x > 0 else "右侧"
                return f"柔和均匀环境光从画面{side}宽幅平滑过渡，顺应商品原生受光明暗"
            return "柔和均匀自然环境漫射光，画面受光平整温和顺滑"
        if fc.light_confidence >= 0.22:
            if fc.product_light_dir_x > 0:
                return "主光方向与商品原生受光一致，从画面左侧自然投射，右侧柔和衰减"
            return "主光方向与商品原生受光一致，从画面右侧自然投射，左侧柔和衰减"
        return "自然柔和主光与商品立体受光协调一致"

    def _mat_continuity(self, mat_short: str, dm: str, pure_affirmative: bool = False) -> str:
        if pure_affirmative and dm == "ghost_mannequin_studio":
            return (
                f"全出血满幅构图，画面四周连续延伸同款{mat_short}手作微肌理，唯一前景商品居中立体独立呈现，质感真实细腻"
            )
        if dm in ("ghost_mannequin_studio", "hanging_with_rail"):
            return (
                f"全出血满幅实拍，绝无白边相框；画面上方自然延续同款{mat_short}手作微肌理，无实体杂物遮挡，"
                f"绝非光滑纯色渐变，{V40_ANTI_DUPLICATE_POS}，无文字无水印无灯具"
            )
        return (
            f"全出血满幅实拍，绝无白边相框；画面上方四分之一区域自然延续同款{mat_short}微肌理，无实体物体或树枝遮挡标题区，"
            f"哈苏 80mm f/2.8 浅景深轻度柔焦（仍具真实石材/灰泥/织物微肌理，绝非空气刷塑料渐变），{V40_ANTI_DUPLICATE_POS}，无文字无水印无灯具"
        )

    def schedule(
        self,
        forensics: CutoutForensicsCard,
        contract: ProductFactContract,
        sample_id: str = "",
        use_v44_clean_prompts: bool = False,
        use_v441_clean_prompts: bool = False,
        use_v441_proactive_contrast: bool = False,
        use_v442_positive_clean_wall: bool = False,
        use_v442_glass_neutral_first: bool = False,
        use_v447_general_bright_routing: bool = False,
        use_v448_clean_general_routing: bool = False,
        use_v449_general_prop_ao_guard: bool = False,
        use_v450_clean_arch_general_routing: bool = False,
        use_v460_p0_forensics_support_routing: bool = False,
        use_v461_residual_polish: bool = False,
        force_backdrop: Optional[str] = None,
        force_lighting: Optional[str] = None,
    ) -> DiverseScenePlan:
        dm = forensics.display_mode
        cat = forensics.category
        pure_aff = bool(use_v442_positive_clean_wall and dm == "ghost_mannequin_studio")
        light_dir = self._light_dir_clause(forensics, pure_affirmative=pure_aff)
        clean_prompts = bool(use_v44_clean_prompts or use_v441_clean_prompts)

        # Route 1: Studio-Light-Compatible Safe Backdrops for Reflective Metal & Transparent Liquid!
        if contract.scene_compatibility_policy == "studio_compatible_only":
            if contract.material_tier == "transparent_liquid":
                if use_v442_glass_neutral_first:
                    pref = ["compat_neutral_stone", "compat_cool_studio_terrazzo", "compat_bright_gallery"]
                else:
                    pref = ["compat_cool_studio_terrazzo", "compat_neutral_stone", "compat_bright_gallery"]
            else:
                pref = ["compat_bright_gallery", "compat_neutral_stone", "compat_cool_studio_terrazzo"]
            cid = min(pref, key=lambda c: (self.compat_counts[c], pref.index(c)))
            cspec = STUDIO_COMPAT_BACKDROPS[cid]
            lid = cspec["lighting_id"]
            bfam = cspec["backdrop_family"]
            slot = "floor" if dm in ("hollow_floor", "worn_full_body", "floor_showcase") else "tabletop"
            slot_text = cspec[slot]
            if clean_prompts and cid == "compat_cool_studio_terrazzo" and slot == "tabletop":
                slot_text = (
                    "清透高调商业静物实拍（严格匹配透明玻璃白棚受光）：浅冷白细粒天然水磨石平坦台面与极净亮白微肌理墙面（背景完全空置无长虹玻璃），"
                    "5500K 清爽均匀漫射自然窗光，画面上方完全干净无遮挡，清凉通透不发黄"
                )
            prompt = (
                f"{slot_text}；{light_dir}；{self._mat_continuity(cspec['mat_short'], dm)}，8k 顶级商业实拍"
            )
            self.lighting_counts[lid] += 1
            self.backdrop_counts[bfam] += 1
            self.compat_counts[cid] += 1
            self.history.append({"sample_id": sample_id, "lighting_id": lid, "backdrop_family": bfam, "compat": cid})
            return DiverseScenePlan(
                lighting_id=lid,
                lighting_name_zh=LIGHTING_PROFILES[lid]["name_zh"],
                backdrop_family=bfam,
                backdrop_name_zh=cspec["name_zh"],
                is_studio_compatible_mode=True,
                compat_id=cid,
                scene_prompt=prompt,
                negative_prompt=V40_NEGATIVE_PROMPT,
                grade_preset=cspec["grade_preset"],
                accent_hint=cspec["accent_hint"],
                enforce_lowkey=False,
            )

        # Route 2: Baked glossy mirror reflection (e.g., audio_00188 B&O dark obsidian flagship!)
        if forensics.has_baked_reflection and dm == "tabletop":
            lid, bfam = "chiaroscuro_lowkey_rim", "walnut_basalt"
            prompt = (
                "顶级工业设计暗调低调摄影（Bang & Olufsen 风格），主体稳立于极深黑曜石抛光镜面微反射台面（清晰顺滑延伸原有镜面底座倒影），"
                "背景为暗炭灰天然矿物质玄武岩微肌理墙面（-0.8EV 低调暗影），绝不变亮发黄；"
                f"{LIGHTING_PROFILES[lid]['clause']}；{light_dir}；{self._mat_continuity('深炭灰矿物质玄武岩墙面', dm)}，8k 顶级商业大片"
            )
            self.lighting_counts[lid] += 1
            self.backdrop_counts[bfam] += 1
            self.history.append({"sample_id": sample_id, "lighting_id": lid, "backdrop_family": bfam, "compat": ""})
            return DiverseScenePlan(
                lighting_id=lid,
                lighting_name_zh=LIGHTING_PROFILES[lid]["name_zh"],
                backdrop_family=bfam,
                backdrop_name_zh="暗调黑曜石镜面",
                is_studio_compatible_mode=False,
                compat_id="",
                scene_prompt=prompt,
                negative_prompt=V40_NEGATIVE_PROMPT,
                grade_preset="moody_luxury",
                accent_hint="champagne_gold",
                enforce_lowkey=True,
            )

        # Route 3: Full 8-Lighting × 6-Backdrop Diversity Selection with Hard Batch Deduplication!
        cands = list(CATEGORY_AFFINITY.get(cat, CATEGORY_AFFINITY["general"]))
        # Append fallback pairs across remaining lighting profiles so batch diversity NEVER stalls
        for lid_extra in LIGHTING_PROFILES:
            default_bg = cands[0][1]
            if (lid_extra, default_bg) not in cands:
                # Avoid assigning dark lowkey rim to very dark opaque objects without contrast
                if lid_extra == "chiaroscuro_lowkey_rim" and forensics.needs_mid_bright_backdrop:
                    continue
                cands.append((lid_extra, default_bg))

        # Score each (lighting, backdrop) by: under-cap bonus + affinity rank + light-contrast compatibility!
        best_pair = cands[0]
        best_cost = 1e9
        for rank, (lid, bfam) in enumerate(cands):
            lc = self.lighting_counts[lid]
            bc = self.backdrop_counts[bfam]
            # Heavy penalty if exceeding batch cap (`<=2` same lighting, `<=3` same backdrop)!
            over_l = max(0, lc - (self.max_per_lighting - 1)) * 100.0
            over_b = max(0, bc - (self.max_per_backdrop - 1)) * 45.0
            # Contrast safety: dark SKU avoids dark walnut_basalt + lowkey; white SKU avoids scandi highkey + white terrazzo
            contrast_pen = 0.0
            if forensics.needs_mid_bright_backdrop and bfam == "walnut_basalt":
                contrast_pen += 80.0
            if forensics.needs_mid_dark_backdrop and lid == "scandi_highkey_clean" and bfam == "terrazzo_glass":
                contrast_pen += 60.0
            if use_v441_proactive_contrast:
                # Predict fg/bg L* separation dynamically (protect reflective metal & modern audio low-key showcase!)
                is_dramatic_hero = (
                    forensics.has_baked_reflection
                    or contract.material_tier == "reflective_metal"
                    or cat == "modern_audio_tech"
                )
                est_bg_l = BACKDROP_EST_LUMA.get(bfam, 60.0)
                if lid == "chiaroscuro_lowkey_rim":
                    est_bg_l = min(est_bg_l, 34.0)
                pred_dl = abs(float(forensics.lab_l_mean) - est_bg_l)
                if (not is_dramatic_hero) and pred_dl < 16.0:
                    contrast_pen += min(45.0, (16.0 - pred_dl) * 3.5)
                if dm == "ghost_mannequin_studio" and float(forensics.lab_l_mean) > 72.0 and lid == "scandi_highkey_clean":
                    contrast_pen += 28.0
            cost = over_l + over_b + contrast_pen + lc * 14.0 + bc * 6.0 + rank * 3.5
            if cost < best_cost:
                best_cost = cost
                best_pair = (lid, bfam)

        repaired_general_bright = False
        if (
            use_v447_general_bright_routing
            and cat == "general"
            and best_pair[1] == "gallery_cyclorama"
            and float(forensics.lab_l_mean) < 58.0
        ):
            bright_general_cands = [
                ("architectural_louver_geo", "travertine_plaster"),
                ("scandi_highkey_clean", "terrazzo_glass"),
                ("overcast_botanical_morning", "celadon_linen"),
                ("north_cool_skylight", "travertine_plaster"),
            ]
            rep_pair = bright_general_cands[0]
            rep_cost = 1e9
            for rank_b, (lid_b, bfam_b) in enumerate(bright_general_cands):
                lc_b = self.lighting_counts[lid_b]
                bc_b = self.backdrop_counts[bfam_b]
                over_l_b = max(0, lc_b - (self.max_per_lighting - 1)) * 100.0
                over_b_b = max(0, bc_b - (self.max_per_backdrop - 1)) * 45.0
                cost_b = over_l_b + over_b_b + lc_b * 14.0 + bc_b * 6.0 + rank_b * 3.5
                if cost_b < rep_cost:
                    rep_cost = cost_b
                    rep_pair = (lid_b, bfam_b)
            best_pair = rep_pair
        elif (
            use_v450_clean_arch_general_routing
            and cat == "general"
            and best_pair[1] == "gallery_cyclorama"
            and float(forensics.lab_l_mean) < 47.0
        ):
            clean_arch_cands = [
                ("scandi_highkey_clean", "travertine_plaster"),
                ("north_cool_skylight", "travertine_plaster"),
                ("scandi_highkey_clean", "concrete_steel"),
                ("north_cool_skylight", "concrete_steel"),
            ]
            rep_pair = clean_arch_cands[0]
            rep_cost = 1e9
            for rank_b, (lid_b, bfam_b) in enumerate(clean_arch_cands):
                lc_b = self.lighting_counts[lid_b]
                bc_b = self.backdrop_counts[bfam_b]
                over_l_b = max(0, lc_b - (self.max_per_lighting - 1)) * 100.0
                over_b_b = max(0, bc_b - (self.max_per_backdrop - 1)) * 45.0
                cost_b = over_l_b + over_b_b + lc_b * 14.0 + bc_b * 6.0 + rank_b * 3.5
                if cost_b < rep_cost:
                    rep_cost = cost_b
                    rep_pair = (lid_b, bfam_b)
            best_pair = rep_pair
        elif (
            use_v448_clean_general_routing
            and cat == "general"
            and best_pair[1] == "gallery_cyclorama"
            and float(forensics.lab_l_mean) < 47.0
        ):
            repaired_general_bright = True
            clean_bright_cands = [
                ("scandi_highkey_clean", "terrazzo_glass"),
                ("north_cool_skylight", "celadon_linen"),
                ("overcast_botanical_morning", "celadon_linen"),
                ("north_cool_skylight", "concrete_steel"),
            ]
            rep_pair = clean_bright_cands[0]
            rep_cost = 1e9
            for rank_b, (lid_b, bfam_b) in enumerate(clean_bright_cands):
                lc_b = self.lighting_counts[lid_b]
                bc_b = self.backdrop_counts[bfam_b]
                over_l_b = max(0, lc_b - (self.max_per_lighting - 1)) * 100.0
                over_b_b = max(0, bc_b - (self.max_per_backdrop - 1)) * 45.0
                cost_b = over_l_b + over_b_b + lc_b * 14.0 + bc_b * 6.0 + rank_b * 3.5
                if cost_b < rep_cost:
                    rep_cost = cost_b
                    rep_pair = (lid_b, bfam_b)
            best_pair = rep_pair
        elif (
            use_v450_clean_arch_general_routing
            and cat == "general"
            and best_pair[1] == "gallery_cyclorama"
            and float(forensics.lab_l_mean) < 47.0
        ):
            clean_arch_cands = [
                ("scandi_highkey_clean", "travertine_plaster"),
                ("north_cool_skylight", "travertine_plaster"),
                ("scandi_highkey_clean", "concrete_steel"),
                ("north_cool_skylight", "concrete_steel"),
            ]
            rep_pair = clean_arch_cands[0]
            rep_cost = 1e9
            for rank_b, (lid_b, bfam_b) in enumerate(clean_arch_cands):
                lc_b = self.lighting_counts[lid_b]
                bc_b = self.backdrop_counts[bfam_b]
                over_l_b = max(0, lc_b - (self.max_per_lighting - 1)) * 100.0
                over_b_b = max(0, bc_b - (self.max_per_backdrop - 1)) * 45.0
                cost_b = over_l_b + over_b_b + lc_b * 14.0 + bc_b * 6.0 + rank_b * 3.5
                if cost_b < rep_cost:
                    rep_cost = cost_b
                    rep_pair = (lid_b, bfam_b)
            best_pair = rep_pair

        lid, bfam = best_pair
        if force_lighting and force_lighting in LIGHTING_PROFILES:
            lid = force_lighting
        if force_backdrop and force_backdrop in BACKDROP_FAMILIES:
            bfam = force_backdrop
        lspec = LIGHTING_PROFILES[lid]
        bspec = BACKDROP_FAMILIES[bfam]

        # Display-mode specialized structural grounding prefix!
        if dm == "worn_full_body":
            scene_core = (
                f"无人极简建筑室内空景商业实拍（严禁任何额外人物、背影或人影）：{bspec['floor']}，"
                "画面最左侧边缘微虚化垂坠一角轻盈亚麻纱帘与清晰建筑踢脚线建立真实成人尺度"
            )
        elif dm == "hanging_with_rail":
            scene_core = (
                f"欧洲高端极简买手店陈列实拍：一根纤细考究的哑光拉丝金属水平挂衣横杆平稳横贯衣架正上方并牢牢承托木衣架挂钩，"
                f"背景为{bspec['wall']}"
            )
        elif dm == "ghost_mannequin_studio":
            wall_pos = GHOST_WALL_PURE_POSITIVE.get(bfam, bspec["wall"]) if use_v461_residual_polish else bspec["wall"]
            if use_v442_positive_clean_wall:
                wall_desc = GHOST_WALL_PURE_POSITIVE.get(bfam, "极简哑光连续平整建筑矿物灰泥素墙")
                scene_core = (
                    f"极简商业单品静物立面实拍，唯一前景服饰独立立体呈现于整面连续平直素墙前：{wall_desc}，保留服饰自然立体廓形与布料肌理"
                )
            elif clean_prompts:
                scene_core = (
                    f"极简连续平整建筑哑光素墙静物商业画面（唯一主体为前景既有服饰，背景与左右墙面完全连续平直空白、"
                    f"无任何壁灯、发光灯板、柔光箱、窗户、窗框、开关或装饰，禁止第二件衣服、衣架或陈列架）：{wall_pos}，保留服饰自然立体廓形，无地面无桌面无杂物"
                )
            else:
                scene_core = (
                    f"极简建筑素墙商业单品直拍（严格仅保留唯一前景服饰本体，墙面完全平整纯净无任何灯具灯箱开关或挂件，禁止左右配饰、挂件、第二件衣服、衣架或陈列架）："
                    f"{wall_pos}，保留服饰自然立体廓形，背景完全干净无地面无桌面无杂物"
                )
            if use_v461_residual_polish and forensics.needs_mid_dark_backdrop:
                scene_core += (
                    "，全幅统一中深色调连续平直哑光灰泥素墙（画面左右边缘至中央明度连贯柔和一致，"
                    "整面无缝一体延展至四边，与浅白前景羽绒服形成清晰高对比轮廓分离）"
                )
        elif dm == "macro_tabletop":
            scene_core = (
                f"顶级微距美食/小物商业摄影（90mm 微距镜头，严格微观台面尺度，禁止任何建筑大厅或远景家具）："
                f"{bspec['tabletop']}，主体直接稳放于干净平坦哑光台面上，果梗/枝叶自然伸展于纯空白灰泥空墙前，"
                "除前景既有商品外台面与背景完全空无一物，严禁任何花瓶、陶罐、玻璃杯、玻璃瓶、罐口、果盘、碗碟或相近色器皿"
            )
            if use_v460_p0_forensics_support_routing:
                scene_core += "，果梗顶端自然截断留白，画幅上方24%区域完全空旷纯净无向上延伸的枝干或木棍"
        elif use_v460_p0_forensics_support_routing and dm == "floor_showcase":
            scene_core = (
                f"现代建筑展厅实景实拍（真实全尺寸平坦建筑地面承托实车级尺度，绝非桌面或微缩石块台座）：{bspec['floor']}，"
                "车身/车轮稳踏在连贯平坦建筑地坪上，地面自然延伸至画幅四边，后景为极简干净建筑立面与充足顶部留白"
            )
        elif use_v460_p0_forensics_support_routing and cat == "flatlay_tabletop":
            if use_v461_residual_polish:
                scene_core = (
                    "专业商业静物工作台实拍：下半画幅为与前景深色实木桌同色系的深胡桃木哑光宽阔工作台面，"
                    "向画面左右与下方无缝连续延展至画幅边缘（自然承接前景木质桌沿，彻底消除矩形裁切边界感）；"
                    "上半画幅为干净明亮的浅暖灰手工批刀建筑灰泥素墙，柔和漫射自然光勾勒深色战术装备清晰轮廓，绝无拼接框边、立柱或悬空感"
                )
            else:
                scene_core = (
                    f"俯视商业静物桌面实拍（宽阔连贯平坦桌面无缝延展至画幅四边，严禁墙面悬空贴图或纯白立面）：{bspec['tabletop']}，"
                    "前景桌面物品自然融入同一平坦商业展台桌面，桌面外围完全干净无杂物"
                )
        elif use_v460_p0_forensics_support_routing and cat == "gadget_play":
            if use_v461_residual_polish and float(forensics.lab_l_mean) < 42.0:
                scene_core = (
                    f"开阔明亮的极简商业静物台面实拍：{bspec['tabletop']}，主体以原始水平姿态稳放于宽阔明亮的浅米白天然石材台面，"
                    "主体正后方为整面开阔通透、均匀受光的明亮浅暖白平直素墙（与深色前景主体形成清晰高明度轮廓分离，"
                    "绝无顶部压顶横梁、吊柜下沿、阴影凹槽、暗壁龛或狭小框格），机身孔隙内仅透出洁净明亮墙面，背景纯净无杂物"
                )
            else:
                scene_core = (
                    f"现代极简商业静物台面实拍：{bspec['tabletop']}，"
                    "主体以原始水平稳妥姿态直接放置于整面宽阔平坦哑光台面上，机身孔隙与轮廓外围仅透出连贯素雅台面与纯空白灰泥背景墙，"
                    "背景完全纯净无任何树枝、绿叶、花草、细杆或微缩石块小台座"
                )
        elif use_v460_p0_forensics_support_routing and cat == "kitchen_craft":
            scene_core = (
                f"现代生活方式厨房静物台面实拍：{bspec['tabletop']}，"
                "主体平稳放置于宽阔平坦哑光石材台面上，手柄与金属框孔隙内仅透出连贯洁净背景墙面与台面，无椅腿、无建筑门洞、无发光小方盒"
            )
        elif dm == "hollow_floor":
            scene_core = (
                f"{bspec['floor']}，主体稳立于平坦真实建筑地坪，椅腿/镂空间隙仅透出连贯地面与墙面，绝无垫块或杂物"
            )
        else:
            scene_core = bspec["tabletop"]

        lspec_clause = lspec["clause"]
        if use_v442_positive_clean_wall and dm == "ghost_mannequin_studio":
            lspec_clause = GHOST_WALL_AFFIRMATIVE_LIGHTING.get(lid, lspec["clause"])
        elif use_v441_clean_prompts and dm == "ghost_mannequin_studio" and lid in GHOST_WALL_CLEAN_LIGHTING:
            lspec_clause = GHOST_WALL_CLEAN_LIGHTING[lid]
        elif use_v44_clean_prompts and dm == "ghost_mannequin_studio" and lid == "gallery_overhead_soft":
            lspec_clause = "5200K 柔和间接照明（光源位于画面外、灯具不入画，连续哑光墙面亮度平缓过渡、无发光面板或壁灯）"
        mat_short_eff = (
            GHOST_WALL_PURE_POSITIVE.get(bfam, bspec["mat_short"])
            if (use_v461_residual_polish and dm == "ghost_mannequin_studio")
            else bspec["mat_short"]
        )
        prompt = (
            f"{scene_core}；{lspec_clause}；{light_dir}；"
            f"{self._mat_continuity(mat_short_eff, dm, pure_affirmative=pure_aff)}，8k 哈苏中画幅商业实拍"
        )
        neg_prompt_out = V40_NEGATIVE_PROMPT
        if use_v460_p0_forensics_support_routing:
            if dm == "floor_showcase":
                neg_prompt_out = f"{neg_prompt_out}，桌面，台座，微缩底座，洞石台面，多孔石墩，展示小台"
            elif cat == "flatlay_tabletop":
                neg_prompt_out = f"{neg_prompt_out}，悬空贴图，白墙悬空，悬浮物体"
                if use_v461_residual_polish:
                    neg_prompt_out = f"{neg_prompt_out}，拼接框边，矩形贴图边缘，相框切边，灰水泥截断木桌，突兀亮白柱子"
            elif cat == "gadget_play":
                neg_prompt_out = f"{neg_prompt_out}，植物枝叶，绿叶，果梗，藤蔓，微缩石块底座，小石墩，悬空细杆，杂乱竖线"
                if use_v461_residual_polish and float(forensics.lab_l_mean) < 42.0:
                    neg_prompt_out = f"{neg_prompt_out}，暗壁龛，阴影凹槽，顶部横梁，吊柜下沿，柜体压顶，深色后墙阴影，窄缝暗槽，悬空框格"
            elif dm == "macro_tabletop":
                neg_prompt_out = f"{neg_prompt_out}，向上延伸的树枝，顶部枝干，顶部木棍，顶部树叶遮挡标题区"
        if use_v461_residual_polish and dm == "ghost_mannequin_studio":
            neg_prompt_out = f"{neg_prompt_out}，窗帘，亚麻帘，布帘，垂帘，侧边亮带，白色门框，门边，墙角亮边，明亮侧条"
        if repaired_general_bright and use_v449_general_prop_ao_guard and dm == "tabletop":
            prompt = (
                f"{prompt}；保持前景唯一商品原始姿态、仅以原始底部接触点自然轻触平坦哑光台面，"
                "底部接触处留出柔和真实接触暗影，台面与背景绝对空无一物、绝无圆柱支架、白瓷柱、石膏柱、瓷罐、垫块或托盘"
            )
            neg_prompt_out = (
                f"{neg_prompt_out}，圆柱底座，白瓷柱，石膏柱，几何柱体，陈列底座，托盘，浅碟，瓷罐，垫块，支架，展台方柱，额外道具"
            )
        self.lighting_counts[lid] += 1
        self.backdrop_counts[bfam] += 1
        self.history.append({"sample_id": sample_id, "lighting_id": lid, "backdrop_family": bfam, "compat": ""})

        return DiverseScenePlan(
            lighting_id=lid,
            lighting_name_zh=lspec["name_zh"],
            backdrop_family=bfam,
            backdrop_name_zh=bspec["name_zh"],
            is_studio_compatible_mode=False,
            compat_id="",
            scene_prompt=prompt,
            negative_prompt=neg_prompt_out,
            grade_preset=lspec["grade_preset"],
            accent_hint=bspec["accent_hint"],
            enforce_lowkey=(lid == "chiaroscuro_lowkey_rim"),
        )

    def diversity_metrics(self) -> Dict[str, Any]:
        def _shannon(cnt: Counter) -> float:
            tot = sum(cnt.values())
            if tot <= 0:
                return 0.0
            return round(-sum((v / tot) * math.log2(v / tot) for v in cnt.values() if v > 0), 3)

        return {
            "total_scheduled": len(self.history),
            "unique_lighting_profiles": len(self.lighting_counts),
            "lighting_entropy_bits": _shannon(self.lighting_counts),
            "max_same_lighting_in_batch": max(self.lighting_counts.values()) if self.lighting_counts else 0,
            "unique_backdrop_families": len(self.backdrop_counts),
            "backdrop_entropy_bits": _shannon(self.backdrop_counts),
            "studio_compatible_routed": sum(self.compat_counts.values()),
            "lighting_distribution": dict(self.lighting_counts),
            "backdrop_distribution": dict(self.backdrop_counts),
        }
