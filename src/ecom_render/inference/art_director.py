"""Route 2 V3.8 Material-Rich Anti-Gradient Commercial Art Director.

Directly resolves the V3.5 over-sanitization diagnosed by the Qoder 5-model roundtable:
  - BANS global smoothing attractors (`平滑`, `渐变`, `低纹理`, `纯净空白`, `无缝背景纸`) from all positive prompts
    so 6B DiT never collapses rich stone/travertine/terrazzo/linen textures into sterile airbrushed gradients!
  - Enforces POSITIVE Material Continuity (`上部延续同款天然材质微肌理，无实体杂物、f/2.8 浅景深微虚化`) +
    mandatory Gobo natural light choreography (venetian blind stripes / olive branch shadows / reeded glass refraction)
    + three depth layers (foreground surface / midground hero / defocused architectural depth)!
  - Dedicated rescued recipes for every flagship category:
      * `00112` chair      -> `travertine_arch_gobo` (3-layer Moroccan travertine arch + blind sunbeams!)
      * `drink_00136`      -> `terrazzo_fluted_sunlight` (speckled white terrazzo + fluted glass refraction!)
      * `skincare_00451`   -> `aesop_limewash_atelier` (troweled limewash plaster + chamfered travertine plinth + olive shadow!)
      * `coffee_00417`     -> `walnut_limestone_coffee` (smoked walnut & warm limestone + crisp rim + roasted beans — ZERO flat orange!)
      * `06371` cherries   -> `macro_cold_slate_linen` (90mm cold dark slate + raw linen + dewdrops — ZERO muddy yellow blur!)
      * `audio_00188`      -> `obsidian_lowkey_mirror` (true low-key -0.8EV polished black obsidian + dark mineral wall — ZERO bright beige!)
  - Preserves 100% of V3.5 physical display-mode routing & zero-white-frame guarantees!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from PIL import Image

from ecom_render.inference.cutout_forensics import CutoutForensicsCard, run_cutout_forensics


V38_NEGATIVE_PROMPT = (
    "白色边框，相框，画框，装裱白边，拍立得边框，撕边，拼贴，文字，字母，水印，Logo，"
    "多余人物，第二个人，背景人影，背影，双头，双身，人形剪影，替身重影，多余肢体，"
    "平滑纯色渐变背景，空气刷塑料感，无缝摄影棚背景纸，均匀纯色背景，CGI 3D 渲染感，塑料反光，过度磨皮，"
    "浑浊色块糊团，黄色雾霭，柔光箱，摄影棚灯具，三脚架，反光板，窗框竖条穿插主体，重复倒影，漂浮悬空"
)
# Backward-compatible alias
V35_NEGATIVE_PROMPT = V38_NEGATIVE_PROMPT


@dataclass
class ArtDirectionPlan:
    theme_id: str
    theme_name_zh: str
    scene_prompt: str
    negative_prompt: str
    typo_style: str          # "serif_luxury" | "modern_clean" | "oriental_zen"
    grade_preset: str        # "warm_editorial" | "moody_luxury" | "airy_kinfolk" | "cool_museum" | "celadon_zen"
    accent_hint: str         # "terracotta" | "champagne_gold" | "burgundy" | "obsidian" | "forest"
    display_mode: str
    surface_roughness: str   # "glossy" | "matte" | "seamless_wall" | "floor"
    layout_skeleton: str     # "masthead" | "swiss" | "oriental" | "footer_band" | "asymmetric_corner" | "promo_grid"
    eyebrow_en: str          # Restrained editorial English eyebrow (`OBJECT STUDY / 01`)
    product_dna: Dict[str, Any]
    forensics: Optional[CutoutForensicsCard] = None


def _light_direction_clause(forensics: CutoutForensicsCard) -> str:
    if forensics.light_confidence >= 0.22:
        if forensics.product_light_dir_x > 0:
            return "唯一自然主光从画面左上方 45 度真实斜射，右侧呈现顺滑柔和的自然明暗衰减"
        return "唯一自然主光从画面右上方 45 度真实斜射，左侧呈现顺滑柔和的自然明暗衰减"
    return "唯一自然侧顶窗光真实斜射塑形，明暗过渡富有中画幅胶片层次"


def _material_continuity_clause(mat_short: str, display_mode: str) -> str:
    """Positive material continuity in upper third (no objects, shallow f/2.8 defocus, NEVER sterile gradient!)."""
    if display_mode in ("ghost_mannequin_studio", "hanging_with_rail"):
        return (
            f"全出血满幅实拍，绝无白边相框；画面上方区域自然延续同款{mat_short}手作微肌理，无实体杂物遮挡，"
            "保留真实石灰批刀颗粒与轻柔斜光过渡，绝非光滑纯色渐变，无文字无水印无灯具"
        )
    return (
        f"全出血满幅实拍，绝无白边相框；画面上方四分之一区域自然延续同款{mat_short}微肌理，无实体物体遮挡，"
        "以哈苏 80mm f/2.8 真实光学浅景深轻度柔焦并保持柔和低对比（仍可见细腻石材/灰泥/织物肌理与轻柔斜向光影，绝非空气刷平滑渐变），"
        "主体轮廓正后方无生硬窗框竖线劈过，无文字无水印无灯具"
    )


V38_THEMES: Dict[str, Dict[str, Any]] = {
    # 1. Moroccan travertine arch + venetian blind sunbeams (00112 chair!)
    "travertine_arch_gobo": {
        "name_zh": "洞石拱门百叶斜阳（建筑家具美学）",
        "mat_short": "米白天然洞石与手作石灰墙",
        "typo_style": "serif_luxury",
        "grade_preset": "warm_editorial",
        "accent_hint": "terracotta",
        "surface_roughness": "floor",
        "layout_skeleton": "footer_band",
        "eyebrow_en": "ARCHITECTURAL LIVING — N°01",
        "hollow_floor": (
            "摩洛哥现代建筑室内实景家具商业摄影，三层空间纵深构图：前景为可见天然微小石孔肌理的米白洞石微水泥平坦地面，"
            "中景主体稳立于真实建筑地坪，远景为 f/2.8 浅景深微虚化的极简米杏色天然洞石拱门与手作批刀灰泥墙面；"
            "{light_clause}，午后 3200K 金色阳光穿过木质百叶窗在侧墙与地面投射出 3 到 4 道优雅柔和的斜向光影条纹与淡淡橄榄枝影，"
            "椅腿镂空间隙仅透出真实连贯的洞石地面与柔焦拱门墙面，绝无垫块或杂物；{mat_cont}，8k 哈苏中画幅胶片质感"
        ),
        "tabletop": (
            "高端建筑静物商业摄影，温润天然米白洞石平坦台面（可见细腻天然石材气孔与倒角边沿），"
            "远景为 f/2.8 柔焦的暖杏色手作批刀石灰墙面与隐约拱形建筑光影，{light_clause}，"
            "午后金色自然阳光穿过百叶窗投射柔和斜向光带与极淡橄榄枝投影；{mat_cont}，8k 哈苏中画幅实拍"
        ),
    },
    # 2. Dark matte box rescue: smoked walnut + warm grey honed limestone + crisp kicker light (coffee_00417!)
    "walnut_limestone_coffee": {
        "name_zh": "胡桃木灰岩暖侧光（精品暗黑礼盒）",
        "mat_short": "暖灰天然石灰岩与深胡桃木",
        "typo_style": "serif_luxury",
        "grade_preset": "warm_editorial",
        "accent_hint": "champagne_gold",
        "surface_roughness": "matte",
        "layout_skeleton": "swiss",
        "eyebrow_en": "SINGLE ORIGIN — ROASTERY EDITION",
        "tabletop": (
            "精品手冲咖啡商业静物实拍，深温润胡桃木细纹实木桌面（清晰可见真实哑光木纹），"
            "背景为中明度暖灰天然石灰岩批刀墙面（与深黑色礼盒形成清晰优雅的轮廓明度分离，绝非纯橙渐变墙），"
            "背景右侧一角以 f/2.8 浅景深微虚化露出深胡桃木竖条格栅纹理；{light_clause}，"
            "一道克制温暖的窄束侧光扫过墙面与礼盒侧面，台面一角克制散落 4 颗深烘咖啡豆与一只哑光粗陶小碟边缘作为真实尺度与品类叙事；"
            "{mat_cont}，8k 哈苏中画幅商业静物摄影"
        ),
    },
    # 3. Cool-specular chrome & leather architectural micro-cement (00348 chair!)
    "neutral_daylight_concrete": {
        "name_zh": "手作微水泥建筑天光（包豪斯金属皮革）",
        "mat_short": "浅暖灰手作微水泥",
        "typo_style": "modern_clean",
        "grade_preset": "cool_museum",
        "accent_hint": "obsidian",
        "surface_roughness": "floor",
        "layout_skeleton": "footer_band",
        "eyebrow_en": "BAUHAUS ARCHIVE — OBJECT 02",
        "hollow_floor": (
            "现代美术馆级建筑空间家具实拍，三层空间纵深：开阔平坦的浅暖灰天然微水泥地坪（可见细腻矿物沙粒微肌理），"
            "背景为带有真实手工批刀痕迹与微弱建筑垂直折面阴影的浅灰威尼斯微水泥墙面；{light_clause}，"
            "高窗漫射自然天光在墙面拉出高级雕塑明暗过渡，自然兼容镀铬钢管与皮革的中性棚拍高光，"
            "椅腿镂空间隙仅透出纯净连贯的地坪与手作灰墙，绝无支撑块或杂物；{mat_cont}，8k 哈苏中画幅实拍"
        ),
        "tabletop": (
            "Apple 与现代建筑画册级商业静物实拍，浅冷灰天然微水泥平坦台面（真实细微石材气孔肌理），"
            "背景为手工批刀浅灰艺术微水泥墙面与自然天窗柔和斜射光带，{light_clause}；{mat_cont}，8k 旗舰实拍"
        ),
    },
    # 4. Rescued summer iced drink: speckled terrazzo + fluted reeded glass + sunlit airiness (drink_00136!)
    "terrazzo_fluted_sunlight": {
        "name_zh": "晨光水磨石长虹玻璃（清透冷萃饮品）",
        "mat_short": "奶白水磨石与长虹玻璃晨光墙",
        "typo_style": "modern_clean",
        "grade_preset": "airy_kinfolk",
        "accent_hint": "forest",
        "surface_roughness": "matte",
        "layout_skeleton": "asymmetric_corner",
        "eyebrow_en": "BOTANICAL SPARKLING — SUMMER 26",
        "tabletop": (
            "清透通爽的夏日生活方式商业静物实拍，奶白色天然微粒水磨石平坦台面（清晰可见 2 至 4 毫米淡灰与米白天然碎石骨料肌理），"
            "右后方以 f/2.8 浅景深柔焦立着一片半透明竖纹长虹玻璃隔断，折射出晶莹通透的上午自然阳光竖向光带与台面细微水波焦散光斑，"
            "左侧及上方远景为明亮柔和的象牙白手作石灰墙面与一缕轻盈尤加利叶光影（严禁灰绿泥色或发暗橄榄色调）；"
            "{light_clause}，呈现冰爽晶莹的玻璃透光与明媚通透夏日空气感；{mat_cont}，8k 杂志商业摄影"
        ),
    },
    # 5. True Aesop architectural skincare: limewash plaster + chamfered travertine plinth + olive shadow (skincare_00451!)
    "aesop_limewash_atelier": {
        "name_zh": "Aesop 批刀灰泥与洞石台座（高定护肤）",
        "mat_short": "暖白手作批刀石灰灰泥墙",
        "typo_style": "serif_luxury",
        "grade_preset": "warm_editorial",
        "accent_hint": "terracotta",
        "surface_roughness": "matte",
        "layout_skeleton": "masthead",
        "eyebrow_en": "BOTANICAL FORMULATION — 30ML",
        "tabletop": (
            "Aesop 建筑美学级护肤商业静物实拍，温润米白色天然洞石平坦宽阔台座（细腻微孔肌理，与墙面同暖米色调系，台沿靠柔和自然光影过渡而非生硬深灰横线），"
            "背景为可见真实手工批刀肌理的温暖奶油白石灰涂料墙面；{light_clause}，"
            "左侧自然窗光在暖白石灰墙面一侧投射出一抹低对比柔美橄榄枝叶影与斜向晨光束，极简克制又富有呼吸与自然材质温度；"
            "{mat_cont}，8k 哈苏中画幅高定商业实拍"
        ),
    },
    # 6. True B&O / Blackbox Low-Key polished obsidian mirror (audio_00188 with baked reflection!)
    "obsidian_lowkey_mirror": {
        "name_zh": "B&O 深空黑曜石镜面（冷峻数码科技）",
        "mat_short": "深炭黑矿物微水泥暗墙",
        "typo_style": "modern_clean",
        "grade_preset": "moody_luxury",
        "accent_hint": "champagne_gold",
        "surface_roughness": "glossy",
        "layout_skeleton": "swiss",
        "eyebrow_en": "ACOUSTIC FLAGSHIP — ANC 48DB",
        "tabletop": (
            "B&O 与天猫小黑盒级低照度 Low-Key 科技旗舰商业实拍（整体曝光偏暗克制，深邃炭黑基调，严禁浅米灰或暖白墙面），"
            "高度抛光平滑如镜的深炭黑烤漆玻璃与黑曜石镜面平坦台面（自然承接原图清晰的深邃镜面倒影），"
            "背景为深炭灰近黑哑光微矿物颗粒微水泥墙面（保留细微石材矿物颗粒质感与深沉暗部细节）；"
            "{light_clause}，一道克制精准的冷白窄条轮廓光勾勒出台面边界与空间深邃感，冷峻克制高级；"
            "{mat_cont}，8k 顶级科技商业摄影"
        ),
    },
    # 7. Rescued cold Michelin macro cherries: dark wet slate + raw linen + dewdrops (06371!)
    "macro_cold_slate_linen": {
        "name_zh": "冷冽深板岩粗亚麻微距（生鲜美食大片）",
        "mat_short": "冷灰天然深板岩与暗亚麻",
        "typo_style": "serif_luxury",
        "grade_preset": "cool_museum",
        "accent_hint": "burgundy",
        "surface_roughness": "matte",
        "layout_skeleton": "asymmetric_corner",
        "eyebrow_en": "HARVEST SELECTION — JJJ GRADE",
        "macro_tabletop": (
            "米其林美食杂志 90mm 微距近景商业摄影，冷冽深灰天然板岩平坦桌面（清晰可见细微天然石板纹理与几滴晶莹微露水珠），"
            "桌面一侧边缘柔和铺着一角带自然织纹微褶的深炭灰粗纺亚麻餐布，"
            "背景 20 厘米外以 f/2.0 真实光学浅景深过渡为低饱和深冷灰石材与微肌理暗亚麻（严禁黄色雾霭、严禁浑浊红黄模糊水果色块、绝无建筑门洞或大厅）；"
            "{light_clause}，冷冽侧光烘托鲜果脆嫩深红光泽与立体水润质感；{mat_cont}，8k 微距商业实拍"
        ),
    },
    # 8. Song celadon oriental tea: rice-paper limewash + textured limestone + soft bamboo (tea_00373!)
    "celadon_zen_clean": {
        "name_zh": "宋式宣纸灰泥与竹影（东方茶礼美学）",
        "mat_short": "浅青灰宣纸肌理石灰墙",
        "typo_style": "oriental_zen",
        "grade_preset": "celadon_zen",
        "accent_hint": "forest",
        "surface_roughness": "matte",
        "layout_skeleton": "oriental",
        "eyebrow_en": "PRE-QINGMING — WEST LAKE LONGJING",
        "tabletop": (
            "宋式东方现代极简商业静物实拍，浅灰白天然粗纹莱姆石厚实平坦茶台（可见细腻石材微孔肌理），"
            "背景为连贯温润的莫兰迪浅青灰宣纸肌理手工石灰墙面（可见极其克制的纸纤维与灰泥微肌理，严禁硬竖线墙缝），"
            "画面最右侧边缘以 f/2.8 浅景深透出清雅柔和的晨光竹叶投影与一缕温润自然斜光；{light_clause}；"
            "{mat_cont}，8k 东方美学画册实拍"
        ),
    },
    # 9. COS ghost mannequin neutral plaster cyclorama (apparel_00120!)
    "ghost_mannequin_atelier": {
        "name_zh": "COS 威尼斯批刀灰泥棚（隐形模特廓形服饰）",
        "mat_short": "暖铅灰威尼斯手工批刀灰泥墙",
        "typo_style": "serif_luxury",
        "grade_preset": "cool_museum",
        "accent_hint": "obsidian",
        "surface_roughness": "seamless_wall",
        "layout_skeleton": "asymmetric_corner",
        "eyebrow_en": "AUTUMN / WINTER — DOWN SILHOUETTE",
        "ghost_mannequin_studio": (
            "COS 与 Acne Studios 级别高端时装目录棚拍，中暖铅灰色威尼斯手工批刀艺术灰泥墙面（清晰可见真实克制的手工石灰批刀肌理与微哑光质感，"
            "与纯白羽绒服形成高级清晰明度分离）；{light_clause}，一道柔和斜向自然窗光在灰泥墙面斜切出优雅克制的建筑明暗光影，"
            "保留羽绒服自然立体廓形，无地面、无桌面、无杂物、绝非光滑渐变背景纸；{mat_cont}，8k 时装目录实拍"
        ),
    },
    # 10. Designer boutique brass hanging rail + plaster & linen (03988 coat!)
    "hanging_rail_boutique": {
        "name_zh": "买手店黄铜挂杆与亚麻帘（悬垂大衣陈列）",
        "mat_short": "米杏手作洞石石灰墙",
        "typo_style": "serif_luxury",
        "grade_preset": "warm_editorial",
        "accent_hint": "terracotta",
        "surface_roughness": "seamless_wall",
        "layout_skeleton": "masthead",
        "eyebrow_en": "TAILORED COLLECTION — PURE WOOL",
        "hanging_with_rail": (
            "高级极简欧洲设计师买手店实景时装陈列，一根纤细考究的哑光拉丝黄铜/哑黑金属水平挂衣横杆平稳横贯衣架正上方并牢牢承托木衣架挂钩，"
            "背景为可见真实手工批刀微肌理的暖米杏色石灰岩灰泥墙面，画面最左侧边缘垂坠一角 f/2.8 浅景深柔焦的天然粗纺米白亚麻窗帘；"
            "{light_clause}，午后自然斜阳穿过窗棂在灰泥墙面投射柔和建筑光带，无桌面无杂乱家具；{mat_cont}，8k 时尚画报实拍"
        ),
    },
    # 11. Vogue / Toteme sunlit architectural floor studio (04497 barefoot model!)
    "editorial_floor_atelier": {
        "name_zh": "Toteme 暖阳建筑落地空间（全身时装大片）",
        "mat_short": "奶油威尼斯灰泥墙面",
        "typo_style": "serif_luxury",
        "grade_preset": "warm_editorial",
        "accent_hint": "terracotta",
        "surface_roughness": "floor",
        "layout_skeleton": "masthead",
        "eyebrow_en": "RESORT EDITION — SILK SLIP DRESS",
        "worn_full_body": (
            "无人极简地中海建筑室内空景商业摄影，空旷整洁且背景绝无其他人物或人影：前景地面为具有细腻天然矿物肌理的浅米白天然洞石微水泥平坦地坪，"
            "后景为连贯宽阔、可见柔和手工批刀灰泥肌理的暖奶油杏色威尼斯灰泥空墙面，画面最左侧边缘微虚化垂坠一角轻盈米白亚麻纱帘与踢脚线建立真实建筑空间尺度；"
            "{light_clause}，午后温暖金色斜阳柔和漫射在奶油灰泥空墙与微水泥地面上形成克制自然的斜向窗光与柔和接地投影，绝无任何额外人影、背影、雕像或立柱；"
            "{mat_cont}，8k 哈苏中画幅建筑室内实拍"
        ),
    },
    # 12. Collector walnut sideboard + warm practical lamp glow (00832 fox figurine!)
    "collector_console_warm": {
        "name_zh": "藏家胡桃木边柜暖光（当代艺术摆件）",
        "mat_short": "暖棕灰泥艺术墙面",
        "typo_style": "serif_luxury",
        "grade_preset": "warm_editorial",
        "accent_hint": "champagne_gold",
        "surface_roughness": "matte",
        "layout_skeleton": "footer_band",
        "eyebrow_en": "LIMITED COLLECTIBLE — STUDIO PIECE",
        "tabletop": (
            "当代艺术藏家家居实景商业摄影，三层纵深构图：前景为可见真实天然木纹的深胡桃木实木边柜宽阔台面，"
            "远景为 f/2.8 浅景深柔和虚化的暖棕灰手工灰泥墙面与一侧极隐约虚化的画框边角与一抹温暖琥珀色台灯漫射背光，"
            "温暖的琥珀家居背光自然呼应摆件毛发边缘的暖橘轮廓光，建立真实温馨的家居陈设尺度；{light_clause}；"
            "{mat_cont}，8k 家居美学杂志实拍"
        ),
    },
}

# Alias for backward compatibility
V35_THEMES = V38_THEMES


def select_editorial_art_direction(
    product_rgba: Image.Image,
    support_type: str = "tabletop",
    item_name: str = "",
    hint_prompt: str = "",
    preferred_theme: Optional[str] = None,
    sample_id: str = "",
    forensics: Optional[CutoutForensicsCard] = None,
) -> ArtDirectionPlan:
    """V3.8 Material-Rich Forensics-Driven Art Direction Router."""
    fc = forensics or run_cutout_forensics(
        product_rgba=product_rgba,
        sample_id=sample_id,
        item_name=item_name,
        hint_prompt=hint_prompt,
    )
    dm = fc.display_mode
    cat = fc.category

    if preferred_theme and preferred_theme in V38_THEMES:
        tid = preferred_theme
    elif dm == "macro_tabletop":
        tid = "macro_cold_slate_linen"
    elif dm == "ghost_mannequin_studio":
        tid = "ghost_mannequin_atelier"
    elif dm == "hanging_with_rail":
        tid = "hanging_rail_boutique"
    elif dm == "worn_full_body":
        tid = "editorial_floor_atelier"
    elif fc.has_baked_reflection and dm == "tabletop":
        tid = "obsidian_lowkey_mirror"
    elif cat == "coffee_luxury":
        tid = "walnut_limestone_coffee"
    elif cat == "oriental_tea":
        tid = "celadon_zen_clean"
    elif cat == "beverage_glass":
        tid = "terrazzo_fluted_sunlight"
    elif cat == "beauty_skincare":
        tid = "aesop_limewash_atelier"
    elif cat == "collectible_art":
        tid = "collector_console_warm"
    elif dm == "floor_showcase" or cat == "vehicle_automotive":
        tid = "neutral_daylight_concrete"
    elif cat == "kitchen_craft":
        tid = "travertine_arch_gobo"
    elif cat == "flatlay_tabletop":
        tid = "neutral_daylight_concrete"
    elif cat == "gadget_play":
        tid = "neutral_daylight_concrete"
    elif cat == "furniture_design" or dm == "hollow_floor":
        tid = "travertine_arch_gobo" if fc.warm_score >= 0.22 else "neutral_daylight_concrete"
    elif cat == "modern_audio_tech":
        tid = "obsidian_lowkey_mirror" if fc.has_baked_reflection else "neutral_daylight_concrete"
    else:
        if fc.needs_mid_bright_backdrop:
            tid = "walnut_limestone_coffee" if fc.warm_score >= 0.0 else "neutral_daylight_concrete"
        elif fc.needs_mid_dark_backdrop:
            tid = "ghost_mannequin_atelier" if dm in ("hanging_with_rail", "ghost_mannequin_studio") else "neutral_daylight_concrete"
        elif 85 <= fc.dominant_hue <= 165 and fc.mean_sat > 0.16:
            tid = "celadon_zen_clean"
        elif fc.warm_score > 0.04:
            tid = "aesop_limewash_atelier"
        else:
            tid = "terrazzo_fluted_sunlight"

    spec = V38_THEMES[tid]
    if dm in spec:
        raw_tmpl = spec[dm]
    elif dm == "hollow_floor" and "hollow_floor" in spec:
        raw_tmpl = spec["hollow_floor"]
    else:
        raw_tmpl = (
            spec.get("tabletop")
            or spec.get("macro_tabletop")
            or spec.get("ghost_mannequin_studio")
            or spec.get("hanging_with_rail")
            or spec.get("worn_full_body")
            or spec.get("hollow_floor")
        )

    light_clause = _light_direction_clause(fc)
    mat_cont = _material_continuity_clause(spec["mat_short"], dm)
    scene_prompt = raw_tmpl.format(light_clause=light_clause, mat_cont=mat_cont)

    return ArtDirectionPlan(
        theme_id=tid,
        theme_name_zh=spec["name_zh"],
        scene_prompt=scene_prompt,
        negative_prompt=V38_NEGATIVE_PROMPT,
        typo_style=spec["typo_style"],
        grade_preset=spec["grade_preset"],
        accent_hint=spec["accent_hint"],
        display_mode=dm,
        surface_roughness=spec.get("surface_roughness", "matte"),
        layout_skeleton=spec.get("layout_skeleton", "footer_band"),
        eyebrow_en=spec.get("eyebrow_en", "COLLECTION — EDITION 01"),
        product_dna=fc.to_dict(),
        forensics=fc,
    )
