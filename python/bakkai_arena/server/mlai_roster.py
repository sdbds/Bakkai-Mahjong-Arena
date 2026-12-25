"""Canonical official BAKKAI MLAI Bot roster (`foundation`, `pro_01`..`pro_56`).

These official bot IDs occupy the reserved leading slots of the Arena bot
registry so MLAI models are first-class official bots rather than external
frontend-only placeholders. Legacy `mleague-ml-pro_XX` / `mleague-ml-foundation`
identifiers are transparently resolved to their canonical IDs (`pro_XX`,
`foundation`).
"""

from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class OfficialMlaiBotSpec:
    bot_id: str
    model_id: str
    name: str
    full_name_ja: str
    names: dict[str, str]
    is_foundation: bool = False


# Ordered roster: `foundation` (base model) followed by `pro_01`..`pro_56`.
# Short display names match the public M-League leaderboard localization,
# while `full_name_ja` matches `pro_split_v6.json` / M-League DuckDB names.
_RAW_OFFICIAL_MLAI_SPECS: tuple[tuple[str, str, str, str, str, str, bool], ...] = (
    # (bot_id, model_id, zh, zh_hant, ja_short, full_name_ja, is_foundation)
    ("pro_00", "pro_00", "分割线", "分割線", "分割線", "BAKKAI Foundation", True),
    ("miai-h-4p", "miai-h-4p", "Miai 4P-H", "Miai 4P-H", "Miai 4P-H", "Miai 4P-H 2613", True),
    ("pro_01", "pro_01", "园田", "園田", "園田", "園田賢", False),
    ("pro_02", "pro_02", "铃木 良", "鈴木 良", "鈴木 良", "鈴木優", False),
    ("pro_03", "pro_03", "堀", "堀", "堀", "堀慎吾", False),
    ("pro_04", "pro_04", "萩原", "萩原", "萩原", "萩原聖人", False),
    ("pro_05", "pro_05", "醍醐", "醍醐", "醍醐", "醍醐大", False),
    ("pro_06", "pro_06", "仲林", "仲林", "仲林", "仲林圭", False),
    ("pro_07", "pro_07", "二阶堂 亚", "二階堂 亞", "二階堂 亜", "二階堂亜樹", False),
    ("pro_08", "pro_08", "黑泽", "黑澤", "黒沢", "黒沢咲", False),
    ("pro_09", "pro_09", "内川", "內川", "内川", "内川幸太郎", False),
    ("pro_10", "pro_10", "铃木 小介", "鈴木 小介", "鈴木 小介", "鈴木大介", False),
    ("pro_11", "pro_11", "小林", "小林", "小林", "小林剛", False),
    ("pro_12", "pro_12", "白鸟", "白鳥", "白鳥", "白鳥翔", False),
    ("pro_13", "pro_13", "胜又", "勝又", "勝又", "勝又健志", False),
    ("pro_14", "pro_14", "本田", "本田", "本田", "本田朋広", False),
    ("pro_15", "pro_15", "佐佐木", "佐佐木", "佐々木", "佐々木寿人", False),
    ("pro_16", "pro_16", "日向", "日向", "日向", "日向藍子", False),
    ("pro_17", "pro_17", "渡边", "渡邊", "渡辺", "渡辺太", False),
    ("pro_18", "pro_18", "泷泽", "瀧澤", "滝沢", "滝沢和典", False),
    ("pro_19", "pro_19", "伊达", "伊達", "伊達", "伊達朱里紗", False),
    ("pro_20", "pro_20", "菅原", "菅原", "菅原", "菅原千瑛", False),
    ("pro_21", "pro_21", "浅井", "淺井", "浅井", "浅井堂岐", False),
    ("pro_22", "pro_22", "濑户熊", "瀨戶熊", "瀬戸熊", "瀬戸熊直樹", False),
    ("pro_23", "pro_23", "瑞原", "瑞原", "瑞原", "瑞原明奈", False),
    ("pro_24", "pro_24", "高宫", "高宮", "高宮", "高宮まり", False),
    ("pro_25", "pro_25", "中田", "中田", "中田", "中田花奈", False),
    ("pro_26", "pro_26", "茅森", "茅森", "茅森", "茅森早香", False),
    ("pro_27", "pro_27", "铃木 次郎", "鈴木 次郎", "鈴木 次郎", "鈴木たろう", False),
    ("pro_28", "pro_28", "涩川", "澀川", "渋川", "渋川難波", False),
    ("pro_29", "pro_29", "松本", "松本", "松本", "松本吉弘", False),
    ("pro_30", "pro_30", "浅见", "淺見", "浅見", "浅見真紀", False),
    ("pro_31", "pro_31", "二阶堂 瑠", "二階堂 瑠", "二階堂 瑠", "二階堂瑠美", False),
    ("pro_32", "pro_32", "竹内", "竹內", "竹内", "竹内元太", False),
    ("pro_33", "pro_33", "多井", "多井", "多井", "多井隆晴", False),
    ("pro_34", "pro_34", "冈田", "岡田", "岡田", "岡田紗佳", False),
    ("pro_35", "pro_35", "松濑", "松瀨", "松ヶ瀬", "松ヶ瀬隆弥", False),
    ("pro_36", "pro_36", "猿川", "猿川", "猿川", "猿川真寿", False),
    ("pro_37", "pro_37", "前原", "前原", "前原", "前原雄大", False),
    ("pro_38", "pro_38", "近藤", "近藤", "近藤", "近藤誠一", False),
    ("pro_39", "pro_39", "丸山", "丸山", "丸山", "丸山奏子", False),
    ("pro_40", "pro_40", "鱼谷", "魚谷", "魚谷", "魚谷侑未", False),
    ("pro_41", "pro_41", "村上", "村上", "村上", "村上淳", False),
    ("pro_42", "pro_42", "石桥", "石橋", "石橋", "石橋伸洋", False),
    ("pro_43", "pro_43", "泽崎", "澤崎", "沢崎", "沢崎誠", False),
    ("pro_44", "pro_44", "朝仓", "朝倉", "朝倉", "朝倉康心", False),
    ("pro_45", "pro_45", "藤崎", "藤崎", "藤崎", "藤崎智", False),
    ("pro_46", "pro_46", "和久津", "和久津", "和久津", "和久津晶", False),
    ("pro_47", "pro_47", "东城", "東城", "東城", "東城りお", False),
    ("pro_48", "pro_48", "下石", "下石", "下石", "下石戟", False),
    ("pro_49", "pro_49", "永井", "永井", "永井", "永井孝典", False),
    ("pro_50", "pro_50", "阿久津", "阿久津", "阿久津", "阿久津翔太", False),
    ("pro_51", "pro_51", "石井", "石井", "石井", "石井一馬", False),
    ("pro_52", "pro_52", "三浦", "三浦", "三浦", "三浦智博", False),
    ("pro_53", "pro_53", "逢川", "逢川", "逢川", "逢川恵夢", False),
    ("pro_54", "pro_54", "柴田", "柴田", "柴田", "HIRO柴田", False),
    ("pro_55", "pro_55", "尻无滨", "尻無濱", "尻無濱", "尻無濱航", False),
    ("pro_56", "pro_56", "佐野", "佐野", "佐野", "佐野ひなこ", False),
)


OFFICIAL_MLAI_BOTS: tuple[OfficialMlaiBotSpec, ...] = tuple(
    OfficialMlaiBotSpec(
        bot_id=bid,
        model_id=mid,
        name=zh,
        full_name_ja=full_ja,
        names={"zh": zh, "zh-Hant": zh_hant, "ja": ja_short},
        is_foundation=is_fnd,
    )
    for bid, mid, zh, zh_hant, ja_short, full_ja, is_fnd in _RAW_OFFICIAL_MLAI_SPECS
)

OFFICIAL_MLAI_BY_ID: dict[str, OfficialMlaiBotSpec] = {
    spec.bot_id: spec for spec in OFFICIAL_MLAI_BOTS
}

FOUNDATION_BOT_IDS: frozenset[str] = frozenset(
    spec.bot_id for spec in OFFICIAL_MLAI_BOTS if spec.is_foundation
)

# Official foundation baseline bots and their counterfactual match_id suffixes
# (`{game_code}{suffix}{seat}`, e.g. `L001...-avg-s0`, `L001...-miai-h-4p-s0`).
FOUNDATION_CF_MATCH_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("pro_00", "-avg-s"),
    ("miai-h-4p", "-miai-h-4p-s"),
)
FOUNDATION_CF_SUFFIX_BY_BOT: dict[str, str] = dict(FOUNDATION_CF_MATCH_SUFFIXES)

_LEGACY_ML_PREFIX = "mleague-ml-"
_PRO_ID_RE = re.compile(r"^pro_(\d{1,3})$", re.IGNORECASE)


def resolve_official_bot_id(raw_bot_id: str) -> str:
    """Resolve legacy MLAI aliases (`0`, `pro_0`, `foundation`, `base`,
    `mleague-ml-foundation`, `mleague-ml-pro_01`) to their canonical official
    bot ID (`pro_00`, `pro_01`..`pro_56`).
    """
    cleaned = (raw_bot_id or "").strip()
    if not cleaned:
        return cleaned
    lower = cleaned.lower()
    if lower.startswith(_LEGACY_ML_PREFIX):
        suffix = lower[len(_LEGACY_ML_PREFIX) :]
        if suffix in ("0", "pro_0", "pro_00", "foundation", "base"):
            return "pro_00"
        m = _PRO_ID_RE.match(suffix)
        if m:
            cand = f"pro_{int(m.group(1)):02d}"
            if cand in OFFICIAL_MLAI_BY_ID:
                return cand
        if suffix in OFFICIAL_MLAI_BY_ID:
            return suffix
    if lower in ("0", "pro_0", "pro_00", "foundation", "base"):
        return "pro_00"
    if lower in OFFICIAL_MLAI_BY_ID:
        return lower
    m = _PRO_ID_RE.match(lower)
    if m:
        cand = f"pro_{int(m.group(1)):02d}"
        if cand in OFFICIAL_MLAI_BY_ID:
            return cand
    return cleaned


def is_reserved_official_bot_id(bot_id: str) -> bool:
    """Return True if `bot_id` falls in a reserved official namespace."""
    cleaned = (bot_id or "").strip().lower()
    if not cleaned:
        return False
    if cleaned in OFFICIAL_MLAI_BY_ID:
        return True
    return (
        cleaned.startswith("pro_")
        or cleaned.startswith("anchor-")
        or cleaned.startswith(_LEGACY_ML_PREFIX)
        or cleaned in ("0", "foundation", "base")
    )


__all__ = [
    "OfficialMlaiBotSpec",
    "OFFICIAL_MLAI_BOTS",
    "OFFICIAL_MLAI_BY_ID",
    "FOUNDATION_BOT_IDS",
    "FOUNDATION_CF_MATCH_SUFFIXES",
    "FOUNDATION_CF_SUFFIX_BY_BOT",
    "resolve_official_bot_id",
    "is_reserved_official_bot_id",
]
