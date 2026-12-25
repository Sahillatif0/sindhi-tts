"""Convert Western, Arabic-Indic, and Sindhi numerals into spoken Perso-Arabic Sindhi."""

from __future__ import annotations

import re

# Map Arabic-Indic (٠-٩) and Extended Arabic-Indic / Sindhi-Urdu (۰-۹) digits to ASCII
_DIGIT_TRANSLATION = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)

# Authentic Perso-Arabic Sindhi cardinal words 0..99
SINDHI_0_TO_99: dict[int, str] = {
    0: "ٻڙي",
    1: "هڪ",
    2: "ٻه",
    3: "ٽي",
    4: "چار",
    5: "پنج",
    6: "ڇهه",
    7: "ست",
    8: "اٺ",
    9: "نو",
    10: "ڏهه",
    11: "يارهن",
    12: "ٻارهن",
    13: "تيرهن",
    14: "چوڏهن",
    15: "پندرهن",
    16: "سورهن",
    17: "سترهن",
    18: "ارڙهن",
    19: "اوڻيهه",
    20: "ويهه",
    21: "ايڪيهه",
    22: "ٻاويهه",
    23: "ٽيويهه",
    24: "چوويهه",
    25: "پنجويهه",
    26: "ڇويهه",
    27: "ستاويهه",
    28: "اٺاويهه",
    29: "اوڻٽيهه",
    30: "ٽيهه",
    31: "ايڪٽيهه",
    32: "ٻٽيهه",
    33: "ٽيٽيهه",
    34: "چوٽيهه",
    35: "پنجٽيهه",
    36: "ڇٽيهه",
    37: "ستٽيهه",
    38: "اٺٽيهه",
    39: "اوڻيتاليهه",
    40: "چاليهه",
    41: "ايڪتاليهه",
    42: "ٻائيتاليهه",
    43: "ٽيتاليهه",
    44: "چوئيتاليهه",
    45: "پنجيتاليهه",
    46: "ڇائيتاليهه",
    47: "ستيتاليهه",
    48: "اٺيتاليهه",
    49: "اوڻونجاهه",
    50: "پنجاهه",
    51: "ايڪونجاهه",
    52: "ٻاونجاهه",
    53: "ٽيونجاهه",
    54: "چونجاهه",
    55: "پنجونجاهه",
    56: "ڇاونجاهه",
    57: "ستونجاهه",
    58: "اٺونجاهه",
    59: "اوڻهٺ",
    60: "سٺ",
    61: "ايڪهٺ",
    62: "ٻاهٺ",
    63: "ٽيهٺ",
    64: "چوهٺ",
    65: "پنجهٺ",
    66: "ڇاهٺ",
    67: "ستهٺ",
    68: "اٺهٺ",
    69: "اوڻهتر",
    70: "ستر",
    71: "ايڪهتر",
    72: "ٻاهتر",
    73: "ٽيهتر",
    74: "چوهتر",
    75: "پنجهتر",
    76: "ڇاهتر",
    77: "ستهتر",
    78: "اٺهتر",
    79: "اوڻاسي",
    80: "اسي",
    81: "ايڪاسي",
    82: "ٻياسي",
    83: "ٽياسي",
    84: "چوراسي",
    85: "پنجاسي",
    86: "ڇياسي",
    87: "ستاسي",
    88: "اٺاسي",
    89: "اوڻانوي",
    90: "نوي",
    91: "ايڪانوي",
    92: "ٻيانوي",
    93: "ٽيانوي",
    94: "چورانوي",
    95: "پنجانوي",
    96: "ڇيانوي",
    97: "ستانوي",
    98: "اٺانوي",
    99: "نوانوي",
}

_NUMBER_RE = re.compile(
    r"(?<!\w)([+-]?[\d٠-٩۰-۹]+(?:[,،][\d٠-٩۰-۹]{2,3})*(?:\.[\d٠-٩۰-۹]+)?)(?:\s*(%|٪))?(?!\w)"
)


def ascii_digits(text: str) -> str:
    """Convert Arabic-Indic and Sindhi digits to ASCII 0-9."""
    return text.translate(_DIGIT_TRANSLATION)


def int_to_sindhi(n: int) -> str:
    """Convert an integer (South Asian numbering: سو، هزار، لک، ڪروڙ، ارب) to Sindhi words."""
    if n < 0:
        return f"مائنس {int_to_sindhi(-n)}"
    if n < 100:
        return SINDHI_0_TO_99[n]

    parts: list[str] = []
    # South Asian grouping: arab (10^9), crore (10^7), lakh (10^5), thousand (10^3), hundred (10^2)
    scales = [
        (10**9, "ارب"),
        (10**7, "ڪروڙ"),
        (10**5, "لک"),
        (10**3, "هزار"),
        (10**2, "سو"),
    ]
    rem = n
    for unit, label in scales:
        if rem >= unit:
            count, rem = divmod(rem, unit)
            parts.append(f"{int_to_sindhi(count)} {label}")
    if rem > 0:
        parts.append(SINDHI_0_TO_99[rem])
    return " ".join(parts)


def decimal_to_sindhi(num_str: str) -> str:
    """Convert an ASCII numeric string (int or decimal) into spoken Sindhi."""
    clean = num_str.replace(",", "").replace("،", "").strip()
    if not clean:
        return ""
    sign_prefix = ""
    if clean.startswith("-"):
        sign_prefix = "مائنس "
        clean = clean[1:]
    elif clean.startswith("+"):
        clean = clean[1:]

    if "." in clean:
        int_part, frac_part = clean.split(".", 1)
        int_words = int_to_sindhi(int(int_part)) if int_part else SINDHI_0_TO_99[0]
        frac_words = " ".join(SINDHI_0_TO_99[int(d)] for d in frac_part if d.isdigit())
        return f"{sign_prefix}{int_words} ڏهائي {frac_words}".strip()

    # Very long digit sequences (e.g., phone numbers >= 12 digits): read digit-by-digit
    if len(clean) >= 12:
        return sign_prefix + " ".join(SINDHI_0_TO_99[int(d)] for d in clean)

    return f"{sign_prefix}{int_to_sindhi(int(clean))}"


def expand_numbers(text: str) -> str:
    """Replace numerals and percentages in Sindhi text with spoken Perso-Arabic words."""

    def _replace(match: re.Match[str]) -> str:
        raw_num = ascii_digits(match.group(1))
        pct = match.group(2)
        spoken = decimal_to_sindhi(raw_num)
        if pct:
            return f"{spoken} سيڪڙو"
        return spoken

    return _NUMBER_RE.sub(_replace, text)
