"""Hinglish linguistic utilities: normalization, Devanagari transliteration, and code-switch tagging."""

from __future__ import annotations

import re
from typing import Dict, List, Set, Tuple

# Common Romanized Hindi lexicon (function words, verbs, particles, discourse markers)
HINDI_LEXICON: Set[str] = {
    "aaj", "aana", "aap", "aapka", "aapko", "ab", "abhi", "acha", "accha", "achha",
    "agar", "alag", "apna", "apne", "apni", "arre", "arey", "aur", "baad", "baat",
    "baatein", "bahut", "bas", "bata", "batao", "bataiye", "beech", "bhai", "bhi",
    "bilkul", "bohot", "bol", "bola", "boli", "bolna", "bolne", "bolte", "bura",
    "chal", "chala", "chali", "chalo", "chahiye", "chhota", "chiz", "cheez", "daal",
    "de", "dekh", "dekha", "dekho", "dekhna", "dena", "dete", "diya", "do", "dono",
    "dost", "doosra", "dusra", "ek", "ekdum", "gaya", "gaye", "gayi", "ghar", "haan",
    "ha", "han", "hai", "hain", "halanki", "hamara", "hamare", "hamari", "har", "hi",
    "ho", "hoga", "hoge", "hogi", "hona", "hone", "hoon", "hu", "hua", "hue", "hui",
    "hum", "hume", "humko", "idhar", "in", "inka", "inko", "is", "ise", "iska", "iske",
    "iski", "isko", "isme", "itna", "itne", "itni", "ja", "jaana", "jaane", "jaate",
    "jab", "jagah", "jaise", "jaldi", "jana", "janta", "jante", "jawaab", "ji",
    "jiska", "jisse", "jo", "jugaad", "ka", "kab", "kabhi", "kahan", "kaha", "kahaan",
    "kaam", "kaise", "kaisi", "kal", "kam", "kar", "kara", "kare", "karega", "karenge",
    "kari", "karna", "karne", "karo", "karta", "karte", "karti", "karunga", "karungi",
    "kaun", "ke", "khud", "ki", "kisi", "kisko", "kitna", "kitne", "kiya", "kiye",
    "ko", "koi", "kuch", "kya", "kyaa", "kyon", "kyu", "kyuki", "kyunki", "lag",
    "laga", "lagi", "lagta", "lagte", "lagti", "le", "lekin", "lena", "lene", "lete",
    "liya", "liye", "log", "lo", "maamla", "matlab", "mtlb", "main", "maine", "mat",
    "mein", "mera", "mere", "meri", "mil", "mila", "mile", "milna", "milta", "mujhe",
    "mujhko", "na", "nahi", "nahin", "nayi", "naya", "naye", "ne", "nikal", "nikla",
    "paas", "pad", "pada", "padega", "padi", "padta", "pakka", "par", "pata", "pe",
    "pehle", "phir", "fir", "poora", "pura", "pooch", "puch", "raha", "rahe", "rahi",
    "reh", "rehta", "rehte", "rakh", "rakha", "rakho", "saath", "sab", "sabse",
    "sahi", "sak", "sakta", "sakte", "sakti", "samajh", "samjha", "samjhe", "samjho",
    "se", "seedha", "shayad", "sirf", "soch", "socha", "socho", "sun", "suna", "suno",
    "tab", "tak", "tarah", "tera", "tere", "teri", "tha", "the", "thi", "theek", "thik",
    "thoda", "thodi", "thode", "to", "toh", "tu", "tum", "tumhara", "tumhe", "udhar",
    "un", "unka", "unke", "unko", "upar", "us", "use", "uska", "uske", "uski", "usko",
    "usme", "waise", "wala", "wale", "wali", "woh", "vo", "wahi", "wahin", "yaar",
    "yahan", "yaha", "yeh", "ye", "yahi", "yahin", "zada", "zyada", "zindagi", "zaroor",
}

# Ambiguous words shared between English and Romanized Hindi (e.g. "to", "in", "is", "do", "no", "so", "par", "main")
AMBIGUOUS_EN_HI: Set[str] = {"to", "in", "is", "do", "par", "main", "hi", "hum", "us", "he", "me", "the", "a", "an", "on"}

# Explicit Hindi/Hinglish fillers & discourse particles
HINDI_FILLERS: Set[str] = {
    "matlab", "mtlb", "yaar", "toh", "na", "acha", "accha", "achha", "haan", "arre",
    "arey", "bhai", "samjhe", "dekho", "suno", "ekdum", "bas", "vo", "woh", "kya",
}

ENGLISH_FILLERS: Set[str] = {
    "um", "uh", "erm", "er", "ah", "hmm", "like", "basically", "actually",
    "literally", "right", "okay", "ok", "so", "well", "anyway",
}

# Canonical Romanization normalization for transliteration-tolerant WER
ROMANIZATION_EQUIVALENTS: Dict[str, str] = {
    "nahin": "nahi",
    "naheen": "nahi",
    "nai": "nahi",
    "han": "haan",
    "ha": "haan",
    "haaan": "haan",
    "kyaa": "kya",
    "kyu": "kyunki",
    "kyuki": "kyunki",
    "kyonki": "kyunki",
    "bohot": "bahut",
    "bhot": "bahut",
    "thik": "theek",
    "accha": "acha",
    "achha": "acha",
    "acha": "acha",
    "mtlb": "matlab",
    "matlb": "matlab",
    "mein": "mein",
    "me": "mein",
    "main": "mein",
    "hu": "hoon",
    "hun": "hoon",
    "hain": "hai",
    "vo": "woh",
    "wo": "woh",
    "ye": "yeh",
    "fir": "phir",
    "zada": "zyada",
    "jyada": "zyada",
    "krna": "karna",
    "krne": "karne",
    "kro": "karo",
    "kr": "kar",
    "smjh": "samajh",
    "arey": "arre",
    "are": "arre",
    "toh": "toh",
    "to": "toh",
    "yaar": "yaar",
    "yar": "yaar",
    "bhai": "bhai",
    "bhaiyya": "bhaiya",
    "zarur": "zaroor",
    "pura": "poora",
    "pehle": "pehle",
    "pahle": "pehle",
}

# Lightweight Devanagari -> Roman transliteration map for script-tolerant WER comparison
_DEVA_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h", "क़": "q", "ख़": "kh",
    "ग़": "g", "ज़": "z", "ड़": "d", "ढ़": "dh", "फ़": "f",
}
_DEVA_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऋ": "ri",
}
_DEVA_MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ृ": "ri",
    "ं": "n", "ँ": "n", "ः": "h", "्": "",
}
_DEVA_WORDS = {
    "हाँ": "haan", "हां": "haan", "नहीं": "nahi", "नही": "nahi",
    "क्या": "kya", "है": "hai", "हैं": "hai", "हूँ": "hoon",
    "तो": "toh", "मतलब": "matlab", "यार": "yaar", "अच्छा": "acha",
    "भाई": "bhai", "मैं": "mein", "में": "mein", "हम": "hum",
    "तुम": "tum", "आप": "aap", "और": "aur", "लेकिन": "lekin",
    "क्योंकि": "kyunki", "अभी": "abhi", "कल": "kal", "आज": "aaj",
    "करना": "karna", "करो": "karo", "कर": "kar", "रहा": "raha",
    "रहे": "rahe", "रही": "rahi", "ठीक": "theek", "बहुत": "bahut",
    "थोड़ा": "thoda", "समझे": "samjhe", "देखो": "dekho", "ना": "na",
    "वो": "woh", "ये": "yeh", "कुछ": "kuch", "सब": "sab",
}


def has_devanagari(text: str) -> bool:
    return bool(re.search(r"[\u0900-\u097F]", text))


def transliterate_devanagari_word(word: str) -> str:
    """Convert Devanagari word to approximate Romanized Hindi."""
    clean = word.strip(".,!?;:\"'()[]")
    if clean in _DEVA_WORDS:
        return _DEVA_WORDS[clean]
    out: List[str] = []
    chars = list(clean)
    for i, ch in enumerate(chars):
        if ch in _DEVA_VOWELS:
            out.append(_DEVA_VOWELS[ch])
        elif ch in _DEVA_CONSONANTS:
            out.append(_DEVA_CONSONANTS[ch])
            next_ch = chars[i + 1] if i + 1 < len(chars) else ""
            if next_ch not in _DEVA_MATRAS and next_ch != "" and next_ch != "्":
                out.append("a")
        elif ch in _DEVA_MATRAS:
            out.append(_DEVA_MATRAS[ch])
        else:
            out.append(ch)
    return "".join(out)


def tokenize(text: str) -> List[str]:
    """Tokenize Hinglish text preserving words and Devanagari tokens."""
    return re.findall(r"[A-Za-z0-9'\-]+|[\u0900-\u097F]+", text)


def normalize_token(token: str, transliterate: bool = False) -> str:
    """Normalize a single token for WER comparison."""
    tok = token.strip(".,!?;:\"'()[]{}").lower()
    if not tok:
        return ""
    if transliterate and has_devanagari(tok):
        tok = transliterate_devanagari_word(tok)
    if transliterate:
        tok = ROMANIZATION_EQUIVALENTS.get(tok, tok)
    return tok


def normalize_tokens(text: str, transliterate: bool = False) -> List[str]:
    tokens = [normalize_token(t, transliterate=transliterate) for t in tokenize(text)]
    return [t for t in tokens if t]


def _looks_like_hindi_phonotactics(tok: str) -> bool:
    """Conservative phonotactic heuristic for Romanized Hindi words not in small lexicon."""
    if len(tok) < 3:
        return False
    # Common Hindi suffixes & clusters rarely seen in standard English words
    if tok.endswith(("aao", "aaya", "aayi", "enge", "ungi", "unga", "wala", "wali", "wale")):
        return True
    if any(pat in tok for pat in ("bh", "dh", "gh", "jh", "kh", "chh")) and tok not in {
        "right", "night", "high", "light", "thought", "though", "through", "enough", "rough",
        "laugh", "cough", "tight", "might", "sight", "fight", "bright", "eight", "weight",
        "ghost", "ghetto", "khaki", "abhor", "adhere", "ahead",
    }:
        return True
    return False


def tag_hinglish_tokens(tokens: List[str]) -> List[Dict[str, object]]:
    """
    Tag each token with language ('en', 'hi', 'mixed') and detect switch points.
    Uses context around ambiguous tokens like 'to', 'main', 'is', 'do', 'par'.
    """
    raw_tags: List[str] = []
    for tok in tokens:
        low = tok.lower().strip(".,!?;:\"'()")
        if has_devanagari(low):
            raw_tags.append("hi")
            continue
        if "-" in low:
            parts = [p for p in low.split("-") if p]
            langs = {
                "hi" if (p in HINDI_LEXICON and p not in AMBIGUOUS_EN_HI) else "en"
                for p in parts
            }
            if len(langs) > 1:
                raw_tags.append("mixed")
                continue
        if low in AMBIGUOUS_EN_HI:
            raw_tags.append("ambig")
        elif low in HINDI_LEXICON or _looks_like_hindi_phonotactics(low):
            raw_tags.append("hi")
        else:
            raw_tags.append("en")

    # Resolve ambiguous tokens using left/right neighbor language context
    resolved: List[str] = []
    for i, tag in enumerate(raw_tags):
        if tag != "ambig":
            resolved.append(tag)
            continue
        left = next((raw_tags[j] for j in range(i - 1, -1, -1) if raw_tags[j] != "ambig"), "en")
        right = next((raw_tags[j] for j in range(i + 1, len(raw_tags)) if raw_tags[j] != "ambig"), left)
        low = tokens[i].lower()
        if low == "to" and left == "hi" and right == "hi":
            resolved.append("hi")  # likely Romanized "toh"
        elif low == "main" and (left == "hi" or right == "hi"):
            resolved.append("hi")  # "mein" / "main"
        elif low in {"is", "in", "do", "par", "hum"} and left == "hi" and right == "hi":
            resolved.append("hi")
        else:
            resolved.append("en")

    tagged: List[Dict[str, object]] = []
    prev_lang: str = ""
    for i, (tok, lang) in enumerate(zip(tokens, resolved)):
        is_switch = False
        if i > 0 and prev_lang and lang != prev_lang:
            is_switch = True
        elif lang == "mixed":
            is_switch = True
        tagged.append(
            {
                "index": i,
                "token": tok,
                "language": lang,
                "is_switch_point": is_switch,
                "switch_direction": f"{prev_lang}->{lang}" if is_switch and prev_lang else None,
            }
        )
        prev_lang = lang
    return tagged


def compute_code_mixing_index(languages: List[str]) -> Dict[str, float]:
    """
    Compute Code-Mixing Index (CMI) and switch statistics for an utterance.
    CMI = 100 * (1 - max(n_en, n_hi) / n_total) when mixed, 0 if monolingual.
    """
    if not languages:
        return {"cmi": 0.0, "hi_ratio": 0.0, "en_ratio": 0.0, "switch_count": 0}
    n_hi = sum(1 for l in languages if l in {"hi", "mixed"})
    n_en = sum(1 for l in languages if l == "en")
    total = len(languages)
    dominant = max(n_hi, n_en)
    cmi = round(100.0 * (1.0 - dominant / total), 2) if (n_hi > 0 and n_en > 0) else 0.0
    switches = sum(
        1 for i in range(1, len(languages)) if languages[i] != languages[i - 1]
    )
    return {
        "cmi": cmi,
        "hi_ratio": round(n_hi / total, 3),
        "en_ratio": round(n_en / total, 3),
        "switch_count": switches,
    }
