import re
import unicodedata

class TextCleaner:
    _VI_LETTER = (
        "A-Za-z"
        "\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u00FF"
        "\u0102\u0103\u0110\u0111\u0128\u0129\u0168\u0169"
        "\u01A0\u01A1\u01AF\u01B0\u1EA0-\u1EF9"
    )

    _ABBREVIATIONS = {
        # "được"
        "dc": "được",
        "đc": "được",
        # "đk": "được",  # lưu ý: có thể là "đăng ký" tùy ngữ cảnh, bỏ nếu cần
        # "không"
        "ko": "không",
        "kô": "không",
        "kh": "không",
        "khg": "không",
        "khong": "không",
        "hok": "không",
        "hông": "không",
        # "hk": "không",
        # Từ nối / đại từ / phó từ phổ biến
        "ntn": "như thế nào",
        "mn": "mọi người",
        "mng": "mọi người",
        "vs": "với",
        "cx": "cũng",
        "mk": "mình",
        "bn": "bạn",
        "ng": "người",
        "ns": "nói",
        "trc": "trước",
        "bh": "bao giờ",
        "bik": "biết",
        "bít": "biết",
        "đag": "đang",
        "đg": "đang",
        "nhìu": "nhiều",
        "nhg": "nhưng",
        "nma": "nhưng mà",
        "tks": "cảm ơn",
        "thks": "cảm ơn",
        "ib": "nhắn tin",
    }

    # Chặn cả ký tự tiếng Việt và dấu chấm "." liền kề (tránh v.v, file.dc, a.m...)
    _ABBR_PATTERN = "|".join(
        re.escape(k) for k in sorted(_ABBREVIATIONS, key=len, reverse=True)
    )
    _ABBR_RE = re.compile(
        rf"(?<![{_VI_LETTER}.])({_ABBR_PATTERN})(?![{_VI_LETTER}])(?!\.[{_VI_LETTER}])",
        re.IGNORECASE,
    )

    _VI_VOWELS = frozenset(
        "aeiouy"
        "àáảãạăằắẳẵặâầấẩẫậ"
        "èéẻẽẹêềếểễệ"
        "ìíỉĩị"
        "òóỏõọôồốổỗộơờớởỡợ"
        "ùúủũụưừứửữự"
        "ỳýỷỹỵ"
    )
    _KEEP_DOT_PAIRS = frozenset({("v", "v"), ("a", "m"), ("p", "m")})
    _COMMON_EXTS = frozenset(
        {
            "vn", "com", "net", "org", "io", "me", "tv", "co", "uk", "jp", "kr", "cn",
            "txt", "pdf", "doc", "docx", "jpg", "png", "mp3", "wav", "zip", "py",
        }
    )

    _CHAIN_OBF_RE = re.compile(
        rf"(?<![{_VI_LETTER}])"
        rf"[{_VI_LETTER}][ \t]*(?P<sep>[.\-/+|\\])[ \t]*[{_VI_LETTER}]"
        rf"(?:[ \t]*(?P=sep)[ \t]*[{_VI_LETTER}])+"
        rf"(?![{_VI_LETTER}])"
    )

    _PAIR_OBF_RE = re.compile(
        rf"(?<![{_VI_LETTER}])"
        rf"([{_VI_LETTER}]+)([.\-/+|\\])([{_VI_LETTER}]+)"
        rf"(?![{_VI_LETTER}])"
    )

    _SPACED_OBF_RE = re.compile(
        rf"(?<![{_VI_LETTER}])"
        rf"[{_VI_LETTER}](?:[ \t]+[{_VI_LETTER}]){{2,}}"
        rf"(?![{_VI_LETTER}])"
    )

    @classmethod
    def _has_vowel(cls, token: str) -> bool:
        return any(ch in cls._VI_VOWELS for ch in token.lower())

    @classmethod
    def _replace_abbr(cls, match: re.Match[str]) -> str:
        word = match.group(0)
        # Bỏ qua nếu viết HOA toàn bộ (tránh đụng mã hiệu/tên riêng như DC, HK, IB, NS...)
        if word.isupper():
            return word

        expanded = cls._ABBREVIATIONS.get(word.lower(), word)
        if word[0].isupper():
            return expanded.capitalize()
        return expanded

    @classmethod
    def _merge_chain_match(cls, match: re.Match[str]) -> str:
        """
            merge 
        """
        raw = match.group(0)
        compact = "".join(ch for ch in raw if ch.isalpha())
        if compact.isupper():
            return raw
        return compact

    @classmethod
    def _merge_pair_match(cls, match: re.Match[str]) -> str:
        left, sep, right = match.groups()
        l_low, r_low = left.lower(), right.lower()

        if left.isupper() and right.isupper():
            return match.group(0)

        if sep == "." and r_low in cls._COMMON_EXTS and len(left) >= 2:
            return match.group(0)

        if sep == "." and (l_low, r_low) in cls._KEEP_DOT_PAIRS:
            return match.group(0)

        if sep == "-" and r_low.startswith(l_low):
            return match.group(0)

        if not cls._has_vowel(left) or not cls._has_vowel(right):
            return left + right

        if l_low in ("gi", "qu") and r_low[0] in cls._VI_VOWELS:
            return left + right

        if len(right) == 1 and right in "aeiouy":
            return left + right

        return match.group(0)

    @classmethod
    def _merge_spaced_match(cls, match: re.Match[str]) -> str:
        tokens = match.group(0).split()
        if all(t.islower() for t in tokens) and any(
            t not in cls._VI_VOWELS for t in tokens
        ):
            return "".join(tokens)
        return match.group(0)

    @classmethod
    def clean_text(cls, text: str) -> str:
        """
            clean text
        """
        if not text:
            return ""

        text = unicodedata.normalize("NFC", text)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = "".join(
            ch
            for ch in text
            if ch in ("\n", "\r", "\t") or unicodedata.category(ch) not in ("Cc", "Cf", "Co")
        )

        text = re.sub(r"[*_`#~•·∙⋅^]+", "", text)

        text = cls._CHAIN_OBF_RE.sub(cls._merge_chain_match, text)

        for _ in range(3):
            updated = cls._PAIR_OBF_RE.sub(cls._merge_pair_match, text)
            if updated == text:
                break
            text = updated

        text = cls._SPACED_OBF_RE.sub(cls._merge_spaced_match, text)

        text = cls._ABBR_RE.sub(cls._replace_abbr, text)

        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"[ \t]*%+(?=\w)", " phần trăm ", text)
        text = re.sub(r"[ \t]*%+", " phần trăm", text)
        text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()
