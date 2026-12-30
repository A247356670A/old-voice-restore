"""Two-language messages: tr("中文", "English") returns the one that matches the user's settings."""
import locale
import os

_lang = None


def set_lang(lang):
    global _lang
    _lang = lang


def lang():
    if _lang:
        return _lang
    value = os.environ.get("VRESTORE_LANG") or os.environ.get("LC_ALL") or os.environ.get("LANG") or ""
    if not value:
        try:
            value = locale.getlocale()[0] or ""
        except ValueError:
            value = ""
    return "zh" if value.lower().startswith(("zh", "chinese")) else "en"


def tr(zh, en):
    return zh if lang() == "zh" else en
