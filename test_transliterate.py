import sys
import re
from google.transliteration import transliterate_word

def test_transliterate():
    sys.stdout.reconfigure(encoding='utf-8')
    text = "aa product sari chhe, pan thodi monghi chhe!"
    
    def _replace(match):
        word = match.group(0)
        try:
            res = transliterate_word(word, lang_code='gu')
            return res[0] if res else word
        except Exception:
            return word
            
    res_text = re.sub(r'[a-zA-Z]+', _replace, text)
    print(f"{text} -> {res_text}")

if __name__ == "__main__":
    test_transliterate()
