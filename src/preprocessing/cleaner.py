import re


class TextCleaner:

    @staticmethod
    def clean(text: str) -> str:
        if not isinstance(text, str):
            raise TypeError("Input text must be a string.")

        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()