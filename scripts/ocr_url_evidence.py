"""Shared permissive URL matching with short-alias boundary evidence."""
import re
import unicodedata

URL = re.compile(r'(?:https?://|www\.)[^\s]+|(?:[a-z0-9-]+\.)+[a-z]{2,}(?:[/?#][^\s]*)?', re.I)


def non_url_segments(text):
    return URL.split(text)


def url_evidence(text, alias):
    """Never join URL components. Keep internal coincidences at a weaker tier."""
    result = []
    for match in URL.finditer(text):
        url = unicodedata.normalize('NFKC', match.group()).casefold()
        url = re.sub(r'^https?://', '', url)
        for token in re.findall(r'[^\W_]+', url):
            # Preserve letter/digit boundaries as well as URL punctuation.
            for part in re.split(r'(?<=\d)(?=[^\d])|(?<=[^\d])(?=\d)', token):
                start = part.find(alias)
                while start >= 0:
                    left, right = start == 0, start + len(alias) == len(part)
                    yes = (left and right if len(alias) <= 2 else
                           left or right if len(alias) == 3 else True)
                    result.append({'url': match.group(), 'token': part,
                        'offset': start, 'left_boundary': left, 'right_boundary': right,
                        'tier': 'possible_yes' if yes else 'possible_no'})
                    start = part.find(alias, start + 1)
    return result
