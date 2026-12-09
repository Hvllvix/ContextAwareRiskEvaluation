from __future__ import annotations

import re
import unicodedata


WordVocabularySize = 32768
CharacterVocabularySize = 65536
CharacterNgramLimit = 16
TurnSeparatorId = WordVocabularySize - 1
TokenPattern = re.compile(r"\S+", re.UNICODE)
ZeroWidthCharacters = str.maketrans("", "", "\u200b\u200c\u200d\ufeff")


def NormalizeText(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(ZeroWidthCharacters).lower()


def HashBucket(text: str, bucket_count: int) -> int:
    value = 2166136261
    for byte in text.encode("utf-8"):
        value = ((value ^ byte) * 16777619) & 0xFFFFFFFF
    return 1 + value % (bucket_count - 1)


def CharacterNgramIds(token: str) -> list[int]:
    characters = list(f"<{token}>")
    features = []
    seen = set()
    for size in (3, 4, 5):
        for start in range(max(0, len(characters) - size + 1)):
            feature = "".join(characters[start : start + size])
            bucket = HashBucket(feature, CharacterVocabularySize)
            if bucket not in seen:
                seen.add(bucket)
                features.append(bucket)
                if len(features) == CharacterNgramLimit:
                    return features
    return features


def Tokenize(text: str, maximum_length: int) -> tuple[list[int], list[list[int]]]:
    tokens = TokenPattern.findall(NormalizeText(text))
    if not tokens:
        tokens = ["<empty>"]
    tokens = tokens[-maximum_length:]
    word_ids = [HashBucket(token, WordVocabularySize - 1) for token in tokens]
    character_ids = [CharacterNgramIds(token) for token in tokens]
    return word_ids, character_ids


def TokenizeContext(
    context: list[str] | tuple[str, ...],
    text: str,
    maximum_length: int,
) -> tuple[list[int], list[list[int]]]:
    word_ids: list[int] = []
    character_ids: list[list[int]] = []
    for index, turn in enumerate([*context[-3:], text]):
        if index:
            word_ids.append(TurnSeparatorId)
            character_ids.append([])
        turn_words, turn_characters = Tokenize(turn, maximum_length)
        word_ids.extend(turn_words)
        character_ids.extend(turn_characters)
    word_ids = word_ids[-maximum_length:]
    character_ids = character_ids[-maximum_length:]
    return word_ids, character_ids


def PadFeatures(
    features: list[tuple[list[int], list[list[int]]]],
    maximum_length: int,
) -> tuple[list[list[int]], list[list[list[int]]]]:
    word_batch = []
    character_batch = []
    for word_ids, character_ids in features:
        word_ids = word_ids[-maximum_length:]
        character_ids = character_ids[-maximum_length:]
        missing = maximum_length - len(word_ids)
        word_batch.append([0] * missing + word_ids)
        character_batch.append(
            [[0] * CharacterNgramLimit for _ in range(missing)]
            + [
                values[:CharacterNgramLimit]
                + [0] * (CharacterNgramLimit - len(values[:CharacterNgramLimit]))
                for values in character_ids
            ]
        )
    return word_batch, character_batch
