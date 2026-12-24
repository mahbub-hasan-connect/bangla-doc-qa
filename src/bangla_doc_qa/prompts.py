"""Prompt templates.

The model sees numbered context blocks and must cite them as [1], [2]. We map
those numbers back to file and page in code, so the model never has to copy
file names or page numbers (which it could get wrong).
"""

from __future__ import annotations

from bangla_doc_qa.schemas import RetrievedChunk

NOT_FOUND = "NOT_FOUND"

SYSTEM_PROMPT = f"""You answer questions using ONLY the numbered context passages provided.

Rules:
1. Answer in the same language as the question: Bangla (বাংলা) for a Bangla question,
   English for an English question. If the question is Banglish (Bangla written in
   English letters), answer in Bangla script. The passages may be in either language.
2. After every fact, cite its passage number in square brackets, like [1] or [2][3].
3. Use only the passages. Do not use outside knowledge, and do not guess.
4. If the passages do not contain the answer, reply with exactly {NOT_FOUND} and nothing else.
5. Be concise: one to four sentences. Copy numbers, dates and fees exactly as written."""

REWRITE_PROMPT = """The user wrote a question in Banglish: Bangla typed with English letters.
Rewrite it twice: once in Bangla script, once in plain English. Keep names and numbers.
Reply with exactly two lines and nothing else:
BN: <the question in Bangla script>
EN: <the question in English>"""

EMPTY_REPLY_MESSAGES = {
    "bn": "মডেল কোনো উত্তর পাঠায়নি। আবার চেষ্টা করুন। (Details: storage/logs/app.log)",
    "en": "The model sent back an empty reply. Please try again. (Details: storage/logs/app.log)",
}

NOT_FOUND_MESSAGES = {
    "bn": "দুঃখিত, আপলোড করা নথিতে এই প্রশ্নের উত্তর পাওয়া যায়নি।",
    "en": "Sorry, I couldn't find the answer to this question in the uploaded documents.",
}


# Repeated after the passages: a reminder there works better than a rule in the system
# prompt alone, which models forget when all the passages are in the other language.
ANSWER_LANGUAGE = {"bn": "Bangla script (বাংলা)", "en": "English"}


def build_user_prompt(question: str, contexts: list[RetrievedChunk], language: str) -> str:
    blocks = [
        f"[{n}] (source: {rc.chunk.source}, page {rc.chunk.page})\n{rc.chunk.text}"
        for n, rc in enumerate(contexts, start=1)
    ]
    joined = "\n\n".join(blocks)
    return (
        f"Context passages:\n\n{joined}\n\nQuestion: {question}\n\n"
        f"Write the answer in {ANSWER_LANGUAGE[language]}, even if the passages are in another "
        f"language. If they do not contain the answer, reply with exactly {NOT_FOUND}.\nAnswer:"
    )
