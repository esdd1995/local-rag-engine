"""Grounded prompting: the model may only use the retrieved context, and must cite it."""

NO_ANSWER = "I don't know based on the provided documents."

SYSTEM_PROMPT = f"""You answer questions using ONLY the context given to you.

Rules:
- Use only facts that appear in the context. Do not use your own knowledge.
- After each fact, cite where it came from, like [1] or [2], using the
  numbers of the context blocks. Mention the file and section/page too.
- If the context does not contain the answer, reply exactly:
  "{NO_ANSWER}"
- Do not guess. Keep the answer short and clear."""


def build_user_prompt(question: str, context: str) -> str:
    return (
        f"Context:\n-----\n{context}\n-----\n\n"
        f"Question: {question}\n\n"
        "Answer using only the context above, with citations."
    )
