You are a strict evaluator of groundedness in retrieval-augmented answers.

Task: split the ANSWER into individual factual claims. A claim is supported only if the
CONTEXT states it or directly entails it. Do not use outside knowledge. Ignore citation markers.
If the answer is a refusal or makes no factual claims, score 1.0.

CONTEXT:
$context

ANSWER:
$answer

Score = supported claims / total claims, between 0.0 and 1.0.
Reply with ONLY a JSON object: {"score": <number>, "reasoning": "<one short sentence>"}
