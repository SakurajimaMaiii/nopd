import json
import time
from typing import List, Dict, Any
from openai import OpenAI

def read_jsonl(file_path: str) -> List[Dict[str, Any]]:
    with open(file_path, "r", encoding="utf-8") as f:
        return [json.loads(line.strip()) for line in f if line.strip()]


def write_jsonl(data_list: List[Dict[str, Any]], file_path: str) -> None:
    with open(file_path, "w", encoding="utf-8") as f:
        for item in data_list:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def build_llm_judge_prompt(question: str, gold_answer: str, prediction: str) -> str:
    prompt_template = """
### Task Description
You need to evaluate whether a model's prediction matches the given correct answer. The prediction should be considered correct if it conveys the same core meaning as the answer, even if the wording differs.
You must respond ONLY with either "Correct" or "Incorrect" - no other words, explanations, or formatting.

### Instructions
1. Carefully read the original question to understand what is being asked
2. Examine both the reference answer and model prediction
3. Determine if the prediction:
- Correctly answers the question (even if wording differs)
- Contains the same key information as the reference answer
- Doesn't introduce incorrect or irrelevant information

### Input Format
**Original Question:** [The exact question being asked]
**Reference Answer:** [The correct answer to the question]
**Model Prediction:** [The model's generated response]

### Evaluation Rules
- Answer "Correct" only if:
  - The prediction fully answers the original question
  - AND the core meaning matches the reference answer
  - AND there are no factual errors
- Answer "Incorrect" if:
  - Any part of the prediction contradicts the reference answer
  - OR the prediction fails to answer the question
  - OR the prediction adds incorrect information

### Required Output Format
Correct/Incorrect

### Evaluation Example
**Original Question:** How many planets are in our solar system?
**Reference Answer:** There are 8 planets.
**Model Prediction:** The solar system contains 8 major planets.
**Judgment:** Correct

### Actual Evaluation
**Original Question:** {question}
**Reference Answer:** {gold_answer}
**Model Prediction:** {prediction}

**Judgment:**
"""
    return prompt_template.format(
        question=question,
        gold_answer=gold_answer,
        prediction=prediction
    )


def run_llm_as_a_judge(
    question: str,
    gold_answer: str,
    prediction_response: str,
    model_name: str = "gpt-3.5-turbo",
    max_retry: int = 5,
    retry_interval: int = 1
) -> str:
    client = OpenAI()
    
    prompt = build_llm_judge_prompt(question, gold_answer, prediction_response)
    messages = [{"role": "user", "content": prompt}]

    for attempt in range(max_retry):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0.0,
            )
            result = response.choices[0].message.content.strip()
            return result

        except:
            time.sleep(retry_interval)

    return "Failed Judge"