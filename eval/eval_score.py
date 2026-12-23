from utils import read_jsonl,run_llm_as_a_judge
import re
from tqdm import tqdm

CHOICES = "ABCDEFG"


def clean_thinking(answer_text:str):
    if "</think>" in answer_text:
        after_think = answer_text.split("</think>", 1)[1]
        answer_text = after_think
    return answer_text


def extract_boxed_content(pred_str: str):
    ans = pred_str.split("boxed")[-1]
    if not ans:
        return ""
    if ans[0] == "{":
        stack = 1
        a = ""
        for c in ans[1:]:
            if c == "{":
                stack += 1
                a += c
            elif c == "}":
                stack -= 1
                if stack == 0:
                    break
                a += c
            else:
                a += c
    else:
        a = ans.split("$")[0].strip()
    return a



def judge_mathvista(data):
    pred = data["output"]
    pred = extract_boxed_content(pred)
    question_type=data["question_type"]
    answer = data["answer"]
    if question_type=="multi_choice":
        choices = data["choices"]
        gt = choices.index(answer)
        gt = CHOICES[gt]
        return pred==gt
    else:
        return pred==answer




def judge_mathvision(data):
    pred = data["output"]
    pred = extract_boxed_content(pred)
    options = data["options"]
    answer = data["answer"]
    if options:
        # multi-choice
        if pred in ["A","B","C","D","E"]:
            return pred==answer
        else:
            return False
    else:
        return pred==answer



data_list = read_jsonl("mathvista_qwen3p5_2b_thinking.jsonl")
total = len(data_list)
correct = 0
for data in data_list:
    is_correct = judge_mathvision(data)
    if is_correct:
        correct += 1
    else:
        print(extract_boxed_content(data["output"]),data["answer"])

print("acc:",correct/total*100)




# data_list = read_jsonl("mathvista_qwen3p5_2b_thinking.jsonl")
# total = len(data_list)
# correct = 0
# for data in data_list:
#     is_correct = judge_mathvista(data)
#     if is_correct:
#         correct += 1
#     else:
#         print(extract_boxed_content(data["output"]),data["answer"])

# print("acc:",correct/total*100)
# llm_judge_model = "deepseek-chat"
# data_path = "geo3k_validation_qwen3p5_2b_thinking.jsonl"
# data = read_jsonl(data_path)
# # from transformers import AutoProcessor
# # tokenizer = AutoProcessor.from_pretrained("/root/autodl-tmp/Qwen/Qwen2.5-VL-7B-Instruct").tokenizer
# # output_len_list = [len(tokenizer.encode(s["output"])) for s in tqdm(data)]
# # print("min token:",min(output_len_list),"avg token:",sum(output_len_list)/len(output_len_list),"max token:",max(output_len_list))
# # assert 0
# total = len(data)
# correct = 0
# res = []
# for d in tqdm(data):
#     pred = d["output"]
#     gt = d["answer"]
#     pred = clean_thinking(pred)
#     pred = extract_boxed_content(pred)
#     if pred==gt:
#         correct += 1
#     else:
#         # do llm judge
#         print("use llm judge to check")
#         judge = run_llm_as_a_judge(question=d["question"], gold_answer=gt, prediction_response=pred,model_name=llm_judge_model)
#         print(f"pred:{pred},gt:{gt},llm judge:{judge}")
#         if judge=="Correct":
#             correct += 1

# print("acc",correct / total * 100,correct,total)
        


