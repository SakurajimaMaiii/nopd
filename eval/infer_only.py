import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from utils import read_jsonl, write_jsonl
import os
import argparse
from copy import deepcopy

os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
os.environ["OMP_NUM_THREADS"] = "4"


DATASETS = ["geo3k","mathvista","mathvision"]
ALL_CHOICES = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"



def build_mcq_options_part(options):
    prompt = []
    for o,c in zip(options,ALL_CHOICES):
        prompt.append(f"{c}. {o}") 
    prompt = "\n".join(prompt).strip()
    return prompt




def build_prompt(data,dataset_name):
    assert dataset_name in DATASETS, f"{dataset_name} is not supported"
    if dataset_name=="geo3k":
        question = data["question"]
        prompt = question + """Please reason step by step, and put your final answer within \\boxed{}."""
        return prompt
    elif dataset_name=="mathvista":
        question = data["question"]       
        question_type = data["question_type"]
        answer_type = data["answer_type"]
        precision = data['precision']
        # for multichoice
        if question_type=="multi_choice":
            assert answer_type == "text"
            choices = data["choices"]
            choices_part = build_mcq_options_part(choices)
            prompt = [question]
            prompt.append(choices_part)
            prompt.append("Please answer the question and provide the correct option letter (e.g., A, B, C, D) at the end.")
            prompt.append("""Please reason step by step, and put your final answer within \\boxed{}.""")
            prompt = "\n".join(prompt).strip()
            return prompt
        else:
            assert answer_type in ["integer", "float", "list"]
            
            if answer_type=="integer":
                prompt = [question]
                prompt.append("Please answer the question requiring an integer answer and provide the final value (e.g., 1, 2, 3) at the end.")
                prompt.append("""Please reason step by step, and put your final answer within \\boxed{}.""")
                prompt = "\n".join(prompt).strip()
                return prompt
            elif answer_type == "float" and precision == 1:
                prompt = [question]
                prompt.append("Please answer the question requiring a floating-point number with one decimal place and provide the final value (e.g., 1.2, 1.3, 1.4) at the end.")
                prompt.append("""Please reason step by step, and put your final answer within \\boxed{}.""")
                prompt = "\n".join(prompt).strip()
                return prompt
            elif answer_type == "float" and precision == 2:
                prompt = [question]
                prompt.append("Please answer the question requiring a floating-point number with two decimal place and provide the final value (e.g., 1.23, 1.34, 1.45) at the end.")
                prompt.append("""Please reason step by step, and put your final answer within \\boxed{}.""")
                prompt = "\n".join(prompt).strip()
                return prompt
            elif answer_type == "list":
                prompt = [question]
                prompt.append("Please answer the question requiring a Python list as an answer and provide the final list, e.g., [1, 2, 3], [1.2, 1.3, 1.4], at the end.")
                prompt.append("""Please reason step by step, and put your final answer within \\boxed{}.""")
                prompt = "\n".join(prompt).strip()
                return prompt
    elif dataset_name=="mathvision":
        question = data["question"].strip()
        options = data["options"]
        if options:
            options = build_mcq_options_part(options)
        else:
            options = ""
        prompt = question + "\n" + options
        prefix = """Please reason step by step, and put your final answer within \\boxed{}.
If it is a multiple choice question, only one letter is allowed in \\boxed{}.
"""
        return prefix + prompt
    else:
        pass




def prepare_inputs_for_vllm(messages, processor,enable_thinking=True):
    text = processor.apply_chat_template(messages, 
                                         tokenize=False, 
                                         add_generation_prompt=True,
                                         enable_thinking=enable_thinking)
    # qwen_vl_utils 0.0.14+ reqired
    image_inputs, video_inputs, video_kwargs = process_vision_info(
        messages,
        image_patch_size=processor.image_processor.patch_size,
        return_video_kwargs=True,
        return_video_metadata=True
    )
    # print(f"video_kwargs: {video_kwargs}")

    mm_data = {}
    if image_inputs is not None:
        mm_data['image'] = image_inputs
    if video_inputs is not None:
        mm_data['video'] = video_inputs

    return {
        'prompt': text,
        'multi_modal_data': mm_data,
        'mm_processor_kwargs': video_kwargs
    }


def build_single_message(image_folder, data,dataset_name):
    # to support multi-image, e.g. for MMMU
    image_path = data["image_path"]
    if isinstance(image_path,str):
        image_path = [image_path]
    image_path = [f"{image_folder}/{s}" for s in image_path]


    # build prompt, need to input dataset?
    prompt = build_prompt(data,dataset_name)

    items = []
    for img in image_path:
        items.append({"type":"image","image":img})
    items.append({"type":"text","text":prompt})

    message = [
    {
        "role": "user",
        "content": items,
    }
]
    return message


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="geo3k",
                        choices=DATASETS)
    # 路径参数
    parser.add_argument("--model_path", type=str, default="/root/autodl-tmp/Qwen/Qwen3.5-2B",
                        help="Path to the pre-trained model")
    parser.add_argument("--jsonl_path", type=str, default="geometry3k/test.jsonl",
                        help="Path to input jsonl file")
    parser.add_argument("--image_folder", type=str, default="geometry3k/images",
                        help="Folder containing images")
    parser.add_argument("--output_jsonl", type=str, default="geo3k_test_qwen3p5_2b_thinking.jsonl",
                        help="Path to output jsonl file")
    
    # 生成参数
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Sampling temperature")
    parser.add_argument("--max_tokens", type=int, default=81920,
                        help="Maximum number of tokens to generate")
    parser.add_argument("--top_k", type=int, default=20,
                        help="Top k sampling parameter")
    parser.add_argument("--top_p", type=float, default=0.95,
                        help="Top p sampling parameter")
    parser.add_argument("--min_p", type=float, default=0.0,
                        help="Minimum probability parameter")
    parser.add_argument("--presence_penalty", type=float, default=1.5,
                        help="Presence penalty")
    parser.add_argument("--repetition_penalty", type=float, default=1.0,
                        help="Repetition penalty")
    parser.add_argument("--enable_thinking", action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    text_data = read_jsonl(args.jsonl_path)
    
    processor = AutoProcessor.from_pretrained(args.model_path)
    messages = []
    for data in text_data:
        message = build_single_message(args.image_folder, data,args.dataset)
        messages.append(message)
    inputs = [prepare_inputs_for_vllm(message, processor,args.enable_thinking) for message in messages]

    llm = LLM(
        model=args.model_path,
        mm_encoder_tp_mode="data",
        gpu_memory_utilization=0.7,
    )

    sampling_params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        top_k=args.top_k,
        top_p=args.top_p,
        min_p=args.min_p,
        presence_penalty=args.presence_penalty,
        repetition_penalty=args.repetition_penalty,
        stop_token_ids=[],
    )

    outputs = llm.generate(inputs, sampling_params=sampling_params)

    res = []
    for data, output in zip(text_data, outputs):
        tmp = deepcopy(data)
        tmp["output"] = output.outputs[0].text
        res.append(tmp)
    print(f"save results to {args.output_jsonl}")
    write_jsonl(res, args.output_jsonl)
    print("finish")