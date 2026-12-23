# python infer_only.py --model_path Qwen/Qwen2.5-VL-7B-Instruct \
#                      --output_jsonl geo3k_test_qwen2p5_7b_instruct.jsonl \
#                      --jsonl_path geometry3k/test.jsonl \
#                      --temperature 0.0 --repetition_penalty 1.0 --presence_penalty 1.5 --max_tokens 16384 --top_k 1 --top_p 1


# python infer_only.py --model_path Qwen/Qwen3.5-2B\
#                       --output_jsonl geo3k_validation_qwen3p5_2b_thinking.jsonl \
#                       --jsonl_path geometry3k/validation.jsonl

# python infer_only.py --model_path Qwen/Qwen3.5-2B \
#                      --output_jsonl mathvista_qwen3p5_2b_thinking.jsonl \
#                      --jsonl_path mathvista/testmini.jsonl \
#                      --image_folder mathvista/images \
#                      --dataset mathvista \
#                      --enable_thinking --max_tokens 32768

python infer_only.py --model_path Qwen/Qwen2.5-VL-7B-Instruct \
                     --output_jsonl mathvision_qwen2p5_7b_instruct.jsonl \
                     --jsonl_path mathvision/test.jsonl \
                     --image_folder mathvision/images/images \
                     --dataset mathvision \
                     --temperature 0.0 --repetition_penalty 1.0 --presence_penalty 1.5 \
                     --max_tokens 2048 --top_k 1 --top_p 1