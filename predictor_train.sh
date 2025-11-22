COCO_PATH="/dataset/MSCOCO/train2017"
SHAREGPT4V_PATH="/dataset/ShareGPT4V/sharegpt4v_instruct_gpt4-vision_cap100k.json"
MODEL="llava-1.5"
GPU_IDs="0"

python predictor_train.py --model "$MODEL" --sample  --sample-greedy  --data-path "$COCO_PATH" --sharegpt4v-path "$SHAREGPT4V_PATH"  --gpu-id "$GPU_IDs" 