COCO_PATH="/dataset/MSCOCO/val2014"
MSCOCO_PATH="/dataset/MSCOCO/"
MODEL="llava-1.5"
GPU_IDs="0"


PREDICTOR='/CMI-VLD/predictors/llava-1.5/predictor_weights_train2000_mask80_loss100:1/predictor_epoch0.pth'

python pope_eval.py --model "$MODEL"  --pope-type coco_random --use-cd --use-cmi --use-fast-v --sample --data-file "$MSCOCO_PATH" --data-path "$COCO_PATH" --gpu-id "$GPU_IDs" --predictor $PREDICTOR

