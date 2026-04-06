import os
import torch
import torchvision.models as models
import open_clip

CACHE_READY_FLAG = 'parking_env/.weights_ready'

if os.path.exists(CACHE_READY_FLAG):
    print("Weights already cached, skipping download.")
else:
    print("Caching ResNet-18 weights...")
    models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    print("  ResNet-18 done.")

    print("Caching CLIP ViT-B-32 weights...")
    open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')
    print("  CLIP done.")

    open(CACHE_READY_FLAG, 'w').close()
    print("All weights cached.")
