"""Model builders. Load torch only after the driver selects its visible GPUs."""

from .llama import MODEL_SIZES, apply_lora, build_llama_config, build_llama_model

__all__ = [
    "MODEL_SIZES",
    "NUM_CLASSES",
    "apply_lora",
    "build_llama_config",
    "build_llama_model",
    "build_vision_model",
]

NUM_CLASSES = {"CIFAR10": 10, "CIFAR100": 100, "imagenet": 200}


def build_vision_model(args):
    from .resnet import ResNet18, ResNet18BN
    from .swin import swin_tiny_lite
    from .vit import deit_tiny

    dataset = args.dataset
    num_classes = NUM_CLASSES[dataset]
    if args.model == "deit_tiny":
        return deit_tiny(num_classes=num_classes, img_size=64 if dataset == "imagenet" else 32)
    if args.model == "swin_tiny_lite":
        return swin_tiny_lite(num_classes=num_classes)
    resnet = ResNet18BN if args.normalization == "BN" else ResNet18
    return resnet(num_classes=num_classes)
