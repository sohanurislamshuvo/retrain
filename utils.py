from ultralytics import YOLO
import yaml
import os

def get_model_classes(model_path):
    """Extract old class names from trained model.

    Returns dict {0: 'class_name', ...} or None if loading fails.
    """
    try:
        model = YOLO(model_path)
        return model.names
    except Exception:
        return None

def merge_classes(old_classes, new_classes):
    """Merge old + new class lists without duplicates.

    Args:
        old_classes: dict from model.names or empty dict
        new_classes: list of new class names
    """
    if old_classes is None:
        old_classes = {}
    old_list = list(old_classes.values()) if isinstance(old_classes, dict) else list(old_classes)
    merged = old_list + new_classes
    merged = list(dict.fromkeys(merged))  # remove duplicates while preserving order
    return merged

def create_yaml(train_path, val_path, class_names, yaml_path="data.yaml"):
    """Generate data.yaml for YOLO training."""
    data = {
        'train': train_path,
        'val': val_path,
        'nc': len(class_names),
        'names': class_names
    }
    with open(yaml_path, 'w') as f:
        yaml.dump(data, f)
    return yaml_path
