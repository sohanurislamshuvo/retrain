import streamlit as st
from ultralytics import YOLO
from utils import get_model_classes, merge_classes, create_yaml
import os

st.title("YOLO Incremental Training Dashboard")

# 1️⃣ Upload / select model
model_file = st.file_uploader("Upload existing YOLO model (.pt)", type=["pt"])

# 2️⃣ Select dataset
def get_available_datasets():
    """Scan datasets/ folder for available datasets.

    Supports two structures:
    - train/val structure: dataset/train/, dataset/val/
    - flat structure: dataset/images/, dataset/labels/
    """
    datasets_dir = "datasets"
    available = []
    if os.path.isdir(datasets_dir):
        for name in os.listdir(datasets_dir):
            dataset_path = os.path.join(datasets_dir, name)
            if not os.path.isdir(dataset_path):
                continue
            # Check for train/val structure
            has_train_val = (
                os.path.isdir(os.path.join(dataset_path, "train")) and
                os.path.isdir(os.path.join(dataset_path, "val"))
            )
            # Check for flat images/labels structure
            has_images_labels = (
                os.path.isdir(os.path.join(dataset_path, "images")) and
                os.path.isdir(os.path.join(dataset_path, "labels"))
            )
            if has_train_val or has_images_labels:
                available.append(name)
    return available

def get_dataset_structure(dataset_name):
    """Determine dataset structure and return (train_path, val_path, structure_type)."""
    dataset_path = os.path.join("datasets", dataset_name)
    train_path = os.path.join(dataset_path, "train")
    val_path = os.path.join(dataset_path, "val")

    if os.path.isdir(train_path) and os.path.isdir(val_path):
        return train_path, val_path, "train_val"
    else:
        # Flat structure - use images folder for both train and val
        images_path = os.path.join(dataset_path, "images")
        return images_path, images_path, "flat"

def load_dataset_classes(dataset_name):
    """Load classes from dataset's classes.txt file."""
    dataset_path = os.path.join("datasets", dataset_name)
    classes_file = os.path.join(dataset_path, "classes.txt")
    if os.path.isfile(classes_file):
        with open(classes_file, 'r') as f:
            classes = [line.strip() for line in f if line.strip()]
        return classes
    return []

available_datasets = get_available_datasets()
dataset_options = available_datasets + ["Custom path..."]

selected_dataset = st.selectbox("Select dataset", dataset_options)

if selected_dataset == "Custom path...":
    train_dir = st.text_input("Path to train folder", "datasets/dataset_new/train")
    val_dir = st.text_input("Path to val folder", "datasets/dataset_new/val")
    dataset_classes = []
else:
    train_dir, val_dir, structure_type = get_dataset_structure(selected_dataset)
    dataset_classes = load_dataset_classes(selected_dataset)
    if structure_type == "flat":
        st.caption(f"Flat dataset: `{train_dir}` (images/labels structure)")
    else:
        st.caption(f"Train: `{train_dir}` | Val: `{val_dir}`")

# Show classes from dataset
if dataset_classes:
    st.write(f"**Classes from dataset:** {', '.join(dataset_classes)}")
    new_classes = dataset_classes
    # Option to add extra classes
    extra_classes_input = st.text_input("Add extra classes (optional, comma separated)", "")
    if extra_classes_input.strip():
        extra_classes = [c.strip() for c in extra_classes_input.split(",") if c.strip()]
        new_classes = dataset_classes + extra_classes
else:
    new_classes_input = st.text_area("New classes (comma separated)", "")
    new_classes = [c.strip() for c in new_classes_input.split(",") if c.strip()]

# 3️⃣ Training options
epochs = st.number_input("Epochs", min_value=1, value=50)
imgsz = st.number_input("Image size", min_value=64, value=640)
resume_training = st.checkbox("Resume previous training if exists")

if st.button("Start Training"):
    # Validate model upload
    if not model_file:
        st.error("Please upload a YOLO model file (.pt) before starting training.")
    # Validate dataset paths
    elif not os.path.isdir(train_dir):
        st.error(f"Training directory not found: {train_dir}")
    elif not os.path.isdir(val_dir):
        st.error(f"Validation directory not found: {val_dir}")
    else:
        try:
            # Ensure models directory exists
            os.makedirs("models", exist_ok=True)

            model_path = f"models/{model_file.name}"
            # Save uploaded model
            with open(model_path, "wb") as f:
                f.write(model_file.getbuffer())

            # 1️⃣ Get old classes
            old_classes = get_model_classes(model_path)
            if old_classes is None:
                st.error("Failed to load model. Please check the model file is valid.")
            else:
                # 2️⃣ Merge old + new
                merged_classes = merge_classes(old_classes, new_classes)

                # 3️⃣ Create YAML
                yaml_path = create_yaml(train_dir, val_dir, merged_classes)

                # 4️⃣ Load model
                model = YOLO(model_path)

                # 5️⃣ Start training
                st.write("Training started...")
                model.train(
                    data=yaml_path,
                    epochs=epochs,
                    imgsz=imgsz,
                    resume=resume_training,
                    save_period=1,  # saves checkpoint every epoch
                    project="models",
                    name="retrained_model",
                    exist_ok=True
                )
                st.success("Training completed!")
        except Exception as e:
            st.error(f"Training failed: {str(e)}")
