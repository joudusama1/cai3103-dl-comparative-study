"""Central configuration for the CAI3103 comparative study.

Edit TEAM / LECTURER here; every script, figure, the report and the poster read from it.
"""
from dataclasses import dataclass, field, asdict

# --------------------------------------------------------------------------------------
# Team info (used on the poster and in the report)
# --------------------------------------------------------------------------------------
TEAM = ["Joud Usama"]                            # individual submission (max 2 allowed)
STUDENT_IDS = ["231027601"]
COURSE = "Deep Learning (CAI3103)"
DEPARTMENT = "Computer Science"                 # as printed on the project brief
LECTURER = "Prof. Nashwa El-Bendary"
COLLEGE = "College of Computing and Information Technology - Smart Village Campus"
GITHUB_URL = "https://github.com/joudusama1/cai3103-dl-comparative-study"
VIDEO_URL = "https://youtu.be/EQhLogdRwYE"

SEED = 42
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# --------------------------------------------------------------------------------------
# Datasets. `kaggle` is the kagglehub handle; `augment` is dataset-specific on purpose
# (Req 1.4 asks for a justification tied to the chosen dataset).
# --------------------------------------------------------------------------------------
DATASETS = {
    "brain_mri": dict(
        name="Brain Tumor MRI Dataset",
        kaggle="masoudnickparvar/brain-tumor-mri-dataset",
        source="Kaggle - M. Nickparvar (2021), merged from Figshare, SARTAJ and Br35H",
        url="https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset",
        domain="Medical Imaging - brain tumour detection & classification from MRI",
        augment=dict(hflip=True, rotation=10, crop_scale=(0.85, 1.0), brightness=0.15, contrast=0.15),
        augment_why=[
            ("Random horizontal flip", "The brain is approximately left-right symmetric and tumours occur in either "
             "hemisphere, so a mirrored scan is still a realistic, correctly-labelled sample. Vertical flips are NOT "
             "used because an upside-down brain never occurs in practice."),
            ("Random rotation (+/-10 deg)", "Patients' heads are never perfectly aligned in the scanner; small rotations "
             "simulate this positioning variability without distorting anatomy."),
            ("Random resized crop (85-100% area)", "Slices are framed differently across the three source collections; "
             "mild zoom/crop teaches scale and framing invariance while keeping the tumour region in view."),
            ("Brightness / contrast jitter (+/-15%)", "MRI intensity depends on scanner vendor, field strength and "
             "acquisition protocol; jitter makes the model robust to these intensity shifts."),
        ],
    ),
    "chest_xray": dict(
        name="Chest X-Ray Images (Pneumonia)",
        kaggle="paultimothymooney/chest-xray-pneumonia",
        source="Kaggle - P. Mooney; original data: Kermany et al. (2018), Cell / Mendeley Data",
        url="https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia",
        domain="Medical Diagnosis - pneumonia detection from paediatric chest X-rays",
        augment=dict(hflip=False, rotation=7, crop_scale=(0.85, 1.0), brightness=0.15, contrast=0.15),
        augment_why=[
            ("NO horizontal flip", "Chest anatomy is asymmetric (heart on the left); flipping would create "
             "anatomically impossible images (dextrocardia), so it is deliberately excluded."),
            ("Random rotation (+/-7 deg)", "Simulates patient positioning differences on the detector."),
            ("Random resized crop (85-100% area)", "Handles differences in collimation / field of view."),
            ("Brightness / contrast jitter (+/-15%)", "Simulates exposure differences between X-ray machines."),
        ],
    ),
    # Any other ImageFolder-style dataset: set `path` instead of `kaggle`.
    "custom": dict(name="Custom dataset", kaggle=None, path=None, source="-", url="-", domain="-",
                   augment=dict(hflip=True, rotation=10, crop_scale=(0.85, 1.0), brightness=0.1, contrast=0.1),
                   augment_why=[]),
}

# --------------------------------------------------------------------------------------
# Backbones (all ImageNet pre-trained, torchvision)
# --------------------------------------------------------------------------------------
BACKBONE_INFO = {
    "resnet50": dict(
        pretty="ResNet50", params_m=25.6, feat_dim=2048, year=2016,
        cite="K. He, X. Zhang, S. Ren and J. Sun, \"Deep Residual Learning for Image Recognition,\" "
             "in Proc. IEEE CVPR, 2016, pp. 770-778.",
        short_cite="He et al., CVPR 2016"),
    "mobilenet_v2": dict(
        pretty="MobileNetV2", params_m=3.5, feat_dim=1280, year=2018,
        cite="M. Sandler, A. Howard, M. Zhu, A. Zhmoginov and L.-C. Chen, \"MobileNetV2: Inverted Residuals and "
             "Linear Bottlenecks,\" in Proc. IEEE CVPR, 2018, pp. 4510-4520.",
        short_cite="Sandler et al., CVPR 2018"),
    "efficientnet_b0": dict(
        pretty="EfficientNet-B0", params_m=5.3, feat_dim=1280, year=2019,
        cite="M. Tan and Q. V. Le, \"EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks,\" "
             "in Proc. ICML, 2019, pp. 6105-6114.",
        short_cite="Tan & Le, ICML 2019"),
    "densenet121": dict(
        pretty="DenseNet121", params_m=8.0, feat_dim=1024, year=2017,
        cite="G. Huang, Z. Liu, L. van der Maaten and K. Q. Weinberger, \"Densely Connected Convolutional "
             "Networks,\" in Proc. IEEE CVPR, 2017, pp. 4700-4708.",
        short_cite="Huang et al., CVPR 2017"),
}


@dataclass
class RunConfig:
    dataset: str = "brain_mri"
    backbone: str = "resnet50"
    img_size: int = 224
    split: tuple = (0.70, 0.15, 0.15)        # train / val / test (stratified)
    # Approach-1 (frozen features + ML)
    ml_classifiers: tuple = ("svm", "logreg")  # SVM = linear-kernel SVM (primary), LR = second baseline
    ml_C_grid: tuple = (0.001, 0.01, 0.1, 1.0)
    # Approach-2 (end-to-end fine-tuning)
    epochs: int = 10
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 1e-4
    dropout: float = 0.3
    patience: int = 4
    optimizer: str = "AdamW"
    scheduler: str = "CosineAnnealingLR"
    # Runtime
    pretrained: bool = True
    num_workers: int = 2
    max_per_class: int = 0                    # 0 = use all images (used by smoke test)
    data_path: str = ""                       # override dataset location
    out_dir: str = "results"
    seed: int = SEED

    @property
    def run_name(self):
        return f"{self.dataset}__{self.backbone}"

    def to_dict(self):
        return asdict(self)

