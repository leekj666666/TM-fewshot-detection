# Data Directory

Place your dataset here following the structure below.

## Directory Layout

```
data/
├── train/
│   ├── normal/          # 104 normal (defect-free) images
│   │   ├── image1.jpg
│   │   └── ...
│   └── defect/          # 60 defect images with YOLO-format labels
│       ├── image1.jpg
│       ├── image1.txt   # YOLO label: <class_id> <x_c> <y_c> <w> <h>
│       └── ...
└── test/
    └── image/           # Competition test images
        ├── test1.jpg
        └── ...
```

## After Augmentation

After running `scripts/augment_offline.py`, two additional directories are generated:

```
data/
├── processed_aug/       # Stage 1 training: ~6000 images (4800 synthetic + 1200 real)
│   ├── images/train/
│   └── labels/train/
└── processed_realonly/  # Stage 2 training: ~2160 images (real oversampled)
    ├── images/train/
    └── labels/train/
```

## Label Format

YOLO format (normalized 0-1):
```
<class_id> <x_center> <y_center> <width> <height>
```

6-class training labels (merged to 4 at inference):
```
0: collision
1: dirt
2: plain_particle_dent
3: plain_particle_particle
4: scratch_damage
5: scratch_mark
```

## Competition Test Sets

The `test/image/` directory should contain the competition-provided test images (.jpg).
