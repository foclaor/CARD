"""
多模态数据集
Multimodal Dataset with Image and Text
"""
import os
import json
from PIL import Image
import torch
from torch.utils.data import Dataset


class MultimodalProcessingDataset(Dataset):
    """
    多模态炮制数据集
    
    返回：
    - 图像
    - 文本描述（appearance_text + processing_text）
    - 炮制级别标签
    - 品种标签
    """
    def __init__(self, samples, metadata_path, transform=None, dataset_root='multimodal_dataset'):
        """
        Args:
            samples: 样本列表（来自cross_species_split）
            metadata_path: metadata.json路径
            transform: 图像变换
            dataset_root: 数据集根目录
        """
        self.samples = samples
        self.transform = transform
        self.dataset_root = dataset_root
        
        # 加载metadata
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata_list = json.load(f)
        
        # 构建id到metadata的映射
        self.metadata = {item['id']: item for item in metadata_list}
        
        print(f"Loaded {len(self.samples)} samples with metadata")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # 加载图像
        img_path = os.path.join(self.dataset_root, sample['image_path'])
        
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found: {img_path}")
        
        img = Image.open(img_path).convert('RGB')
        
        # 应用变换
        if self.transform:
            img = self.transform(img)
        
        # 获取文本描述
        sample_id = sample['id']
        meta = self.metadata.get(sample_id, {})
        
        # 组合文本：外观描述 + 炮制过程描述
        appearance = meta.get('appearance_text', '')
        processing = meta.get('processing_text', '')
        text = f"{appearance} {processing}".strip()
        
        # 如果没有文本，使用默认描述
        if not text:
            herb_name = sample.get('herb_name', '中药')
            processing_level = sample.get('processing_level', '炮制品')
            text = f"{herb_name}的{processing_level}"
        
        # 标签
        processing_label = sample['processing_label']
        species_label = sample['species_label']
        
        return img, text, processing_label, species_label


class EnhancedMultimodalDataset(MultimodalProcessingDataset):
    """
    增强版多模态数据集
    返回更多文本信息
    """
    def __init__(self, samples, metadata_path, transform=None, dataset_root='multimodal_dataset',
                 text_mode='appearance_processing'):
        """
        Args:
            text_mode: 文本模式
                - 'appearance_processing': 外观+炮制过程（默认）
                - 'all': 所有文本（外观+炮制+功效+性味）
                - 'effect': 功效文本
                - 'property': 性味文本
        """
        super().__init__(samples, metadata_path, transform, dataset_root)
        self.text_mode = text_mode
        print(f"Text mode: {text_mode}")
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # 加载图像
        img_path = os.path.join(self.dataset_root, sample['image_path'])
        img = Image.open(img_path).convert('RGB')
        
        if self.transform:
            img = self.transform(img)
        
        # 获取文本描述
        sample_id = sample['id']
        meta = self.metadata.get(sample_id, {})
        
        # 根据text_mode选择文本
        if self.text_mode == 'appearance_processing':
            text = f"{meta.get('appearance_text', '')} {meta.get('processing_text', '')}".strip()
        
        elif self.text_mode == 'all':
            text_parts = [
                meta.get('appearance_text', ''),
                meta.get('processing_text', ''),
                meta.get('effect_text', ''),
                meta.get('property_text', '')
            ]
            text = ' '.join([t for t in text_parts if t]).strip()
        
        elif self.text_mode == 'effect':
            text = meta.get('effect_text', '')
        
        elif self.text_mode == 'property':
            text = meta.get('property_text', '')
        
        else:
            text = f"{meta.get('appearance_text', '')} {meta.get('processing_text', '')}".strip()
        
        # 如果没有文本，使用默认描述
        if not text:
            herb_name = sample.get('herb_name', '中药')
            processing_level = sample.get('processing_level', '炮制品')
            text = f"{herb_name}的{processing_level}"
        
        # 标签
        processing_label = sample['processing_label']
        species_label = sample['species_label']
        
        return img, text, processing_label, species_label


def create_multimodal_dataloaders(fold, batch_size=16, num_workers=0, 
                                   splits_dir='multimodal_dataset/cross_species_splits_4class',
                                   metadata_path='multimodal_dataset/metadata.json',
                                   dataset_root='multimodal_dataset',
                                   text_mode='appearance_processing',
                                   strong_aug=True):
    """
    创建多模态数据加载器
    
    Args:
        fold: fold编号（0, 1, 2）
        batch_size: 批大小
        num_workers: 工作进程数
        splits_dir: 数据划分目录
        metadata_path: metadata路径
        dataset_root: 数据集根目录
        text_mode: 文本模式
        strong_aug: 是否使用强数据增强
    
    Returns:
        train_loader, val_loader, test_loader, split_info
    """
    from torchvision import transforms
    
    # 加载数据划分
    # 检查fold目录名（可能是fold_0或fold_0_4class）
    fold_dir = os.path.join(splits_dir, f'fold_{fold}')
    if not os.path.exists(fold_dir):
        fold_dir = os.path.join(splits_dir, f'fold_{fold}_4class')
    
    with open(os.path.join(fold_dir, 'train.json'), 'r', encoding='utf-8') as f:
        train_samples = json.load(f)
    
    with open(os.path.join(fold_dir, 'val.json'), 'r', encoding='utf-8') as f:
        val_samples = json.load(f)
    
    with open(os.path.join(fold_dir, 'test.json'), 'r', encoding='utf-8') as f:
        test_samples = json.load(f)
    
    with open(os.path.join(fold_dir, 'split_info.json'), 'r', encoding='utf-8') as f:
        split_info = json.load(f)
    
    # 数据变换
    if strong_aug:
        train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 创建数据集
    train_dataset = EnhancedMultimodalDataset(
        train_samples, metadata_path, train_transform, dataset_root, text_mode
    )
    val_dataset = EnhancedMultimodalDataset(
        val_samples, metadata_path, eval_transform, dataset_root, text_mode
    )
    test_dataset = EnhancedMultimodalDataset(
        test_samples, metadata_path, eval_transform, dataset_root, text_mode
    )
    
    # 创建数据加载器
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, drop_last=False
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers
    )
    
    print(f"\n{'='*80}")
    print(f"Multimodal DataLoaders Created (Fold {fold})")
    print(f"{'='*80}")
    print(f"Test species: {split_info['test_species']}")
    print(f"Train samples: {len(train_samples)}")
    print(f"Val samples: {len(val_samples)}")
    print(f"Test samples: {len(test_samples)}")
    print(f"Text mode: {text_mode}")
    print(f"{'='*80}\n")
    
    return train_loader, val_loader, test_loader, split_info


# ============================================================
# MultiModalDataset for ablation studies (old architecture)
# ============================================================
class MultiModalDataset(Dataset):
    """
    多模态数据集，兼容老版本消融实验脚本
    返回: (image_tensor, text_tensor, target_tensor)
    target_tensor: [processing_label, species_label]
    """
    LABEL_MAPPING = {
        '生品': 0,
        '不及': 1,
        '适中': 2,
        '太过': 3
    }

    # 默认3品种映射（向后兼容）
    SPECIES_MAPPING_3 = {
        '蒲黄': 0,
        '山楂': 1,
        '王不留行': 2
    }

    # 13品种映射
    SPECIES_MAPPING_13 = {
        '蒲黄': 0, '山楂': 1, '王不留行': 2, '党参': 3,
        '半夏': 4, '川芎': 5, '当归': 6, '甘草': 7,
        '白术': 8, '白芍': 9, '茯苓': 10, '黄芩': 11,
        '黄芪': 12
    }
    # 向后兼容别名
    SPECIES_MAPPING_12 = SPECIES_MAPPING_13

    def __init__(self, args, metadata_path=None, dataset_root=None):
        self.args = args
        self.imsize = getattr(args, 'imsize', 224)
        self.max_query_len = getattr(args, 'max_query_len', 77)
        self.dataset_root = dataset_root or 'multimodal_dataset'
        self.metadata_path = metadata_path or os.path.join(self.dataset_root, 'metadata.json')

        # 加载metadata
        with open(self.metadata_path, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)

        # 图像变换
        from torchvision import transforms
        self.transform = transforms.Compose([
            transforms.Resize((self.imsize, self.imsize)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # 加载CLIP tokenizer
        try:
            import clip
            self.clip_tokenizer = clip.tokenize
        except ImportError:
            self.clip_tokenizer = None

        # 构建data列表，兼容老脚本的格式
        self.data = []
        for item in self.metadata:
            herb_name = item.get('herb_name', '')
            processing_level = item.get('processing_level', '')
            class_id = item.get('class_id', 0)

            # 组合文本描述（只用品种名，不泄露炮制状态）
            # 注意：appearance_text和processing_text包含炮制状态信息，会导致数据泄露
            # 只使用品种名作为文本描述
            text = f"{herb_name}"

            # 构建属性列表 (兼容老脚本格式)
            attri = [
                ('herb', [herb_name]),
                ('process', [processing_level]),
                ('class_id', [str(class_id)]),
                ('appearance_text', [item.get('appearance_text', '')]),
                ('processing_text', [item.get('processing_text', '')])
            ]

            # 构建图片路径（兼容两种目录结构）
            raw_path = item.get('image_path', '')
            img_path = os.path.join(self.dataset_root, raw_path)
            # 如果原始路径不存在，尝试用品种/炮制状态/文件名的结构
            if not os.path.exists(img_path) and raw_path:
                filename = os.path.basename(raw_path)
                alt_path = os.path.join(self.dataset_root, herb_name, processing_level, filename)
                if os.path.exists(alt_path):
                    img_path = alt_path
            bbox = [0, 0, 1000, 1000]
            self.data.append((img_path, None, bbox, text, attri))

        # 属性映射
        self.label_mapping = self.LABEL_MAPPING
        # 自动检测品种映射
        species_in_data = set(item['herb_name'] for item in self.metadata)
        if len(species_in_data) > 3:
            self.species_mapping = self.SPECIES_MAPPING_13
            self.num_species = len(self.SPECIES_MAPPING_13)
        else:
            self.species_mapping = self.SPECIES_MAPPING_3
            self.num_species = 3

        print(f"MultiModalDataset loaded: {len(self.data)} samples")
        print(f"  Species: {list(self.species_mapping.keys())}")
        print(f"  Labels: {list(self.LABEL_MAPPING.keys())}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        img_path, _, bbox, phrase, attri = item

        # 加载图像
        try:
            img = Image.open(img_path).convert('RGB')
            img_tensor = self.transform(img)
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            img_tensor = torch.zeros(3, self.imsize, self.imsize)

        # 编码文本
        if self.clip_tokenizer is not None:
            try:
                text_tensor = self.clip_tokenizer(phrase, truncate=True)[0]
            except Exception:
                text_tensor = torch.zeros(self.max_query_len, dtype=torch.long)
        else:
            text_tensor = torch.zeros(self.max_query_len, dtype=torch.long)

        # 提取标签
        herb_name = None
        processing_level = None
        for key, value in attri:
            if key == 'herb':
                herb_name = value[0]
            elif key == 'process':
                processing_level = value[0]

        processing_label = self.label_mapping.get(processing_level, 0)
        species_label = self.species_mapping.get(herb_name, 0)

        target = torch.tensor([processing_label, species_label], dtype=torch.long)

        return img_tensor, text_tensor, target
