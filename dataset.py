import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class SkeletonDataset(Dataset):
    def __init__(self, data_dir="./model_ready_data"):
        self.data_dir = data_dir
        self.file_paths = []
        self.labels = []
        
        # 1. Map the 5 class folders to integers (0, 1, 2, 3, 4)
        self.classes = sorted(os.listdir(data_dir))
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        # 2. Gather all file paths and their corresponding labels
        for class_name in self.classes:
            class_path = os.path.join(data_dir, class_name)
            if not os.path.isdir(class_path): continue
            
            for file_name in os.listdir(class_path):
                if file_name.endswith('.npy'):
                    self.file_paths.append(os.path.join(class_path, file_name))
                    self.labels.append(self.class_to_idx[class_name])
                    
    def __len__(self):
        return len(self.file_paths)
        
    def __getitem__(self, idx):
        # 3. Load the numpy array (Shape: 150, 33, 3)
        data = np.load(self.file_paths[idx])
        
        # 4. Convert to PyTorch Tensor
        data_tensor = torch.tensor(data, dtype=torch.float32)
        
        # 5. Reshape for the ST-GCN
        # Current shape: (Frames, Nodes, Channels) -> (T, V, C)
        # ST-GCN expects: (Channels, Frames, Nodes) -> (C, T, V)
        # .permute() rearranges the dimensions: index 2 (C), index 0 (T), index 1 (V)
        data_tensor = data_tensor.permute(2, 0, 1)
        
        # 6. Get the label
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return data_tensor, label

if __name__ == "__main__":
    # Test the Dataset 
    dataset = SkeletonDataset()
    print(f"Total videos in dataset: {len(dataset)}")
    print(f"Classes mapped: {dataset.class_to_idx}")
    
    # Test the DataLoader (Groups videos into batches of 8)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)
    
    # Grab one single batch to inspect the final pipeline output
    data_batch, label_batch = next(iter(dataloader))
    print(f"\n✅ DataLoader successfully built!")
    print(f"Batch Data Shape: {data_batch.shape} # (Batch_Size, Channels, Frames, Nodes)")
    print(f"Batch Labels Shape: {label_batch.shape}")