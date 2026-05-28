import torch

class SegmentionDataset(Dataset):
    def __init__(self, split):
        super().__init__()
        self.split = split
    
    def __len__(self):
        return len(self.split)
    
    def __getitem__(self, idx):
        pass