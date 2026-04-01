import torch, torch.nn as nn, torch.utils.data as tud

class SimpleMeanEmb(nn.Module):
    def __init__(self, vocab_size, embedding_dim=256, num_classes=1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(embedding_dim, num_classes)

    def forward(self, input_ids, attention_mask):
        embedded = self.embedding(input_ids)
        mask = attention_mask.float().unsqueeze(-1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        pooled = (embedded * mask).sum(dim=1) / denom
        embedded = self.dropout(pooled)
        return self.fc(embedded)