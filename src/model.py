import torch
import torch.nn as nn
import timm

# ═══════════════════════════════════════════════════════════════
# SUPPORTED MODELS — change MODEL_NAME in train.py to switch
# ═══════════════════════════════════════════════════════════════
# Recommended timm model names for deepfake detection:
#   'efficientnet_b4'       — 19M params, our default, best balance
#   'efficientnet_b0'       — 5M params,  fastest, lower accuracy
#   'efficientnet_b7'       — 66M params, highest accuracy, needs ≥12GB VRAM
#   'tf_efficientnetv2_s'   — 22M params, EfficientNetV2, faster training
#   'tf_efficientnetv2_m'   — 54M params, even better accuracy
#   'swin_base_patch4_window7_224' — 88M params, Swin ViT, needs large data
#   'convnext_base'         — 89M params, ConvNeXt, modern CNN
#   'xception'              — 23M params, classic deepfake architecture
#   'resnet50'              — 25M params, reliable baseline
# ═══════════════════════════════════════════════════════════════

class DeepfakeClassifier(nn.Module):
    def __init__(self, model_name='efficientnet_b4', pretrained=True, num_classes=1, dropout_rate=0.4):
        """
        Deepfake Classification Model using TIMM.
        
        Args:
            model_name (str): Name of the timm architecture (see list above).
            pretrained (bool): Load ImageNet pre-trained weights.
            num_classes (int): Number of output units (1 for BCEWithLogitsLoss).
            dropout_rate (float): Dropout probability in the classification head.
                                  Increase to 0.5-0.6 for larger datasets to reduce overfitting.
                                  Decrease to 0.2-0.3 for smaller datasets.
        """
        super(DeepfakeClassifier, self).__init__()
        self.model_name = model_name
        
        # Load the pre-trained base model
        self.backbone = timm.create_model(model_name, pretrained=pretrained)
        
        # Extract features and replace the final classifier head
        # We find the number of in_features to the fully connected layer dynamically
        if hasattr(self.backbone, 'fc'):
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        elif hasattr(self.backbone, 'classifier'):
            in_features = self.backbone.classifier.in_features
            self.backbone.classifier = nn.Identity()
        elif hasattr(self.backbone, 'head'):
            in_features = self.backbone.head.in_features
            self.backbone.head = nn.Identity()
        else:
            raise ValueError("Unsupported architecture. Please map the classification head correctly.")
            
        self.in_features = in_features
        
        # Dropout for regularization — configurable via dropout_rate
        self.dropout = nn.Dropout(p=dropout_rate)
        
        # Binary Classification output (Probability of being Fake)
        self.classifier_head = nn.Linear(in_features, num_classes)
        
    def forward(self, x):
        # Extract features (Nx in_features)
        features = self.backbone(x)
        
        # Apply Dropout
        dropped = self.dropout(features)
        
        # Project to prediction classes
        logits = self.classifier_head(dropped)
        return logits
    
    def get_param_count(self):
        """Return total and trainable parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable
    
    def freeze_backbone(self, freeze=True):
        """
        Freeze or unfreeze the backbone for transfer learning.
        
        Strategy for large datasets:
          1. freeze_backbone(True)  — train only head for 2-3 epochs
          2. freeze_backbone(False) — then fine-tune everything for remaining epochs
        """
        for param in self.backbone.parameters():
            param.requires_grad = not freeze

def test_model_output():
    # Helper to test output dimensions
    dummy_input = torch.randn(8, 3, 224, 224) # Batch size 8, 3 channels, 224x224 resolution
    
    detector = DeepfakeClassifier('efficientnet_b4', pretrained=False)
    output = detector(dummy_input)
    
    total, trainable = detector.get_param_count()
    print(f"Model {detector.model_name} Output shape: {output.shape}")
    print(f"Parameters: {total:,} total  |  {trainable:,} trainable")
    print(f"Feature dim: {detector.in_features}")
    assert output.shape == (8, 1), "Output shape should be (BATCH_SIZE, 1) for BCEWithLogitsLoss."

if __name__ == '__main__':
    test_model_output()
