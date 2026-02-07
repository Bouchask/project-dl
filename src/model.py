import torch
import torch.nn as nn

class HybridAnomalyDetector(nn.Module):
    def __init__(self, input_dim, latent_dim=8, dropout_rate=0.4):
        super(HybridAnomalyDetector, self).__init__()
        
        # Shared Encoder (4 layers with BatchNorm1d and LeakyReLU)
        self.encoder = nn.Sequential(
            nn.BatchNorm1d(input_dim),
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.01),
            nn.Dropout(dropout_rate),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.01),
            nn.Dropout(dropout_rate),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.01),
            nn.Dropout(dropout_rate),

            nn.Linear(64, latent_dim), # Bottleneck layer
            nn.BatchNorm1d(latent_dim),
            nn.LeakyReLU(0.01)
        )
        
        # Head 1: Reconstruction Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.01),
            nn.Dropout(dropout_rate),

            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.01),
            nn.Dropout(dropout_rate),

            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.01),
            nn.Dropout(dropout_rate),
            
            nn.Linear(256, input_dim),
            nn.Sigmoid() # Output activation for reconstruction with MinMaxScaler (0,1)
        )

        # Head 2: Anomaly Classifier (Deep MLP)
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 32), # From bottleneck
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.01),
            nn.Dropout(0.4), # Dropout for classifier

            nn.Linear(32, 16),
            nn.BatchNorm1d(16),
            nn.LeakyReLU(0.01),
            nn.Dropout(0.4),

            nn.Linear(16, 1), # Output a single logit for binary classification
        )

    def forward(self, x):
        latent_features = self.encoder(x)
        reconstruction = self.decoder(latent_features)
        classification_logits = self.classifier(latent_features)
        return reconstruction, classification_logits

if __name__ == "__main__":
    # Example usage for HybridAnomalyDetector
    input_dim = 79 # Example from preprocessed data's feature count
    latent_dim = 8 # Force latent_dim to 8
    dropout_rate = 0.4
    
    model = HybridAnomalyDetector(input_dim, latent_dim, dropout_rate).to("cpu") # Use cpu for example

    print(model)

    # Create a dummy input tensor
    dummy_input = torch.randn(10, input_dim) # 10 samples, input_dim features

    # Pass through the model
    reconstruction_output, classification_output = model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Reconstruction output shape: {reconstruction_output.shape}")
    print(f"Classification output shape: {classification_output.shape}")

    assert dummy_input.shape == reconstruction_output.shape, "Input and reconstruction output shapes must match!"
    assert classification_output.shape == torch.Size([10, 1]), "Classification output shape must be (batch_size, 1)!"
    print("HybridAnomalyDetector test passed!")