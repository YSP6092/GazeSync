import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import config

class CognitiveLoadLSTM(nn.Module):
    def __init__(
        self,
        input_size  = config.INPUT_FEATURES,
        hidden_size = config.HIDDEN_SIZE,
        num_layers  = config.NUM_LAYERS,
        num_classes = config.NUM_CLASSES,
        dropout     = config.DROPOUT
    ):
        """
        Two-layer LSTM for cognitive load classification.

        Architecture:
          Input  → (batch, seq_len, input_size)  i.e. (B, 30, 7)
          LSTM   → (batch, seq_len, hidden_size) i.e. (B, 30, 64)
          Take last timestep → (batch, hidden_size) i.e. (B, 64)
          Attention → weighted sum over all timesteps
          FC1    → (batch, 32)
          FC2    → (batch, num_classes) i.e. (B, 4)
          Output → class probabilities via softmax

        Args:
            input_size:  number of features per frame (7)
            hidden_size: LSTM hidden state size (64)
            num_layers:  number of stacked LSTM layers (2)
            num_classes: number of load levels (4)
            dropout:     dropout rate for regularisation (0.3)
        """
        super(CognitiveLoadLSTM, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        # ── Input normalisation ───────────────────────────────────
        # LayerNorm stabilises training by normalising
        # across the feature dimension each timestep
        self.input_norm = nn.LayerNorm(input_size)

        # ── LSTM layers ───────────────────────────────────────────
        self.lstm = nn.LSTM(
            input_size   = input_size,
            hidden_size  = hidden_size,
            num_layers   = num_layers,
            batch_first  = True,       # input shape: (batch, seq, feature)
            dropout      = dropout if num_layers > 1 else 0.0,
            bidirectional = False      # causal — only uses past frames
        )

        # ── Attention mechanism ───────────────────────────────────
        # Learns which timesteps in the window matter most
        # for the current cognitive load prediction
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )

        # ── Classifier head ───────────────────────────────────────
        self.dropout = nn.Dropout(dropout)

        self.fc1 = nn.Linear(hidden_size, 32)
        self.bn1 = nn.BatchNorm1d(32)
        self.fc2 = nn.Linear(32, num_classes)

    # ─── Attention ────────────────────────────────────────────────

    def apply_attention(self, lstm_out):
        """
        Apply soft attention over all timesteps.

        Instead of just taking the last LSTM output,
        attention learns to weight each of the 30 timesteps
        by how relevant they are to the current prediction.

        For example: a blink that happened 20 frames ago
        might be more diagnostic than the current frame.

        Args:
            lstm_out: tensor of shape (batch, seq_len, hidden_size)

        Returns:
            context: weighted sum tensor (batch, hidden_size)
            weights: attention weights (batch, seq_len) for visualisation
        """
        # Score each timestep
        scores = self.attention(lstm_out)          # (B, seq, 1)
        scores = scores.squeeze(-1)                # (B, seq)

        # Softmax to get weights that sum to 1
        weights = F.softmax(scores, dim=1)         # (B, seq)

        # Weighted sum over timesteps
        weights_expanded = weights.unsqueeze(-1)   # (B, seq, 1)
        context = torch.sum(
            lstm_out * weights_expanded, dim=1
        )                                          # (B, hidden)

        return context, weights

    # ─── Forward Pass ─────────────────────────────────────────────

    def forward(self, x):
        """
        Forward pass through the network.

        Args:
            x: input tensor of shape (batch, seq_len, input_size)
               i.e. (B, 30, 7)

        Returns:
            logits: raw class scores (batch, num_classes)
                    Pass through softmax for probabilities
        """
        # Step 1 — normalise input features
        x = self.input_norm(x)

        # Step 2 — initialise hidden state with zeros
        batch_size = x.size(0)
        h0 = torch.zeros(
            self.num_layers, batch_size, self.hidden_size
        ).to(x.device)
        c0 = torch.zeros(
            self.num_layers, batch_size, self.hidden_size
        ).to(x.device)

        # Step 3 — run through LSTM
        # lstm_out shape: (batch, seq_len, hidden_size)
        lstm_out, _ = self.lstm(x, (h0, c0))

        # Step 4 — apply attention
        context, attention_weights = self.apply_attention(lstm_out)

        # Step 5 — classifier head
        out = self.dropout(context)
        out = self.fc1(out)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)

        return out

    # ─── Inference Helpers ────────────────────────────────────────

    def predict(self, window_tensor):
        """
        Run inference on a single window tensor.

        Args:
            window_tensor: numpy array of shape (30, 7)
                           from FeatureFusion.get_window_tensor()

        Returns:
            dict with keys:
              class_id     — predicted class 0-3
              label        — string label e.g. "High"
              confidence   — confidence score 0.0-1.0
              probabilities — all 4 class probabilities
        """
        self.eval()

        with torch.no_grad():
            # Add batch dimension: (30, 7) → (1, 30, 7)
            tensor = torch.FloatTensor(window_tensor).unsqueeze(0)

            # Forward pass
            logits = self.forward(tensor)

            # Convert to probabilities
            probs = F.softmax(logits, dim=1).squeeze(0)

            # Get predicted class
            class_id = int(torch.argmax(probs).item())
            confidence = float(probs[class_id].item())

            return {
                "class_id":      class_id,
                "label":         config.LOAD_LABELS[class_id],
                "confidence":    confidence,
                "probabilities": probs.numpy().tolist()
            }

    def predict_smooth(self, window_tensor, history, smoothing=5):
        """
        Predict with temporal smoothing to prevent flickering.

        Takes a majority vote over the last `smoothing` predictions
        to produce a stable output.

        Args:
            window_tensor: numpy array (30, 7)
            history:       list of recent class_id predictions
            smoothing:     number of frames to smooth over

        Returns:
            same dict as predict() but with smoothed class_id
        """
        result = self.predict(window_tensor)
        history.append(result["class_id"])

        # Keep history bounded
        if len(history) > smoothing:
            history.pop(0)

        # Majority vote
        smoothed_class = int(
            np.bincount(history, minlength=config.NUM_CLASSES).argmax()
        )

        result["class_id"] = smoothed_class
        result["label"]    = config.LOAD_LABELS[smoothed_class]
        return result

    # ─── Model Info ───────────────────────────────────────────────

    def count_parameters(self):
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def save(self, path=None):
        """Save model weights to disk."""
        if path is None:
            path = os.path.join(config.MODEL_DIR, "cognitive_load_lstm.pth")
        torch.save(self.state_dict(), path)
        print(f"[LSTM] Model saved to {path}")

    def load(self, path=None):
        """Load model weights from disk."""
        if path is None:
            path = os.path.join(config.MODEL_DIR, "cognitive_load_lstm.pth")
        if not os.path.exists(path):
            print(f"[LSTM] No saved model found at {path}")
            print(f"[LSTM] Using randomly initialised weights.")
            return False
        self.load_state_dict(torch.load(path, map_location="cpu"))
        self.eval()
        print(f"[LSTM] Model loaded from {path}")
        return True


if __name__ == "__main__":
    print("[Test] Building LSTM model...")

    model = CognitiveLoadLSTM()
    print(f"[Test] Total parameters: {model.count_parameters():,}")
    print(f"[Test] Architecture:\n{model}")

    # Test with a random (30, 7) window tensor
    dummy_window = np.random.randn(
        config.SEQUENCE_LENGTH,
        config.INPUT_FEATURES
    ).astype(np.float32)

    print(f"\n[Test] Running inference on dummy window {dummy_window.shape}...")
    result = model.predict(dummy_window)

    print(f"[Test] Predicted class:   {result['class_id']}")
    print(f"[Test] Predicted label:   {result['label']}")
    print(f"[Test] Confidence:        {result['confidence']:.4f}")
    print(f"[Test] All probabilities: {[round(p,4) for p in result['probabilities']]}")

    # Test smoothed prediction
    history = []
    for i in range(10):
        dummy = np.random.randn(
            config.SEQUENCE_LENGTH,
            config.INPUT_FEATURES
        ).astype(np.float32)
        result = model.predict_smooth(dummy, history)

    print(f"\n[Test] Smoothed prediction: {result['label']} "
          f"(confidence: {result['confidence']:.4f})")
    print(f"[Test] Prediction history:  {history}")
    print("\n[Test] LSTM model working correctly.")