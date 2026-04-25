"""
PRLVS Policy Networks (paper-faithful)

Horizontal:
    π_h(a_h | s_t)
    V_h(s_t)

Vertical:
    π_v(a_v | s_t, a_h)
    V_v(s_t, a_h)

Paper:
- LSTM hidden = 256
- Separate horizontal / vertical policies
- Separate critics
- No extra conditioning trick assumed
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class HorizontalPolicy(nn.Module):
    """
    Horizontal policy:
    choose one anchor frame among K frames.
    """

    def __init__(self, input_dim=1024, hidden_dim=256):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )

        # per-frame logits
        self.actor = nn.Linear(hidden_dim, 1)

        # state value
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, state):
        """
        state: (K,1024) or (B,K,1024)
        """

        if state.dim() == 2:
            state = state.unsqueeze(0)

        lstm_out, (h_n, _) = self.lstm(state)

        # actor logits for each frame
        logits = self.actor(lstm_out).squeeze(-1)   # (B,K)
        probs = F.softmax(logits, dim=-1)

        # critic from final hidden state
        value = self.critic(h_n[-1])                # (B,1)

        return probs, value

    def get_action(self, state):
        probs, value = self.forward(state)

        dist = Categorical(probs)

        action = dist.sample()
        log_prob = dist.log_prob(action)

        return (
            action.item(),
            log_prob.squeeze(),
            value.squeeze(),
            probs.squeeze(0),
        )


class VerticalPolicy(nn.Module):
    """
    Vertical policy:
    choose movement direction for chosen anchor frame.

    Actions:
    0 = left markedly
    1 = right markedly
    2 = left marginally
    3 = right marginally
    """

    def __init__(self, input_dim=1024, hidden_dim=256):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )

        # 4 actions
        self.actor = nn.Linear(hidden_dim, 4)

        # value
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, state, a_h):
        """
        state: (K,1024)
        a_h: selected anchor index
        """

        if state.dim() == 2:
            state = state.unsqueeze(0)

        lstm_out, _ = self.lstm(state)

        # selected anchor hidden representation
        anchor_hidden = lstm_out[:, a_h, :]   # (B,256)

        logits = self.actor(anchor_hidden)
        probs = F.softmax(logits, dim=-1)

        value = self.critic(anchor_hidden)

        return probs, value

    def get_action(self, state, a_h):
        probs, value = self.forward(state, a_h)

        dist = Categorical(probs)

        action = dist.sample()
        log_prob = dist.log_prob(action)

        return (
            action.item(),
            log_prob.squeeze(),
            value.squeeze(),
            probs.squeeze(0),
        )