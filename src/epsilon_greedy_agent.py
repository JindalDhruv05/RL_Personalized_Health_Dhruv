"""
Epsilon-Greedy Agent for Contextual Bandits

Implements the epsilon-greedy algorithm with online least-squares
reward estimation. With probability epsilon, selects a random action;
otherwise, selects the action with the highest estimated reward.

Supports both fixed epsilon and decaying epsilon (epsilon_t = epsilon_0 / sqrt(t)).
"""

import numpy as np


class EpsilonGreedyAgent:
    """
    Epsilon-greedy contextual bandit agent with linear reward model.

    Parameters:
        n_actions: number of actions (4: {0, 1, 2, 3})
        state_dim: dimension of state vector v_t (2: [1, l_t])
        epsilon: exploration rate (probability of random action)
        decay: if True, use decaying epsilon: eps_t = epsilon / sqrt(t)
        lambda_reg: regularization for ridge regression
    """

    def __init__(
        self,
        n_actions=4,
        state_dim=2,
        epsilon=0.1,
        decay=False,
        lambda_reg=1.0,
        seed=None,
    ):
        self.n_actions = n_actions
        self.state_dim = state_dim
        self.epsilon_0 = epsilon
        self.decay = decay
        self.lambda_reg = lambda_reg

        self.rng = np.random.RandomState(seed)

        # Per-action ridge regression (same as LinUCB but without exploration bonus)
        self.A = {}
        self.b = {}

        for a in range(n_actions):
            self.A[a] = lambda_reg * np.eye(state_dim)
            self.b[a] = np.zeros(state_dim)

        self.t = 0  # time step counter for decay

    def _get_epsilon(self):
        """Get current epsilon value (possibly decayed)."""
        if self.decay and self.t > 0:
            return self.epsilon_0 / np.sqrt(self.t)
        return self.epsilon_0

    def select_action(self, v_t):
        """
        Select action using epsilon-greedy.

        With probability epsilon: random action
        Otherwise: argmax of estimated reward theta_a^T v_t

        Args:
            v_t: state vector [1, l_t] of shape (state_dim,)

        Returns:
            action: selected action (0, 1, 2, or 3)
        """
        self.t += 1
        epsilon = self._get_epsilon()

        # Explore: random action
        if self.rng.random() < epsilon:
            return self.rng.randint(0, self.n_actions)

        # Exploit: greedy action
        best_action = 0
        best_value = -np.inf

        for a in range(self.n_actions):
            theta_a = np.linalg.solve(self.A[a], self.b[a])
            value = theta_a @ v_t

            if value > best_value:
                best_value = value
                best_action = a

        return best_action

    def update(self, v_t, action, reward):
        """
        Update ridge regression for the selected action.

        Args:
            v_t: state vector used at decision time
            action: the action that was taken
            reward: observed reward r_t
        """
        a = action
        self.A[a] = self.A[a] + np.outer(v_t, v_t)
        self.b[a] = self.b[a] + reward * v_t

    def reset(self):
        """Reset the agent for a new trial."""
        for a in range(self.n_actions):
            self.A[a] = self.lambda_reg * np.eye(self.state_dim)
            self.b[a] = np.zeros(self.state_dim)
        self.t = 0
