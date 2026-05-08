"""
Boltzmann (Softmax) Exploration Agent for Contextual Bandits

Selects actions with probability proportional to the exponentiated
estimated reward: P(a) = exp(theta_a^T v_t / tau) / sum_a' exp(...)

The temperature parameter tau controls exploration:
- High tau -> uniform (more exploration)
- Low tau -> greedy (more exploitation)
- tau -> 0: pure greedy
- tau -> inf: pure random
"""

import numpy as np


class BoltzmannAgent:
    """
    Boltzmann (softmax) exploration contextual bandit agent.

    Parameters:
        n_actions: number of actions (4: {0, 1, 2, 3})
        state_dim: dimension of state vector v_t (2: [1, l_t])
        tau: temperature parameter for exploration
        lambda_reg: regularization for ridge regression
    """

    def __init__(
        self,
        n_actions=4,
        state_dim=2,
        tau=5.0,
        lambda_reg=1.0,
        seed=None,
    ):
        self.n_actions = n_actions
        self.state_dim = state_dim
        self.tau = tau
        self.lambda_reg = lambda_reg

        self.rng = np.random.RandomState(seed)

        # Per-action ridge regression
        self.A = {}
        self.b = {}

        for a in range(n_actions):
            self.A[a] = lambda_reg * np.eye(state_dim)
            self.b[a] = np.zeros(state_dim)

    def select_action(self, v_t):
        """
        Select action using Boltzmann (softmax) exploration.

        P(a) = exp(theta_a^T v_t / tau) / Z
        where Z = sum_a' exp(theta_a'^T v_t / tau)

        Args:
            v_t: state vector [1, l_t] of shape (state_dim,)

        Returns:
            action: selected action (0, 1, 2, or 3)
        """
        values = np.zeros(self.n_actions)
        for a in range(self.n_actions):
            theta_a = np.linalg.solve(self.A[a], self.b[a])
            values[a] = theta_a @ v_t

        # Softmax with temperature
        # Subtract max for numerical stability
        scaled = values / self.tau
        scaled -= scaled.max()
        exp_values = np.exp(scaled)
        probs = exp_values / exp_values.sum()

        return self.rng.choice(self.n_actions, p=probs)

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
