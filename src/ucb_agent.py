"""
LinUCB Agent for Contextual Bandits

Implements the Linear Upper Confidence Bound algorithm.
Uses ridge regression per action with an exploration bonus proportional
to the uncertainty in the reward estimate.

Action selection: a = argmax( theta_a^T v_t + alpha * sqrt(v_t^T A_a^{-1} v_t) )

Reference: Chu et al., "Contextual Bandits with Linear Payoff Functions" (AISTATS 2011)
"""

import numpy as np


class LinUCBAgent:
    """
    Linear UCB contextual bandit agent.

    Parameters:
        n_actions: number of actions (4: {0, 1, 2, 3})
        state_dim: dimension of state vector v_t (2: [1, l_t])
        alpha: exploration parameter controlling UCB width
        lambda_reg: ridge regression regularization parameter
    """

    def __init__(
        self,
        n_actions=4,
        state_dim=2,
        alpha=1.0,
        lambda_reg=1.0,
        seed=None,
    ):
        self.n_actions = n_actions
        self.state_dim = state_dim
        self.alpha = alpha
        self.lambda_reg = lambda_reg

        self.rng = np.random.RandomState(seed)

        # Per-action design matrix A_a and response vector b_a
        # A_a = lambda * I + sum(v_t v_t^T) for selected action a
        # b_a = sum(r_t * v_t) for selected action a
        # theta_a = A_a^{-1} b_a
        self.A = {}
        self.b = {}

        for a in range(n_actions):
            self.A[a] = lambda_reg * np.eye(state_dim)
            self.b[a] = np.zeros(state_dim)

    def select_action(self, v_t):
        """
        Select action using LinUCB.

        For each action a:
            theta_a = A_a^{-1} b_a
            UCB_a = theta_a^T v_t + alpha * sqrt(v_t^T A_a^{-1} v_t)
        Choose action with largest UCB.

        Args:
            v_t: state vector [1, l_t] of shape (state_dim,)

        Returns:
            action: selected action (0, 1, 2, or 3)
        """
        best_action = 0
        best_ucb = -np.inf

        for a in range(self.n_actions):
            A_inv = np.linalg.inv(self.A[a])
            theta_a = A_inv @ self.b[a]

            # Expected reward
            mean_reward = theta_a @ v_t

            # Exploration bonus: alpha * sqrt(v_t^T A_a^{-1} v_t)
            exploration = self.alpha * np.sqrt(v_t @ A_inv @ v_t)

            ucb = mean_reward + exploration

            if ucb > best_ucb:
                best_ucb = ucb
                best_action = a

        return best_action

    def update(self, v_t, action, reward):
        """
        Update the design matrix and response vector for the selected action.

        A_a <- A_a + v_t v_t^T
        b_a <- b_a + r_t * v_t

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
