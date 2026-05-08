"""
Generic LLM + Agent Wrapper

Wraps ANY contextual bandit agent with LLM-based action filtering.
This is the generalized version of llm_ts_agent.py that works with
TS, UCB, epsilon-greedy, Boltzmann, or any agent implementing:
    - select_action(v_t) -> action
    - update(v_t, action, reward)

The filtering logic (Section 3.1 of paper):
1. Agent proposes candidate action a_t
2. If a_t = 0 or no user preference: use a_t directly
3. If a_t > 0 AND user preference exists: query LLM
   - LLM says "not send": override to 0
   - LLM says "send": keep a_t
4. Update agent with (v_t, final_action, reward)
"""

from llm_judge import LLMJudge


class LLMAgentWrapper:
    """
    Generic LLM + Agent wrapper for action filtering.

    Args:
        agent: any contextual bandit agent with select_action/update interface
        agent_name: human-readable name for logging (e.g., "TS", "UCB")
        llm_kwargs: keyword arguments for LLMJudge
    """

    def __init__(self, agent, agent_name="Agent", llm_kwargs=None):
        llm_kwargs = llm_kwargs or {}
        self.agent = agent
        self.agent_name = agent_name
        self.llm_judge = LLMJudge(**llm_kwargs)

        # Tracking
        self.llm_calls = 0
        self.llm_overrides = 0

    def select_action(self, v_t, user_preference=None):
        """
        Select action using LLM+Agent method.

        Args:
            v_t: state vector for the base agent
            user_preference: text-based user preference (or None)

        Returns:
            action: final action after LLM filtering
            info: dict with candidate action, LLM decision, etc.
        """
        # Step 1: Agent proposes candidate action
        candidate_action = self.agent.select_action(v_t)

        info = {
            "candidate_action": candidate_action,
            "llm_called": False,
            "llm_decision": None,
            "llm_reason": None,
        }

        # Step 2: If candidate is "no message" or no preference, skip LLM
        if candidate_action == 0 or user_preference is None:
            return candidate_action, info

        # Step 3: Query LLM
        self.llm_calls += 1
        info["llm_called"] = True

        decision, reason = self.llm_judge.decide(user_preference)
        info["llm_decision"] = decision
        info["llm_reason"] = reason

        # Step 4: Apply LLM filter
        if decision == "not send":
            self.llm_overrides += 1
            return 0, info
        else:
            return candidate_action, info

    def update(self, v_t, action, reward):
        """Update the base agent's model with the executed action."""
        self.agent.update(v_t, action, reward)

    def reset(self):
        """Reset the agent for a new trial."""
        if hasattr(self.agent, 'reset'):
            self.agent.reset()
        self.llm_calls = 0
        self.llm_overrides = 0
