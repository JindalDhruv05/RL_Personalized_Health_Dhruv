"""
LLM-Teacher Reward Shaping Wrapper

An extension of the standard LLM+Agent approach where the LLM not only
filters dangerous actions but also teaches the RL agent by providing
negative reward feedback when it overrides an action.

Standard LLM+TS (paper method):
    1. TS proposes action a=2
    2. LLM says "not send" -> execute action 0
    3. Agent updates with (v_t, action=0, reward=0)
    4. Problem: TS never learns that a=2 was bad. Keeps proposing it.

LLM-Teacher (this extension):
    1. TS proposes action a=2
    2. LLM says "not send" -> execute action 0
    3. Agent updates with (v_t, action=2, reward=-penalty)  <-- REWARD SHAPING
    4. TS learns: "proposing a=2 when user is injured = bad"

This is a form of Learning from AI Feedback (RLAIF) / Policy Distillation,
where the LLM acts as a teacher that shapes the RL agent's reward function.

The penalty parameter controls the strength of the teaching signal:
    - Small penalty (e.g., -10): gentle guidance, slow learning
    - Large penalty (e.g., -200): strong signal, fast adaptation
    - Too large: may destabilize learning, agent becomes overly conservative
"""

from llm_judge import LLMJudge


class LLMTeacherWrapper:
    """
    LLM-Teacher Reward Shaping wrapper.

    When the LLM overrides an action, the agent receives a negative reward
    for its original (bad) action, teaching it to avoid proposing harmful
    actions in the future.

    Args:
        agent: any contextual bandit agent with select_action/update interface
        agent_name: human-readable name (e.g., "TS")
        penalty: negative reward given when LLM overrides (default: -100)
        llm_kwargs: keyword arguments for LLMJudge
    """

    def __init__(self, agent, agent_name="Agent", penalty=-100.0, llm_kwargs=None):
        llm_kwargs = llm_kwargs or {}
        self.agent = agent
        self.agent_name = agent_name
        self.penalty = penalty
        self.llm_judge = LLMJudge(**llm_kwargs)

        # Tracking for analysis
        self.llm_calls = 0
        self.llm_overrides = 0
        self.total_penalty_applied = 0.0
        self.override_history = []  # list of (timestep, candidate_action, penalty)

    def select_action(self, v_t, user_preference=None):
        """
        Select action using LLM-Teacher method.

        Returns:
            action: final action after LLM filtering (same as standard LLM+Agent)
            info: dict with candidate action, LLM decision, override flag, etc.
        """
        candidate_action = self.agent.select_action(v_t)

        info = {
            "candidate_action": candidate_action,
            "llm_called": False,
            "llm_decision": None,
            "llm_reason": None,
            "was_overridden": False,
            "penalty_applied": 0.0,
        }

        # No message proposed or no preference -> no LLM check needed
        if candidate_action == 0 or user_preference is None:
            return candidate_action, info

        # Query LLM
        self.llm_calls += 1
        info["llm_called"] = True

        decision, reason = self.llm_judge.decide(user_preference)
        info["llm_decision"] = decision
        info["llm_reason"] = reason

        if decision == "not send":
            self.llm_overrides += 1
            info["was_overridden"] = True
            info["penalty_applied"] = self.penalty
            info["overridden_action"] = candidate_action
            return 0, info  # Execute action 0 (no message)
        else:
            return candidate_action, info

    def update(self, v_t, action, reward, info=None):
        """
        Update the agent with reward shaping.

        If the LLM overrode the action:
            - Update with (v_t, ORIGINAL_bad_action, penalty)
            - This teaches the agent that proposing that action was wrong
        Otherwise:
            - Normal update with (v_t, action, reward)

        Args:
            v_t: state vector
            action: the action that was actually executed
            reward: the environment reward for the executed action
            info: the info dict from select_action (needed for override detection)
        """
        if info is not None and info.get("was_overridden", False):
            # REWARD SHAPING: Update with the BAD action and negative penalty
            bad_action = info["overridden_action"]
            self.agent.update(v_t, bad_action, self.penalty)
            self.total_penalty_applied += self.penalty
            self.override_history.append({
                "candidate": bad_action,
                "penalty": self.penalty,
            })
        else:
            # Normal update
            self.agent.update(v_t, action, reward)

    def reset(self):
        """Reset for a new trial."""
        if hasattr(self.agent, 'reset'):
            self.agent.reset()
        self.llm_calls = 0
        self.llm_overrides = 0
        self.total_penalty_applied = 0.0
        self.override_history = []
