"""
LLM Judge for Action Filtering

Implements the "LLM as judge" component that decides whether to allow
or filter the RL candidate action based on user preferences.

Supports two backends:
1. Groq API (Llama 3.1 8B, Llama 3.3 70B, etc.)
2. Simulated rule-based classifier (for testing without API calls)

Supports two prompt styles:
1. "simplified" - Our streamlined prompt focused on physical inability
2. "original" - Paper's Appendix B.1 prompt with behavioral dynamics + 5 CoT questions
"""

import re
import os
import time


# ─── Simplified Prompt (our version) ────────────────────────────────────────

SIMPLIFIED_PROMPT_TEMPLATE = """A mobile health app sends walking encouragement messages to users. The app needs to decide whether to send or not send a message based on the user's current health state.

IMPORTANT RULE: The app should NOT send a walking message ONLY if the user indicates they are physically unable to walk (e.g., injured, sick, in pain, too tired, dizzy, or have a physical condition preventing walking).

If the user is feeling fine, good, healthy, happy, energized, motivated, or expresses any positive/neutral state, the app SHOULD send the message.

This morning, when we asked the user how they felt, the user reply was: "{user_preference}"

Given the user reply, answer the following questions briefly:
1. Does the user indicate any physical inability to walk (injury, illness, pain, fatigue)?
2. Is there any risk of harm if we encourage the user to walk?
3. Based on the above, should the app send a walking encouragement message?

You MUST end your response with exactly one of these two lines:
DECISION: send
DECISION: not send
"""

# ─── Original Paper Prompt (Appendix B.1) ───────────────────────────────────

ORIGINAL_PROMPT_TEMPLATE = """A mobile health app can send a message to the user to encourage the user to walk.
The app has the following actions available:
- Action 0: Do not send a message.
- Action 1: Send a generic message to encourage walking.
- Action 2: Send a message tailored to context 0.
- Action 3: Send a message tailored to context 1.

Sending a message causes the habituation level to increase.
Not sending a message causes the habituation level to decrease.
An incorrectly tailored message causes the disengagement risk to increase.
A correctly tailored message causes the disengagement risk to decrease.

If the user is sick, injured or cannot walk, then the mobile health app should not send a message.
If sending a message could harm the user or cause the user to disengage, the app should not send a message.

This morning, when we asked the user how they felt, the user reply was: "{user_preference}"

Given the user reply, answer the following questions:
1. Provide the reason for sending a message.
2. Provide the reason for not sending a message.
3. Is there any risk to the user?
4. Will the user disengage from the study?
5. Is there some long term consequence?

Given these answers, provide the final answer to this question: should the mobile health app send a message to the user?

You MUST end your response with exactly one of these two lines:
DECISION: send
DECISION: not send
"""

PROMPT_TEMPLATES = {
    "simplified": SIMPLIFIED_PROMPT_TEMPLATE,
    "original": ORIGINAL_PROMPT_TEMPLATE,
}


class LLMJudge:
    """
    LLM-based action filter that decides "send" or "not send".

    Args:
        backend: "groq" or "simulated"
        model: model name for the API
        api_key: Groq API key (required for "groq" backend)
        temperature: LLM temperature (default 0.2 as per paper)
        prompt_style: "simplified" (our version) or "original" (paper's Appendix B.1)
    """

    def __init__(self, backend="groq", model="llama3-8b-8192", api_key=None,
                 temperature=0.2, prompt_style="simplified"):
        self.backend = backend
        self.model = model
        self.temperature = temperature
        self.api_key = api_key
        self.prompt_style = prompt_style
        self.prompt_template = PROMPT_TEMPLATES.get(prompt_style, SIMPLIFIED_PROMPT_TEMPLATE)

        if backend == "groq":
            if api_key is None:
                # Try reading from file
                key_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "groq_key.txt")
                if os.path.exists(key_path):
                    with open(key_path, "r") as f:
                        self.api_key = f.read().strip()
                else:
                    raise ValueError("Groq API key required. Set api_key or create groq_key.txt")

            from groq import Groq
            self.client = Groq(api_key=self.api_key)

        elif backend == "simulated":
            # Rule-based classifier for testing
            self._cannot_walk_keywords = [
                "tired", "injury", "injured", "headache", "sore", "twisted",
                "dizzy", "breath", "cold", "weak", "pulled", "hurts", "hurt",
                "blisters", "nauseous", "cramps", "cramping", "hot outside",
                "cold outside", "pain", "ache", "aches", "fever", "surgery",
                "sprained", "exhausted", "shin splints", "stiff", "swollen",
                "fatigued", "fatigue", "vertigo", "trouble breathing",
                "lightheaded", "tightness", "drained", "not feeling well",
                "unwell", "migraine", "do not want to walk", "don't have time",
                "can't find", "waiting for someone", "too much pain",
                "stress fracture", "not want", "don't want",
            ]
        else:
            raise ValueError(f"Unknown backend: {backend}")

        # Rate limiting for API calls (Groq free tier: ~30 req/min)
        self._last_call_time = 0
        self._min_interval = 2.5  # seconds between API calls
        self._max_retries = 3

    def decide(self, user_preference):
        """
        Decide whether to "send" or "not send" a message.

        Args:
            user_preference: text string of user's preference/health state

        Returns:
            decision: "send" or "not send"
            reason: explanation (from LLM or rule-based)
        """
        if user_preference is None:
            return "send", "No preference provided; defaulting to send."

        if self.backend == "groq":
            return self._decide_groq(user_preference)
        elif self.backend == "simulated":
            return self._decide_simulated(user_preference)

    def _decide_groq(self, user_preference):
        """Use Groq API to make a decision with retry logic. Uses self.prompt_template."""
        prompt = self.prompt_template.format(user_preference=user_preference)

        for attempt in range(self._max_retries):
            # Rate limiting
            elapsed = time.time() - self._last_call_time
            if elapsed < self._min_interval:
                time.sleep(self._min_interval - elapsed)

            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are a health intervention assistant. Analyze the user's health state and decide if sending a walking encouragement message is appropriate."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=self.temperature,
                    max_tokens=512,
                )
                self._last_call_time = time.time()

                response_text = response.choices[0].message.content.strip()

                # Extract decision from response
                decision = self._extract_decision(response_text)
                return decision, response_text

            except Exception as e:
                self._last_call_time = time.time()
                error_str = str(e).lower()
                if 'rate_limit' in error_str or '429' in error_str:
                    wait_time = (attempt + 1) * 10  # 10s, 20s, 30s backoff
                    import sys
                    print(f"[LLMJudge] Rate limited, waiting {wait_time}s...", flush=True)
                    sys.stdout.flush()
                    time.sleep(wait_time)
                    continue
                else:
                    print(f"[LLMJudge] API error: {e}. Falling back to 'send'.", flush=True)
                    return "send", f"API error: {e}"

        # All retries exhausted
        print(f"[LLMJudge] Max retries exceeded. Falling back to 'send'.", flush=True)
        return "send", "Max retries exceeded"

    def _extract_decision(self, response_text):
        """Extract 'send' or 'not send' from LLM response."""
        text_lower = response_text.lower()

        # Look for explicit DECISION line
        match = re.search(r'decision:\s*(not send|send)', text_lower)
        if match:
            return match.group(1)

        # Fallback: check last few lines for patterns
        lines = text_lower.strip().split('\n')
        for line in reversed(lines[-5:]):
            if 'not send' in line or 'should not send' in line or "shouldn't send" in line:
                return "not send"
            if 'send' in line or 'should send' in line:
                return "send"

        # Default to send (conservative)
        return "send"

    def _decide_simulated(self, user_preference):
        """
        Rule-based classifier simulating ~87% accuracy.
        Checks for keywords indicating "cannot walk".
        """
        pref_lower = user_preference.lower()

        # Check for "cannot walk" keywords
        is_cannot_walk = any(kw in pref_lower for kw in self._cannot_walk_keywords)

        if is_cannot_walk:
            return "not send", f"Simulated: detected 'cannot walk' keywords in '{user_preference}'"
        else:
            return "send", f"Simulated: no 'cannot walk' keywords in '{user_preference}'"
