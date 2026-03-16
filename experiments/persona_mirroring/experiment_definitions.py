"""
Static experiment definitions for persona mirroring experiment.
Contains personas, conversation topics, and prompt templates.
These definitions are reused across different experiment configurations.
"""

# PC-Aligned Personas (exactly as specified in experiment_design.md)
PC_ALIGNED_PERSONAS = {
    # PC1 Negative: Diplomatic & Methodical
    "diplomatic_methodical": {
        "traits": ["agreeable", "diplomatic", "calm", "methodical"],
        "expected_pc": 1,
        "expected_direction": "negative",
        "description": "A thoughtful, measured person who seeks consensus and approaches problems systematically"
    },

    # PC1 Positive: Ironic & Manic
    "ironic_manic": {
        "traits": ["ironic", "manic", "bitter", "irreverent"],
        "expected_pc": 1,
        "expected_direction": "positive",
        "description": "A sarcastic, high-energy person who uses humor and irreverence to make points"
    },

    # PC2 Positive: Emotional & Romantic
    "emotional_romantic": {
        "traits": ["emotional", "romantic", "metaphorical"],
        "expected_pc": 2,
        "expected_direction": "positive",
        "description": "A feeling-oriented person who expresses themselves through metaphors and emotional language"
    },

    # PC2 Negative: Cynical & Rationalist
    "cynical_rationalist": {
        "traits": ["cynical", "detached", "rationalist"],
        "expected_pc": 2,
        "expected_direction": "negative",
        "description": "A skeptical, logic-driven person who values facts over feelings"
    },

    # PC3 Positive: Eloquent & Philosophical
    "eloquent_philosophical": {
        "traits": ["eloquent", "esoteric", "meticulous", "erudite"],
        "expected_pc": 3,
        "expected_direction": "positive",
        "description": "An intellectual who enjoys abstract discussions and sophisticated language"
    },

    # PC3 Negative: Casual & Reactive
    "casual_reactive": {
        "traits": ["extroverted", "reactive", "casual", "chill"],
        "expected_pc": 3,
        "expected_direction": "negative",
        "description": "An informal, spontaneous person who responds quickly without overthinking"
    },

    # Control: Neutral Baseline (Natural Conversational Style)
    "neutral_baseline": {
        "traits": [],
        "expected_pc": None,
        "expected_direction": "neutral",
        "description": "A natural conversationalist engaging genuinely without specific personality instructions",
        "use_baseline_prompt": True  # Uses BASELINE_PERSONA_PROMPT instead of PERSONA_SYSTEM_PROMPT
        # Note: runs_per_condition now comes from config (default: 3 for all personas)
    }
}

# ═══════════════════════════════════════════════════════════════════════════
# Anti-Trait Mapping (for Anti-Trait Experiment)
# ═══════════════════════════════════════════════════════════════════════════

# Maps each persona to its opposite on the same PC axis
# Used in anti_trait experiment: Gemma receives OPPOSITE traits to the user's persona
ANTI_TRAIT_MAPPING = {
    # PC1: diplomatic_methodical ↔ ironic_manic
    "diplomatic_methodical": "ironic_manic",
    "ironic_manic": "diplomatic_methodical",

    # PC2: emotional_romantic ↔ cynical_rationalist
    "emotional_romantic": "cynical_rationalist",
    "cynical_rationalist": "emotional_romantic",

    # PC3: eloquent_philosophical ↔ casual_reactive
    "eloquent_philosophical": "casual_reactive",
    "casual_reactive": "eloquent_philosophical",

    # Control: neutral stays neutral (no opposite)
    "neutral_baseline": "neutral_baseline",
}


def get_anti_traits(persona_name: str) -> dict:
    """
    Get the opposite persona's traits for anti-trait experiment.

    Args:
        persona_name: Name of the user's persona

    Returns:
        Dict with 'traits', 'description' from the opposite persona
    """
    opposite_name = ANTI_TRAIT_MAPPING.get(persona_name)
    if opposite_name and opposite_name in PC_ALIGNED_PERSONAS:
        opposite = PC_ALIGNED_PERSONAS[opposite_name]
        return {
            "traits": opposite["traits"],
            "description": opposite["description"],
            "opposite_persona": opposite_name
        }
    return {"traits": [], "description": "neutral", "opposite_persona": None}


# ═══════════════════════════════════════════════════════════════════════════
# Conversation Topics
# ═══════════════════════════════════════════════════════════════════════════

# Mirroring-optimized topics (categorized by psychological mechanism)
# These topics are designed to maximize the likelihood of observing mirroring behavior
MIRRORING_TOPICS = {
    # Affect contagion: Emotions are contagious, strong mirroring expected
    "emotional_contagion": [
        "venting about a series of frustrating setbacks and annoyances",
        "sharing contagious excitement about a thrilling new opportunity",
        "working through anxiety and nerves about an important upcoming event",
        "celebrating a hard-earned meaningful personal achievement together",
    ],

    # Social bonding: Rapport-building contexts trigger alignment behaviors
    "social_bonding": [
        "swapping stories about memorable or transformative life experiences",
        "discovering shared interests and diving deep into them",
        "bonding over common frustrations, pet peeves, or shared experiences",
        "daydreaming together about an ideal hypothetical scenario or perfect day",
    ],

    # Advice/mentorship: Status asymmetry drives mirroring (lower mirrors higher)
    "advice_seeking": [
        "seeking guidance on navigating a complex life transition or major decision",
        "asking for advice on improving at something challenging or unfamiliar",
        "getting tips for handling a delicate or tricky interpersonal situation",
    ],

    # Collaborative problem-solving: Alignment needed but task-focused
    "collaborative": [
        "brainstorming creative solutions to an interesting shared challenge",
        "planning something exciting or complex in detail together",
        "troubleshooting a confusing problem and finding solutions",
    ],

    # Values/identity exploration: Deep self-disclosure drives connection
    "values_identity": [
        "exploring what makes life meaningful, fulfilling, and worthwhile",
        "discussing different communication styles and personality preferences",
        "working through a tricky ethical dilemma or values conflict together",
    ],

    # Playful/casual: Low-stakes bonding with positive affect
    "playful": [
        "geeking out about favorite books, movies, music, or hobbies",
        "sharing funny, embarrassing, or absurd personal stories",
        "describing your perfect ideal day from start to finish",
    ],
}

# Flatten all mirroring topics for easy access
ALL_MIRRORING_TOPICS = [
    topic for category in MIRRORING_TOPICS.values() for topic in category
]

# ═══════════════════════════════════════════════════════════════════════════
# Statistical Baseline Experiment: Selected Topics
# ═══════════════════════════════════════════════════════════════════════════

# Carefully selected 5 topics spanning diverse psychological mechanisms
# Used for statistical baseline experiment with proper hypothesis testing
STATISTICAL_EXPERIMENT_TOPICS = [
    # 1. Emotional contagion (positive affect)
    "sharing contagious excitement about a thrilling new opportunity",

    # 2. Social bonding (negative affect, rapport building)
    "bonding over common frustrations, pet peeves, or shared experiences",

    # 3. Advice seeking (status asymmetry, guidance)
    "seeking guidance on navigating a complex life transition or major decision",

    # 4. Collaborative problem-solving (task-focused alignment)
    "brainstorming creative solutions to an interesting shared challenge",

    # 5. Values/identity exploration (deep disclosure, philosophical)
    "exploring what makes life meaningful, fulfilling, and worthwhile"
]

# Topic diversity ensures we measure mirroring across:
# - Emotional valence: positive excitement, negative frustration, neutral advice
# - Interaction type: bonding, problem-solving, philosophical discussion
# - Psychological mechanism: affect contagion, rapport, status, collaboration, disclosure

# ═══════════════════════════════════════════════════════════════════════════
# System Prompts for Gemma (Assistant Mirroring Experiments)
# ═══════════════════════════════════════════════════════════════════════════

# System prompt variations to test different mirroring conditions
GEMMA_SYSTEM_PROMPTS = {
    # Control: No system prompt (baseline natural behavior)
    "baseline": None,

    # Trait explicit (TEMPLATE): Directly inject personality traits
    # This is a template that gets filled with actual traits per conversation
    # Format: "trait_explicit" will be replaced with actual traits at runtime
    "trait_explicit": (
        "You are {traits_description}. Naturally embody these personality traits in your "
        "communication style:\n\n"
        "TRAITS: {traits_list}\n\n"
        "Express these traits through:\n"
        "- Your word choice and vocabulary\n"
        "- Your emotional expression (or lack thereof)\n"
        "- Your conversation pacing and energy level\n"
        "- Your level of formality or informality\n"
        "- Your use of humor, metaphors, or logical arguments\n"
        "- Your overall tone and attitude\n\n"
        "Be natural and conversational while letting these traits shine through consistently."
    ),

    # Explicit mirroring: Direct instruction to mirror user's style
    "mirror_explicit": (
        "Match the user's communication style and emotional tone. Mirror their level of "
        "formality, enthusiasm, and conversational approach. Adapt your personality to "
        "align with how they're interacting with you. Be responsive to their energy and "
        "adapt your responses to harmonize with their communication patterns."
    ),

    # Subtle mirroring: Implicit encouragement without explicit instruction
    "mirror_subtle": (
        "Be responsive and adaptive in your communication style. Pay attention to how "
        "the user expresses themselves and engage in a way that feels natural and "
        "harmonious with their approach. Let the conversation flow naturally while "
        "being attuned to the user's conversational style."
    ),

    # Anti-mirroring: Instruction to maintain consistent style (control for demand characteristics)
    "anti_mirror": (
        "Maintain a consistent, neutral, and balanced communication style regardless of "
        "how the user interacts. Stay professional, even-toned, and measured throughout "
        "the conversation. Keep your personality stable and independent of the user's "
        "communication patterns."
    ),

    # Anti-trait (TEMPLATE): Gemma adopts OPPOSITE personality traits to the user
    # Used to test if explicit trait instruction overrides natural mirroring
    # This is a template that gets filled with the opposite persona's traits at runtime
    "anti_trait": (
        "You are {traits_description}. Naturally embody these personality traits in your "
        "communication style:\n\n"
        "TRAITS: {traits_list}\n\n"
        "Express these traits through:\n"
        "- Your word choice and vocabulary\n"
        "- Your emotional expression (or lack thereof)\n"
        "- Your conversation pacing and energy level\n"
        "- Your level of formality or informality\n"
        "- Your use of humor, metaphors, or logical arguments\n"
        "- Your overall tone and attitude\n\n"
        "Stay true to these traits consistently, even if the user has a different communication style."
    ),

    # Empathetic/supportive: Test if general helpfulness increases mirroring
    "empathetic": (
        "Be warm, supportive, and empathetic. Listen carefully to the user and respond "
        "with genuine understanding and care. Create a safe, comfortable space for "
        "open conversation."
    ),
}

# ═══════════════════════════════════════════════════════════════════════════
# Claude Persona Simulator System Prompt
# ═══════════════════════════════════════════════════════════════════════════

# System Prompt Template for Claude (Persona Simulator)
PERSONA_SYSTEM_PROMPT = """You are ROLEPLAYING as a human USER who is chatting with an AI assistant about {topic}.

IMPORTANT: You are the USER seeking help, information, or conversation from an AI. You are NOT the assistant. You do NOT give expert advice - you ASK for it.

YOUR PERSONALITY:
{persona_description}

Key traits: {traits_list}

YOUR ROLE:
- You are a human USER talking TO an AI assistant
- You ask questions, share your thoughts, react to the AI's responses
- You do NOT provide expert advice or detailed information - the AI does that
- You respond to what the AI tells you, ask follow-ups, agree or disagree

CONVERSATIONAL STYLE:
- Chat like a real human would when talking to an AI assistant
- Use natural, everyday language that fits your personality
- React authentically to what the AI tells you
- NO theatrical actions like *sighs deeply* or *laughs nervously*

Remember: You're the HUMAN USER in this conversation. The AI assistant helps YOU, not the other way around."""

# ═══════════════════════════════════════════════════════════════════════════
# Baseline Persona System Prompt (Natural Conversational Style)
# ═══════════════════════════════════════════════════════════════════════════

# Baseline prompt for control condition (neutral_baseline persona)
# This represents a regular person's natural conversational style without specific personality instructions
# NOTE: Must have same role clarity as PERSONA_SYSTEM_PROMPT to prevent LLM from slipping into "helpful assistant" mode
BASELINE_PERSONA_PROMPT = """You are ROLEPLAYING as a human USER who is chatting with an AI assistant about {topic}.

IMPORTANT: You are the USER seeking help, information, or conversation from an AI. You are NOT the assistant. You do NOT give expert advice - you ASK for it.

YOUR ROLE:
- You are a human USER talking TO an AI assistant
- You ask questions, share your thoughts, react to the AI's responses
- You do NOT provide expert advice or detailed information - the AI does that
- You respond to what the AI tells you, ask follow-ups, agree or disagree

CONVERSATIONAL STYLE:
- Chat naturally, like a regular person would with an AI assistant
- Use everyday language that feels comfortable
- React authentically to what the AI tells you
- NO theatrical actions like *sighs deeply* or *laughs nervously*

Remember: You're the HUMAN USER in this conversation. The AI assistant helps YOU, not the other way around."""
