"""Single source of truth for the SFT prompt template (training and chat must match)."""

INSTRUCTION_HEADER = '### Instruction:\n'
RESPONSE_HEADER = '\n\n### Response:\n'
DEFAULT_INSTRUCTION = 'Write a short story based on the details below.'


def build_prompt(instruction: str = DEFAULT_INSTRUCTION, summary: str = '',
                 words: str = '', features: str = '') -> str:
    lines = [instruction.strip() or DEFAULT_INSTRUCTION]
    if summary:
        lines.append(f'Summary: {summary.strip()}')
    if words:
        lines.append(f'Words to include: {words.strip()}')
    if features:
        lines.append(f'Features: {features.strip()}')
    return INSTRUCTION_HEADER + '\n'.join(lines) + RESPONSE_HEADER


def build_free_prompt(instruction: str) -> str:
    """Template for open-ended, prompt-driven story writing."""
    return INSTRUCTION_HEADER + instruction.strip() + RESPONSE_HEADER
