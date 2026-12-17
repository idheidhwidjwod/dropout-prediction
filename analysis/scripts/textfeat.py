"""Learner-visible text of a production item (the item as shown) and language-agnostic text features.
Only what the learner sees before answering is used: statement text, pre/post text, question, scenario, instruction,
option and item labels, diagram node labels. Keys, rationales, expected answers and evaluation criteria are never read."""
import re
HIDDEN = {'character', 'format', 'subtype', 'url', 'urls', 'src', 'id', 'poster', 'credit', 'expected_answer',
          'evaluation_criteria', 'correct_answer_rationale', 'connection', 'success_signals', 'grading_criteria',
          'explanation', 'lesson', 'correctZone', 'correctPosition', 'revealValue', 'next', 'result', 'type',
          'placeholder', 'is_correct', 'template_id', 'conversation_id', 'diagram_type', 'alt', 'original_alt',
          'target_url', 'url_pattern', 'timestamp_end', '_i18n_key', 'orderLabel', 'showRevealOnCheck', 'turns',
          'open', '_on_demand', 'cache_bust', 'min_markers', 'expected_markers', 'pending_text', 'success_text',
          'mismatch_text', 'hitl_task', 'stage_index', 'variants'}
ELEMENT_KEYS = ('options', 'items', 'nodes', 'blanks', 'subtasks', 'zones')
_MERMAID = re.compile(r'[\[\(\{\|]+([^\[\]\(\)\{\}\|]+?)[\]\)\}\|]+')

def _walk(x, out, key=None):
    if isinstance(x, dict):
        for k, v in x.items():
            if k in HIDDEN: continue
            if k == 'mermaid_syntax' and isinstance(v, str):
                out.extend(m.strip() for m in _MERMAID.findall(v) if m.strip()); continue
            _walk(v, out, k)
    elif isinstance(x, list):
        for v in x: _walk(v, out, key)
    elif isinstance(x, str):
        if not x.startswith('[omitted'): out.append(x)

def item_text(ch):
    """Visible text of a chunk dict (empty string for non-dict chunks)."""
    if not isinstance(ch, dict): return ''
    out = []; _walk(ch, out)
    return ' '.join(out)

def _count_elements(x):
    n = 0
    if isinstance(x, dict):
        for k, v in x.items():
            if k in ELEMENT_KEYS and isinstance(v, list): n += len(v)
            n += _count_elements(v)
    elif isinstance(x, list):
        for v in x: n += _count_elements(v)
    return n

_WORD = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*", re.UNICODE)
_SENT = re.compile(r'[.!?…]+(?:\s|$)')

def text_feats(text, chunk=None):
    """(words, sentences, LIX, interactive elements, instruction words). LIX = words/sentences + 100 * share of words
    over six letters (Bjornsson), which needs no language-specific syllable rules."""
    t = re.sub(r'\*\*|__|`', '', text or '')
    words = _WORD.findall(t); nw = len(words)
    ns = max(1, len(_SENT.findall(t))) if nw else 0
    longw = sum(1 for w in words if len(w) > 6)
    lix = (nw / ns + 100.0 * longw / nw) if nw else 0.0
    nel = _count_elements(chunk) if isinstance(chunk, dict) else 0
    intro = chunk.get('teacher_intro') if isinstance(chunk, dict) else None
    niw = len(_WORD.findall(re.sub(r'\*\*|__|`', '', intro))) if isinstance(intro, str) else 0
    return (nw, ns, round(lix, 2), nel, niw)
