"""Shared helpers: parsing, size resolution, metrics, text utilities."""
import json
import re

import numpy as np


def norm(s):
    return re.sub(r'\s+', ' ', str(s)).strip().lower()


def resolve_size(cfg, total, default):
    """Resolve a size setting to a concrete count.

    cfg may be: None (use `default`), an int (absolute count), or a dict like
    an eval.test_size / eval.pool_size block:
        {enabled: true, mode: fraction|count, fraction: 0.25, count: 96,
         max_count: 300}
    fraction is taken of `total`; max_count (if set) caps the result; the
    result never exceeds `total`.
    """
    if cfg is None:
        n = default
    elif isinstance(cfg, (int, float)) and not isinstance(cfg, bool):
        n = int(cfg)
    elif isinstance(cfg, dict):
        if not cfg.get('enabled', True):
            return total
        mode = cfg.get('mode', 'count')
        if mode == 'fraction':
            n = max(1, int(total * float(cfg.get('fraction', 0.25))))
        elif mode == 'count':
            n = int(cfg.get('count', default))
        else:
            raise ValueError(f"size mode must be 'fraction' or 'count', got {mode!r}")
        cap = cfg.get('max_count')
        if cap is not None:
            n = min(n, int(cap))
    else:
        raise ValueError(f'bad size config: {cfg!r}')
    return max(1, min(n, total))


def parse_json_obj(text):
    if not text:
        return None
    text = text.strip()
    if text.startswith('```'):
        text = re.sub(r'^```[a-zA-Z]*\n?', '', text).rstrip('`').strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r'\{[^{}]*\}', text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except Exception:
            pass
    return None


def yesno(o, key):
    v = norm((o or {}).get(key, ''))
    if v.startswith(('y', 'true', '1', 'err')):
        return 'yes'
    if v.startswith(('n', 'false', '0', 'clean', 'valid')):
        return 'no'
    return ''


def matchlab(o):
    v = norm((o or {}).get('label', ''))
    if v.startswith(('non', 'no')):
        return 'non-match'
    if 'match' in v or v.startswith('y'):
        return 'match'
    return ''





def balanced_acc(scores_by_label):
    per = [np.mean(v) for v in scores_by_label.values() if v]
    return float(np.mean(per)) if per else 0.0

