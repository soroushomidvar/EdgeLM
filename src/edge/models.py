"""Model registry resolver: map a model KEY (config/models.yaml) to its provider
and concrete model string.

  resolve('qwen7b')       -> ('local', 'Qwen/Qwen2.5-7B-Instruct')
  resolve('gpt-4o-mini')  -> ('openai', 'gpt-4o-mini')
  resolve('Qwen/Qwen3-8B')-> (None, 'Qwen/Qwen3-8B')   # unknown key = literal

Unknown keys are returned verbatim, so `--model <hf-id-or-path>` also works.
"""
import os

import yaml

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def registry_path():
    return os.path.join(_ROOT, 'config', 'models.yaml')


def load_registry(path=None):
    path = path or registry_path()
    if not os.path.isfile(path):
        return {'default': [], 'models': {}}
    reg = yaml.safe_load(open(path)) or {}
    reg.setdefault('default', [])
    reg.setdefault('models', {})
    return reg


def default_models(registry=None):
    """Model keys to run when none is given explicitly."""
    return list((registry or load_registry()).get('default') or [])


def is_key(name, registry=None):
    return name in (registry or load_registry()).get('models', {})


def resolve(name, registry=None):
    """(provider, model_string). Unknown name -> (None, name), i.e. a literal."""
    reg = registry or load_registry()
    entry = reg.get('models', {}).get(name)
    if entry is None:
        return None, name
    provider = entry.get('provider', 'local')
    model = (entry.get('local_path') if provider == 'local' else entry.get('model')) or name
    return provider, model
