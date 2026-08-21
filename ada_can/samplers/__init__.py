"""
Sampler registry. Switch ADA method via --sampling-strategy <name>.

Modules are imported lazily (only when a sampler is actually requested), so the
package imports cleanly even if an individual sampler module is unavailable.
"""
import importlib

# name -> (module path, class name)
_REGISTRY = {
    'random':   ('ada_can.samplers.random',   'RandomQuerySampler'),
    'entropy':  ('ada_can.samplers.entropy',  'EntropySampler'),
    'margin':   ('ada_can.samplers.margin',   'MarginSampler'),
    'conf_low': ('ada_can.samplers.conf_low', 'ConfLowSampler'),
    'kmeans':   ('ada_can.samplers.kmeans',   'KMeansSampler'),
    'coreset':  ('ada_can.samplers.coreset',  'CoresetSampler'),
    'kcenter':  ('ada_can.samplers.kcenter',  'KCenterSampler'),
    'badge':    ('ada_can.samplers.badge',    'BadgeSampler'),
    'clue':     ('ada_can.samplers.clue',     'ClueSampler'),
    'lamda':    ('ada_can.samplers.lamda',    'LamdaSampler'),
    'diana':    ('ada_can.samplers.diana',    'DianaSampler'),
}

# Names exposed as --sampling-strategy choices (stable order).
SAMPLER_NAMES = list(_REGISTRY.keys())


def get_sampler(name):
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown sampling strategy: {name}. "
            f"Available: {sorted(_REGISTRY.keys())}")
    module_path, cls_name = _REGISTRY[name]
    module = importlib.import_module(module_path)
    return getattr(module, cls_name)()
