"""Architecture configuration shared by prune, loop search and recovery."""
from dataclasses import dataclass
from pathlib import Path
import yaml


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    result = {}
    for k, v in node.value:
        key = loader.construct_object(k, deep=deep)
        if key in result:
            raise ValueError(f'Duplicate YAML key: {key}')
        result[key] = loader.construct_object(v, deep=deep)
    return result


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def read_yaml(path):
    result = yaml.load(Path(path).read_text(), Loader=_UniqueKeyLoader)
    if not isinstance(result, dict):
        raise ValueError('Expected a YAML mapping')
    return result


@dataclass(frozen=True)
class LoopConfig:
    original_layer_ids: tuple
    enabled: bool = False
    execution_counts: tuple = ()
    condition_enabled: bool = False
    condition_init: str = 'zero'
    pruning_groups: tuple = ()
    attention_precision: str = 'native'

    @property
    def counts(self):
        return dict(self.execution_counts)

    def executions_for(self, layer):
        return self.counts.get(layer, 1) if self.enabled else 1

    def execution_plan(self):
        return [{'original_layer_id': i, 'executions': self.executions_for(i)} for i in self.original_layer_ids]

    def metadata(self):
        return {'prune': {'original_layer_ids': list(self.original_layer_ids),
                           'groups': [list(g) for g in self.pruning_groups]},
                'attention_precision': self.attention_precision,
                'loop': {'enabled': self.enabled, 'layers': self.counts,
                         'condition': {'enabled': self.condition_enabled, 'init': self.condition_init}}}

    @classmethod
    def from_metadata(cls, value):
        return _config_from_raw(value)


def _config_from_raw(raw):
    prune = raw['prune']
    ids = tuple(prune['original_layer_ids'])
    groups = tuple(tuple(g) for g in prune['groups'])
    flat = tuple(i for g in groups for i in g)
    if (not ids or any(type(i) is not int or i < 0 for i in ids + flat)
            or ids != tuple(sorted(set(ids))) or flat != tuple(range(len(flat)))
            or any(len(g) != 2 or sum(i in ids for i in g) != 1 for g in groups)):
        raise ValueError('Require ordered 1:2 groups and exactly one retained original ID per group')
    loop = raw.get('loop', {})
    enabled = loop.get('enabled', False)
    counts = loop.get('layers', {})
    condition = loop.get('condition', {})
    cond = condition.get('enabled', False)
    if type(enabled) is not bool or type(cond) is not bool:
        raise ValueError('Loop flags must be booleans')
    if (any(type(k) is not int or k not in ids or type(v) is not int or not 1 <= v <= 4 for k, v in counts.items())
            or (not enabled and any(v > 1 for v in counts.values()))):
        raise ValueError('Loop counts must be 1..4 and keyed by retained original IDs')
    if condition.get('init', 'zero') != 'zero':
        raise ValueError('Loop conditions must start at zero')
    precision = raw.get('attention_precision', 'native')
    if precision not in {'native', 'fp64'}:
        raise ValueError('Unsupported attention precision')
    config = LoopConfig(ids, enabled, tuple(sorted(counts.items())), enabled and cond,
                              'zero', groups, precision)
    summary = raw.get('summary', {})
    if summary.get('unique_blocks', len(ids)) != len(ids) or summary.get('total_executions', sum(config.executions_for(i) for i in ids)) != sum(config.executions_for(i) for i in ids):
        raise ValueError('Architecture summary does not match execution plan')
    return config


def load_architecture(path):
    return _config_from_raw(read_yaml(path))


@dataclass(frozen=True)
class GroupEndKDPair:
    group_index: int
    student_block_index: int
    teacher_layer_id: int


def group_end_kd_pairs(config, teacher_depth):
    if sum(map(len, config.pruning_groups)) != teacher_depth:
        raise ValueError('Pruning groups must cover the dense teacher')
    return [GroupEndKDPair(k, max(config.original_layer_ids.index(i) for i in g if i in config.original_layer_ids), g[-1])
            for k, g in enumerate(config.pruning_groups)]
