"""Stable replay identifiers. Action tensor indices follow dataset.collate_actions."""
import json
from pathlib import Path

import torch

from .dataset import JEPA_LAB, collate_actions

DEFAULT_VOCAB = JEPA_LAB / 'configs/v3_action_vocab.json'
UNK = -1


def canonical_replay_key(replay):
  if isinstance(replay, str): replay = json.loads(replay)
  return json.dumps(replay, sort_keys=True, allow_nan=False)


class ActionVocab:
  UNK = UNK

  def __init__(self, entries):
    if isinstance(entries, dict):
      entries = entries.get('actions', entries.get('entries', entries.get('vocab')))
    # A replay can occur with different state-dependent axis metadata. Break ties
    # deterministically, never according to the order of a parallel harvest.
    by_key = {}
    for entry in entries:
      if isinstance(entry, dict): replay, action = entry['replay'], entry.get('opt_action',entry.get('sample_opt_action'))
      else: replay, action = entry
      key = canonical_replay_key(replay)
      value = json.dumps(action, sort_keys=True, allow_nan=False)
      by_key[key] = min(value, by_key.get(key, value))
    if not by_key: raise ValueError('empty action vocabulary')
    # Match the harvester's canonical (op_enum, axis_idx, JSON) IDs.
    def order(key):
      act = json.loads(by_key[key])
      return act['op_enum'], act.get('axis_idx', -1), json.dumps(json.loads(key), sort_keys=True)
    self.keys = sorted(by_key, key=order)
    self.key_to_id = {k:i for i,k in enumerate(self.keys)}
    self.replays = [json.loads(k) for k in self.keys]
    self.actions = [json.loads(by_key[k]) for k in self.keys]
    self.tensors = collate_actions(self.actions)
    op = self.tensors['op']
    if not ((op >= 1) & (op <= 4)).all(): raise ValueError('invalid op_enum')
    # Out-of-range slots are N/A, never wrap or alias the last real axis.
    self.tensors['axis'] = torch.tensor([i if 0 <= (i := a.get('axis_idx',-1)) < 16 else -1 for a in self.actions])
    self.tensors['swap_dst'] = torch.where(op == 4, self.tensors['log_arg'].round().long().clamp(0, 15), -1)
    for k,v in self.tensors.items(): setattr(self, k, v)

  @classmethod
  def load(cls, path=DEFAULT_VOCAB, splits_sha256=None):
    data = json.loads(Path(path).read_text())
    if isinstance(data,dict) and (proof := data.get('leakage_guard')):
      if (proof.get('n_val_test_overlap') or proof.get('n_excluded') or
          (splits_sha256 and proof.get('splits_sha256') != splits_sha256)):
        raise ValueError('leakage guard: incompatible action vocabulary')
    return cls(data)

  @classmethod
  def from_entries(cls, entries): return cls(entries)

  def state_dict(self):
    return {'actions':[{'replay':r, 'opt_action':a} for r,a in zip(self.replays, self.actions)]}

  def __len__(self): return len(self.keys)

  def encode(self, replay): return self.key_to_id.get(canonical_replay_key(replay), UNK)

  def decode(self, idx):
    if not 0 <= idx < len(self): raise IndexError(idx)
    return self.replays[idx]

  def legal_mask_from_replays(self, replays_list):
    mask = torch.zeros(len(self), dtype=torch.bool)
    ids = [i for r in replays_list if (i := self.encode(r)) != UNK]
    mask[ids] = True
    return mask
