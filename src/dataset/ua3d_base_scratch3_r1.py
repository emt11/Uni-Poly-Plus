"""BASE input adapters over qualified, read-only source caches."""
import json
from pathlib import Path
import numpy as np
import torch
from src.dataset import ua3m_paperfuse as raw
from src.dataset.ua3d_pcgr_recovery_r1 import InputCache, PinnedPT, pt_collate, pt_initializer
from src.dataset.ua3d_base_ptstable_r1 import TemplateLRU
from src.dataset.ua2d_fast_pretrain import decode_template
from src.dataset.ua2d_p10k_nofp_align import prepare_arm_sample, collate_arm_samples
from src.modules.ua2d_p10k_nofp_align import arm_config
from src.dataset.ua2d_a020_fp_fusion import source_rows
from scripts.finetune_mcl_ph import compact_train_validation_indices
from src.training.glt_dual_runtime import OrderedSampleStream
import lmdb


class PTData(torch.utils.data.Dataset):
    def __init__(self, root, prepared):
        self.worker_augmentation = False
        self.root = Path(root)
        self.prepared = prepared
        self.keys = np.load(self.root/'keys.npy', allow_pickle=False)
        self.rows = np.load(self.root/'source_rows.npy', allow_pickle=False)
        meta = json.loads((self.root/'metadata.json').read_text())
        if meta.get('status') != 'COMPLETE' or len(self.keys) != 910756 or len(self.rows) != 910756:
            raise ValueError('PT source cache not qualified')
        self.env = None

    def __len__(self):
        return 60000

    def __getitem__(self, index):
        if self.env is None:
            self.env = lmdb.open(str(self.root/'templates.lmdb'), readonly=True, lock=False, readahead=False, max_readers=128)
            self.stream = OrderedSampleStream(910756, 42)
            self.lru = TemplateLRU()
            self.config = arm_config('D_A020')
        micro = int(index)
        items, fps, rows, slots = [], [], [], []
        generator = torch.default_generator if self.worker_augmentation else None
        for offset in range(168):
            with self.prepared.get_lock():
                self.prepared.value += 1
            position = micro*168 + offset
            logical = self.stream.index_at(position)
            key = self.keys[logical].tobytes()
            item = self.lru.get(key)
            if item is None:
                with self.env.begin(buffers=False) as txn:
                    payload = txn.get(key)
                if payload is None:
                    raise ValueError('PT template absent')
                item = decode_template(payload)
                self.lru.put(key, item)
            if item['sample_key'] != key or item['source_row'] != int(self.rows[logical]) or not item['clean'].geometry_valid:
                raise ValueError('PT identity or geometry')
            items.append(prepare_arm_sample(item, config=self.config, seed=42, position=position, generator=generator))
            fps.append(raw.unpack_fp(item['fp_bits']))
            rows.append(int(self.rows[logical]))
            slots.append(logical)
        data, labels = collate_arm_samples(items)
        if 'fp_target' in labels:
            raise ValueError('FP prediction prohibited')
        data.morgan_fp = torch.stack(fps)
        return PinnedPT(data, labels, dict(micro_index=micro, start_position=micro*168,
                                          source_rows=rows, logical_slots=slots, seed=42))


class Data(raw.Data):
    def __init__(self, task, fold, formal, source, split, cache):
        entry = json.loads((Path(split)/f'{task}.json').read_text())['folds'][fold]
        if formal:
            self.indices = sorted(entry['test_indices'])
            self.train = []
            self.validation = list(range(len(self.indices)))
        else:
            self.indices, self.train, self.validation = compact_train_validation_indices(entry['train_indices'], entry['validation_indices'])
        self.keys, self.raw_targets, self.smiles = source_rows(task, self.indices, source, split)
        self.targets = self.raw_targets.copy()
        self.task = task
        self.cache = InputCache(cache)
        for row, key, smiles in zip(self.indices, self.keys, self.smiles):
            e = self.cache.mapping[task].get(row)
            if not e or e['key'] != key or e['smiles'] != smiles:
                raise ValueError('downstream original row/key/smiles join')


loader = raw.loader
